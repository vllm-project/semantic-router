"""How vLLM's ``/v1/systemone`` reads a MOBIUS package: the state once, and every question behind it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any

from vllm.entrypoints.openai.decisions import strategies
from vllm.sampling_params import SamplingParams

from ..families.mobius.answers import read_temperatures, temperature_of, tempered
from ..families.mobius.mobius_media import _check_state, check_question
from ..families.mobius.prompt import Rows
from ..families.mobius.qwen_layout import describe, options
from . import prompt_folder
from .prompt import Prompt, longest

MAX_QUESTIONS = 4096
# The questions of one request in the engine's queue at a time.
QUEUED = 256


def asked(question: Any) -> dict[str, Any]:
    """A question of vLLM's request as the package's layout takes it."""
    kind = question.type.name
    where = f"question {question.id!r}"
    if kind not in ("choice", "noul", "score"):
        raise strategies.StructuredDecisionError(
            f"{where}: this model does not answer {kind!r} questions here"
        )
    if question.raw is not None:
        instructions, criteria = question.raw
    elif kind == "score":
        instructions = question.instructions
        criteria = [o.text for o in question.options]
    elif kind == "noul":
        yes, no = question.options
        instructions = question.instructions
        criteria = {"true": yes.description, "false": no.description}
    else:
        instructions = question.instructions
        # /v1/decisions names an option by its value's JSON: "a" in quotes, or true.
        criteria = {}
        for option in question.options:
            value = json.loads(option.name)
            name = value if isinstance(value, str) else option.name
            criteria[name] = option.description or None
        if len(criteria) != len(question.options):
            raise strategies.StructuredDecisionError(
                f"{where}: two options read the same as text"
            )
    return {"type": kind, "instructions": instructions, "criteria": criteria}


class MobiusStrategy(strategies.SlotLMStrategy):  # type: ignore[misc]
    def __init__(self, context: Any) -> None:
        strategies.ReadStrategy.__init__(self, context)
        model = context.engine_client.model_config
        decision = model.hf_config.mobius_decision
        self.modalities: frozenset[str] = frozenset()
        self.max_model_len = model.max_model_len
        self.temperatures = read_temperatures(decision.get("temperature"))
        self.slot_ids = list(decision["code_token_ids"])
        self.prompt = Prompt(prompt_folder(model), decision)

    def limits(self) -> Any:
        return strategies.DecisionLimits(
            max_questions=MAX_QUESTIONS, max_options=len(self.slot_ids), labeled=False
        )

    def render_state(self, state: Any) -> str:
        """The state's text, if it is a state that the runtime takes."""
        try:
            _check_state(state, self.prompt.control)
        except ValueError as error:
            raise strategies.StructuredDecisionError(str(error)) from error
        return describe(state)

    def rows(self, state: str, questions: Sequence[Any]) -> tuple[list[Any], Rows]:
        """The questions as the package takes them, and their tokens behind the state's."""
        # /v1/decisions hands its input over without calling render_state.
        state = self.render_state(state)
        plain = [asked(question) for question in questions]
        for question, sent in zip(questions, plain, strict=True):
            if problem := check_question(sent, self.prompt.control):
                raise strategies.StructuredDecisionError(
                    f"question {question.id!r}: {problem['message']}"
                )
        try:
            return plain, self.prompt.rows(state, plain, self.max_model_len)
        except ValueError as error:
            raise strategies.StructuredDecisionError(str(error)) from error

    async def read(
        self,
        questions: list[Any],
        instructions: str | None,
        state: str,
        *,
        request_id: str,
        chat_template_kwargs: dict[str, Any] | None,
        lora_request: Any,
        priority: int,
        cache_salt: str | None = None,
        trace_headers: Mapping[str, str] | None = None,
        media: Mapping[str, Sequence[str]] | None = None,
        data_parallel_rank: int | None = None,
    ) -> list[Any]:
        if instructions or chat_template_kwargs not in (
            None,
            {},
            {"enable_thinking": False},
        ):
            raise strategies.StructuredDecisionError(
                "this model reads a fixed prompt, so it takes no instructions or chat_template_kwargs"
            )
        plain, rows = await asyncio.to_thread(self.rows, state, questions)
        prefix, blocks = list(rows.state), rows.blocks
        tokens = longest(rows)
        if tokens >= self.max_model_len:
            question, _ = max(
                zip(questions, blocks, strict=True), key=lambda q: len(q[1])
            )
            raise strategies.StructuredDecisionError(
                f"question {question.id!r}: the prompt has {tokens} tokens, which with "
                f"the answer exceeds max_model_len={self.max_model_len}; nothing is truncated"
            )
        counts = [len(options(question)[0]) for question in plain]
        salt = strategies.prefix_lm_salt(prefix, cache_salt)
        mark = {strategies.PREFIX_LM_LEN: len(prefix)}
        common = {
            "lora_request": lora_request,
            "priority": priority,
            "trace_headers": trace_headers,
            "data_parallel_rank": data_parallel_rank,
        }
        await self._warm_shared_prefix(
            # vLLM compares these on the event loop. Every copy is the same state, so two are enough.
            [prefix] * min(len(blocks), 2),
            request_id,
            cache_salt=salt,
            extra_args=mark,
            **common,
        )
        reads: list[Any] = []
        # Each prompt queued in the engine holds its own copy of the state's tokens.
        for at in range(0, len(blocks), QUEUED):
            reads += await strategies.next_token_label_reads(
                self.context.engine_client,
                [
                    strategies.tokens_input(prefix + block, cache_salt=salt)
                    for block in blocks[at : at + QUEUED]
                ],
                [
                    SamplingParams(
                        max_tokens=1,
                        temperature=0.0,
                        logprob_token_ids=self.slot_ids[:count],
                        extra_args=mark,
                        detokenize=False,
                    )
                    for count in counts[at : at + QUEUED]
                ],
                f"{request_id}-{at}" if at else request_id,
                **common,
            )
        return [
            self.answer(question["type"], count, read)
            for question, count, read in zip(plain, counts, reads, strict=True)
        ]

    def answer(self, kind: str, count: int, read: Any) -> Any:
        """A question's probabilities at the package's temperature, in vLLM's order: a noul answers yes, then no."""
        out = self._question_read(
            read.result, [[code] for code in self.slot_ids[:count]], read.logprobs
        )
        value = temperature_of(self.temperatures, kind, count)
        probabilities = tempered(out.probs, value)
        out.probs = probabilities[::-1] if kind == "noul" else probabilities
        # Codes past the question's options are no answers, so they take nothing from its confidence.
        out.label_mass, out.argmax_is_label = 1.0, True
        return out
