"""How vLLM's ``/v1/systemone`` reads MOBIUS-1 Flash: the state once, and every question behind it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vllm.entrypoints.openai.decisions import strategies
from vllm.sampling_params import SamplingParams

from ..families.mobius.answers import read_temperatures, temperature_of, tempered
from ..families.mobius.bases import QuestionList
from ..families.mobius.qwen_layout import describe, options
from ..families.mobius.qwen_prompt import QwenPromptEncoder
from . import package_file


def asked(question: Any) -> dict[str, Any]:
    """A question of vLLM's request as the package's layout takes it."""
    kind = question.type.name
    if kind not in ("choice", "noul", "score"):
        raise strategies.StructuredDecisionError(
            f"question {question.id!r}: this model does not answer {kind!r} questions here"
        )
    if question.raw is not None:
        instructions, criteria = question.raw
    elif kind == "score":
        instructions, criteria = (
            question.instructions,
            [o.text for o in question.options],
        )
    elif kind == "noul":
        yes, no = question.options
        instructions = question.instructions
        criteria = {"true": yes.description, "false": no.description}
    else:
        instructions = question.instructions
        criteria = {o.name: o.description for o in question.options}
    return {"type": kind, "instructions": instructions, "criteria": criteria}


class MobiusStrategy(strategies.SlotLMStrategy):  # type: ignore[misc]
    def __init__(self, context: Any) -> None:
        strategies.ReadStrategy.__init__(self, context)
        model = context.engine_client.model_config
        decision = model.hf_config.mobius_decision
        self.modalities: frozenset[str] = frozenset()
        self.max_model_len = int(model.max_model_len)
        self.temperatures = read_temperatures(decision.get("temperature"))
        self.listed = QuestionList.of(decision.get("question_list"), False)
        if self.listed.groups:
            raise ValueError("a package that reads its questions in groups")
        self.slot_ids = list(decision["code_token_ids"])
        # Transformers builds the tokenizer with another split pattern, so the layout reads the file itself.
        tokenizer = package_file(
            model.tokenizer or model.model, "tokenizer.json", model.tokenizer_revision
        )
        self.encoder = QwenPromptEncoder(Path(tokenizer).parent, decision["codes"])
        if self.encoder.code_ids() != self.slot_ids:
            raise ValueError("the tokenizer reads the answer codes as other tokens")

    def limits(self) -> Any:
        return strategies.DecisionLimits(
            max_questions=64, max_options=len(self.slot_ids), labeled=False
        )

    def render_state(self, state: Any) -> str:
        return "" if state is None else describe(state)

    def prompts(
        self, state: str, questions: Sequence[dict[str, Any]]
    ) -> tuple[list[int], list[list[int]]]:
        """The state's tokens, and each question's behind it.

        The state lists the questions, unless they are more than the package
        lists or the list would take a prompt past what the model reads.
        """
        lists = [questions, []] if len(questions) <= self.listed.most else [[]]
        for listed in lists:
            rows = self.encoder.rows(state, questions, self.encoder.listed(listed))
            if self.fits(rows.state, max(rows.blocks, key=len)):
                break
        return list(rows.state), rows.blocks

    def fits(self, prefix: Sequence[int], block: Sequence[int]) -> bool:
        """Whether a prompt leaves room for the one token its read samples."""
        return len(prefix) + len(block) < self.max_model_len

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
        plain = [asked(question) for question in questions]
        prefix, blocks = self.prompts(state, plain)
        for question, block in zip(questions, blocks, strict=True):
            if not self.fits(prefix, block):
                raise strategies.StructuredDecisionError(
                    f"question {question.id!r}: the prompt has {len(prefix) + len(block)} tokens, which with "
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
            [prefix] * len(blocks),
            request_id,
            cache_salt=salt,
            extra_args=mark,
            **common,
        )
        reads = await strategies.next_token_label_reads(
            self.context.engine_client,
            [
                strategies.tokens_input(prefix + block, cache_salt=salt)
                for block in blocks
            ],
            [
                SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    logprob_token_ids=self.slot_ids[:count],
                    extra_args=mark,
                    detokenize=False,
                )
                for count in counts
            ],
            request_id,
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
