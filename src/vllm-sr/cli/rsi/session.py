"""Round control plane: freeze, measure, accept, and roll back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.adapters import ExternalTrainerAdapter, KernelEvaluator, SnapshotActuator
from cli.rsi.agent_entry import prepare_agent_config
from cli.rsi.ceiling import analyze_routing_ceiling
from cli.rsi.contract import candidate_failure, inconclusive, receipt
from cli.rsi.diagnose import (
    load_diagnosis,
    read_recorded_diagnosis,
    validate_diagnosis,
    write_diagnosis,
)
from cli.rsi.gate import accepts
from cli.rsi.handoff import final_handoff, inner_handoff
from cli.rsi.identity import collect_identity
from cli.rsi.intent import load_intent, write_intent
from cli.rsi.ledger import Ledger
from cli.rsi.measure import freeze_measure_plan
from cli.rsi.model.data import export_snapshot
from cli.rsi.model.load import bind_adapter, load_binding
from cli.rsi.model.qualify import qualify_adapter
from cli.rsi.paths import (
    DEFAULT_WORKDIR,
    STATE_NAME,
    freeze_intent_paths,
    resolve_session_workdir,
)
from cli.rsi.planes import describe_layer
from cli.rsi.proposer import build_proposer
from cli.rsi.scope import declare_scope


class RsiSession:
    def __init__(self, workdir: Path) -> None:
        self.workdir = resolve_session_workdir(workdir)
        self.state_path = self.workdir / STATE_NAME
        self.ledger = Ledger(self.workdir)
        self.evaluator = KernelEvaluator()
        self.actuator = SnapshotActuator()

    @staticmethod
    def init(
        output: Path,
        *,
        name: str = "default",
        layer: str = "system",
        backend: str = "native",
        metric: str | None = None,
        direction: str | None = None,
        profile: str | None = None,
        manifest: Path | None = None,
        source_root: Path | None = None,
        config: Path | None = None,
        model_root: Path | None = None,
        router_bin: Path | None = None,
        rounds: int | None = None,
        min_accuracy: float | None = None,
        max_error_rate: float | None = None,
        proposer: str | None = None,
    ) -> dict[str, Any]:
        overrides: dict[str, Any] = {
            "name": name,
            "layer": layer,
            "backend": backend,
        }
        if proposer:
            overrides["proposer"] = proposer
        constraints: dict[str, Any] = {}
        if min_accuracy is not None:
            constraints["quality"] = {"min_accuracy": min_accuracy}
        if max_error_rate is not None:
            constraints["reliability"] = {"max_error_rate": max_error_rate}
        if constraints:
            overrides["constraints"] = constraints
        if metric or direction:
            overrides["objective"] = {}
            if metric:
                overrides["objective"]["metric"] = metric
            if direction:
                overrides["objective"]["direction"] = direction
        if layer == "model" and not metric:
            overrides.setdefault("objective", {})
            overrides["objective"]["metric"] = "accuracy"
            overrides["objective"]["direction"] = "maximize"
        if profile or manifest is not None:
            overrides["measure"] = {}
            if profile:
                overrides["measure"]["profile"] = profile
            if manifest is not None:
                overrides["measure"]["manifest"] = str(manifest)
        paths: dict[str, Any] = {}
        if source_root is not None:
            paths["source_root"] = str(source_root)
        if config is not None:
            paths["config"] = str(config)
        if model_root is not None:
            paths["model_root"] = str(model_root)
        if router_bin is not None:
            paths["router_bin"] = str(router_bin)
        if paths:
            overrides["paths"] = paths
        if rounds is not None:
            overrides["budget"] = {"rounds": rounds}
        try:
            intent = write_intent(output, overrides)
        except (OSError, ValueError) as exc:
            return candidate_failure("init", str(exc))
        workdir = Path(str(intent["paths"]["source_root"])) / DEFAULT_WORKDIR
        plane = describe_layer(str(intent["layer"]))
        return receipt(
            "init",
            intent=intent,
            plane=plane,
            path=str(output.resolve()),
            workdir=str(workdir),
            next_command=(
                f"vllm-sr rsi start --intent {output.resolve()} --workdir {workdir}"
            ),
        )

    def start(self, intent_path: Path) -> dict[str, Any]:
        try:
            intent = freeze_intent_paths(load_intent(intent_path))
            source = Path(str(intent["paths"]["source_root"]))
            if self.workdir == source or self.workdir in source.parents:
                raise ValueError(
                    f"workdir {self.workdir} must not contain source_root {source}"
                )
            self.workdir.mkdir(parents=True, exist_ok=True)
            measure = freeze_measure_plan(intent, self.workdir)
            identity = self._identity(intent, Path(measure["path"]))
            scope = declare_scope(str(intent["layer"]), identity)
            snapshot = self.actuator.snapshot(self.workdir, "baseline", intent)
        except (OSError, ValueError) as exc:
            return candidate_failure("start", str(exc))
        state = {
            "stage": "started",
            "intent_path": str(intent_path.resolve()),
            "intent": intent,
            "identity": identity,
            "scope": scope,
            "measure": measure,
            "incumbent": None,
            "rounds": 0,
            "snapshot": snapshot,
        }
        self._save(state)
        plane = describe_layer(str(intent["layer"]))
        self.ledger.append(
            "start",
            {"layer": intent["layer"], "plane": plane["plane"], "identity": identity},
        )
        return receipt(
            "start",
            intent=intent,
            plane=plane,
            identity=identity,
            scope=scope,
            measure=measure,
            workdir=str(self.workdir),
            next_command=f"vllm-sr rsi baseline --workdir {self.workdir}",
        )

    def baseline(self) -> dict[str, Any]:
        state = self._require("started")
        if state is None:
            return inconclusive("baseline", "rsi start has not completed")
        evaluated = self._evaluate(state)
        if evaluated.get("status") != "completed":
            return evaluated | {"stage": "baseline"}
        snapshot = self.actuator.snapshot(self.workdir, "incumbent", state["intent"])
        incumbent = {
            "identity": evaluated["identity"],
            "metrics": evaluated["metrics"],
            "attempt": evaluated["attempt"],
            "snapshot": snapshot,
        }
        state.update(
            {
                "stage": "baselined",
                "incumbent": incumbent,
                "identity": evaluated["identity"],
                "snapshot": snapshot,
            }
        )
        self._save(state)
        self.ledger.append("baseline", incumbent)
        return receipt(
            "baseline",
            incumbent=incumbent,
            metrics=evaluated["metrics"],
            next_command=f"vllm-sr rsi propose --workdir {self.workdir}",
        )

    def status(self) -> dict[str, Any]:
        state = self._load()
        if state is None:
            return inconclusive(
                "status",
                f"rsi session is empty in {self.workdir}",
                workdir=str(self.workdir),
                next_command=(
                    "vllm-sr rsi start --intent intent.yaml "
                    f"--workdir {self.workdir}"
                ),
            )
        intent = state.get("intent") or {}
        layer = str(intent.get("layer") or "system")
        return receipt(
            "status",
            session_stage=state.get("stage"),
            intent=intent,
            plane=describe_layer(layer),
            scope=state.get("scope"),
            measure=state.get("measure"),
            incumbent=state.get("incumbent"),
            diagnosis=state.get("diagnosis") or read_recorded_diagnosis(self.workdir),
            rounds=state.get("rounds") or 0,
            workdir=str(self.workdir),
        )

    def diagnose(
        self,
        *,
        diagnosis_path: Path | None = None,
        summary: str | None = None,
    ) -> dict[str, Any]:
        state = self._load()
        if state is None or not state.get("incumbent"):
            return inconclusive("diagnose", "rsi baseline has not completed")
        try:
            if diagnosis_path is not None:
                payload = load_diagnosis(diagnosis_path)
            else:
                payload = validate_diagnosis(
                    {"summary": summary or ""},
                    layer=str((state.get("intent") or {}).get("layer") or "system"),
                )
            diagnosis = validate_diagnosis(
                payload,
                layer=str((state.get("intent") or {}).get("layer") or "system"),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return candidate_failure("diagnose", str(exc))
        write_diagnosis(self.workdir, diagnosis)
        state["diagnosis"] = diagnosis
        self._save(state)
        self.ledger.append("diagnose", diagnosis)
        next_command = f"vllm-sr rsi propose --workdir {self.workdir}"
        if diagnosis.get("aligned") is False:
            recommended = str(diagnosis.get("recommended_plane") or "")
            if recommended in {"system", "model"}:
                next_command = inner_handoff(
                    "system" if recommended == "system" else "model",
                    reason="diagnosis recommended a different inner plane",
                )["next_command"]
            elif recommended == "routing":
                next_command = (
                    "python -m recipe_lab.rsi.cli autotune "
                    "--intent .vllm-sr/rsi/intent.yaml "
                    "--workdir .vllm-sr/rsi --rounds 1"
                )
        return receipt(
            "diagnose",
            diagnosis=diagnosis,
            workdir=str(self.workdir),
            next_command=next_command,
        )

    def propose(self) -> dict[str, Any]:
        state = self._load()
        if state is None or not state.get("incumbent"):
            return inconclusive("propose", "rsi baseline has not completed")
        intent = state.get("intent") or {}
        layer = str(intent.get("layer") or "system")
        scope = state.get("scope") or {}
        request = {
            "workdir": str(self.workdir),
            "layer": layer,
            "plane": describe_layer(layer)["plane"],
            "mutable": list(scope.get("mutable") or []),
            "diagnosis": state.get("diagnosis")
            or read_recorded_diagnosis(self.workdir),
            "incumbent": state.get("incumbent"),
        }
        try:
            proposer = build_proposer(str(intent.get("proposer") or "workspace"))
            result = proposer.propose(request)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return candidate_failure("propose", str(exc))
        self.ledger.append("propose", result)
        return receipt(
            "propose",
            proposer=result,
            workdir=str(self.workdir),
            next_command=f"vllm-sr rsi round --workdir {self.workdir}",
        )

    def ceiling(self, ledger_path: Path, *, window: int = 3) -> dict[str, Any]:
        try:
            analysis = analyze_routing_ceiling(ledger_path, window=window)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return inconclusive("ceiling", str(exc))
        handoff = None
        if analysis.get("handoff"):
            handoff = inner_handoff(
                str(analysis["recommended_layer"]),
                reason="; ".join(analysis.get("reasons") or []),
            )
        return receipt(
            "ceiling",
            analysis=analysis,
            handoff=handoff,
            next_command=(
                handoff["next_command"]
                if handoff
                else (
                    "python -m recipe_lab.rsi.cli autotune "
                    "--intent .vllm-sr/rsi/intent.yaml "
                    "--workdir .vllm-sr/rsi --rounds 1"
                )
            ),
        )

    def round(self) -> dict[str, Any]:
        state = self._require("baselined")
        if state is None:
            state = self._require("active")
        if state is None:
            return inconclusive("round", "rsi baseline has not completed")
        budget = int(
            ((state.get("intent") or {}).get("budget") or {}).get("rounds") or 8
        )
        rounds = int(state.get("rounds") or 0)
        if rounds >= budget:
            return candidate_failure("round", f"round budget exhausted: {budget}")
        evaluated = self._evaluate(state)
        rounds += 1
        state["rounds"] = rounds
        if evaluated.get("status") != "completed":
            self._restore(state)
            state["stage"] = "active"
            self._save(state)
            self.ledger.append(
                "round", {"accepted": False, "result": evaluated, "rounds": rounds}
            )
            failed = dict(evaluated)
            failed.update({"stage": "round", "accepted": False, "rounds": rounds})
            return failed
        accepted, reason = accepts(
            state["intent"],
            (state.get("incumbent") or {}).get("metrics") or {},
            evaluated["metrics"],
        )
        result = {
            "accepted": accepted,
            "reason": reason,
            "metrics": evaluated["metrics"],
            "identity": evaluated["identity"],
            "rounds": rounds,
        }
        if accepted:
            snapshot = self.actuator.snapshot(
                self.workdir, "incumbent", state["intent"]
            )
            incumbent = {
                "identity": evaluated["identity"],
                "metrics": evaluated["metrics"],
                "attempt": evaluated["attempt"],
                "snapshot": snapshot,
            }
            state["incumbent"] = incumbent
            state["identity"] = evaluated["identity"]
            state["snapshot"] = snapshot
        else:
            self._restore(state)
        state["stage"] = "active"
        self._save(state)
        self.ledger.append("round", result)
        return receipt(
            "round",
            next_command=f"vllm-sr rsi round --workdir {self.workdir}",
            **result,
        )

    def final(self) -> dict[str, Any]:
        state = self._load()
        if state is None or not state.get("incumbent"):
            return inconclusive("final", "no incumbent to retest")
        evaluated = self._evaluate(state)
        if evaluated.get("status") != "completed":
            return evaluated | {"stage": "final"}
        layer = str((state.get("intent") or {}).get("layer") or "system")
        handoff = final_handoff(layer)
        payload = {
            "incumbent": state["incumbent"],
            "retest": evaluated["metrics"],
            "identity": evaluated["identity"],
            "handoff": handoff,
        }
        state["stage"] = "final"
        state["final"] = payload
        self._save(state)
        self.ledger.append("final", payload)
        fields = dict(payload)
        if handoff:
            fields["next_command"] = handoff["next_command"]
        return receipt("final", **fields)

    def rollback(self) -> dict[str, Any]:
        state = self._load()
        incumbent = (state or {}).get("incumbent")
        if not state or not incumbent:
            return inconclusive("rollback", "no incumbent to restore")
        self._restore(state)
        state["identity"] = incumbent.get("identity") or state.get("identity")
        state["stage"] = "active"
        self._save(state)
        self.ledger.append("rollback", {"incumbent": incumbent})
        return receipt("rollback", incumbent=incumbent)

    def show_ledger(self, limit: int = 50) -> dict[str, Any]:
        return receipt("ledger", events=self.ledger.read(limit))

    def export_data(
        self, source: str, input_path: Path, output_dir: Path
    ) -> dict[str, Any]:
        try:
            snapshot = export_snapshot(source, input_path, output_dir)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return candidate_failure("data-export", str(exc))
        return receipt("data-export", **snapshot)

    def train_adapter(
        self,
        *,
        adapter_name: str,
        snapshot: Path,
        destination: Path,
        base_revision: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            package = ExternalTrainerAdapter().train(
                adapter_name=adapter_name,
                snapshot=snapshot,
                destination=destination,
                base_revision=base_revision,
                params=params or {},
            )
        except (OSError, ValueError) as exc:
            return candidate_failure("train", str(exc))
        return receipt("train", **package)

    def load_adapter(
        self,
        artifact: Path,
        model_root: Path | None = None,
    ) -> dict[str, Any]:
        try:
            binding = bind_adapter(
                self.workdir,
                artifact,
                model_root=model_root or self._intent_path("model_root"),
            )
        except (OSError, ValueError) as exc:
            return candidate_failure("load-adapter", str(exc))
        return receipt("load-adapter", **binding)

    def qualify(self, snapshot: Path, artifact: Path | None = None) -> dict[str, Any]:
        target = artifact
        if target is None:
            binding = load_binding(self.workdir)
            if binding and binding.get("path"):
                target = Path(str(binding["path"]))
        if target is None:
            return inconclusive("qualify", "candidate adapter is required")
        try:
            scored = qualify_adapter(target, snapshot)
        except (OSError, ValueError) as exc:
            return inconclusive("qualify", str(exc))
        return receipt("qualify", **scored)

    def publish_agent_config(self, config_path: Path, output: Path) -> dict[str, Any]:
        try:
            payload = prepare_agent_config(config_path, output)
        except (OSError, ValueError) as exc:
            return candidate_failure("agent-config", str(exc))
        return receipt("agent-config", **payload)

    def _evaluate(self, state: dict[str, Any]) -> dict[str, Any]:
        binding = load_binding(self.workdir)
        adapter_path = None
        if binding and binding.get("path"):
            adapter_path = Path(str(binding["path"]))
        measure = (state.get("measure") or {}).get("path")
        return self.evaluator.evaluate(
            intent=state["intent"],
            workdir=self.workdir,
            adapter_path=adapter_path,
            frozen_scope=state.get("scope"),
            measure_plan=Path(str(measure)) if measure else None,
        )

    def _identity(self, intent: dict[str, Any], measure_path: Path) -> dict[str, Any]:
        paths = intent.get("paths") or {}
        binding = load_binding(self.workdir)
        adapter = _optional_path(paths.get("adapter"))
        if binding and binding.get("path"):
            adapter = Path(str(binding["path"]))
        return collect_identity(
            Path(str(paths.get("source_root") or ".")),
            Path(str(paths.get("config") or "config.yaml")),
            model_root=_optional_path(paths.get("model_root")),
            adapter_path=adapter,
            data_path=_optional_path(paths.get("data")),
            measure_path=measure_path,
            workdir=self.workdir,
        ).as_dict()

    def _intent_path(self, key: str) -> Path | None:
        state = self._load() or {}
        paths = (state.get("intent") or {}).get("paths") or {}
        return _optional_path(paths.get(key))

    def _restore(self, state: dict[str, Any]) -> None:
        snapshot = ((state.get("incumbent") or {}).get("snapshot")) or state.get(
            "snapshot"
        )
        if snapshot:
            self.actuator.restore(self.workdir, snapshot)

    def _require(self, stage: str) -> dict[str, Any] | None:
        state = self._load()
        if state is None:
            return None
        current = str(state.get("stage") or "")
        if stage == "baselined" and current in {"baselined", "active", "final"}:
            return state
        if current != stage and not (
            stage == "started" and current in {"started", "baselined", "active"}
        ):
            return None
        return state

    def _load(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None

    def _save(self, state: dict[str, Any]) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.state_path)


def _optional_path(value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    return Path(text).expanduser()
