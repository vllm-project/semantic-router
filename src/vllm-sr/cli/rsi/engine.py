"""Stage machine for one frozen RSI evaluation attempt."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from cli.parser import ConfigParseError, parse_user_config
from cli.rsi.build import build_candidate
from cli.rsi.contract import (
    candidate_failure,
    inconclusive,
    receipt,
)
from cli.rsi.factory import build_runtime
from cli.rsi.identity import collect_identity
from cli.rsi.measure import load_manifest, run_bench
from cli.rsi.model.load import load_binding
from cli.rsi.model.overlay import (
    bind_runtime_config,
    materialize_runtime_model,
    overlay_root,
)
from cli.rsi.quality import score_benchmark_report
from cli.rsi.runtime import ServiceHandle, StartSpec, TargetRuntime
from cli.rsi.scope import declare_scope, enforce_scope, normalize_layer
from cli.rsi.store import SessionStore
from cli.validator import validate_user_config

_ORDER = {
    "prechecked": 1,
    "serving": 2,
    "ready": 3,
    "warmed": 4,
    "measured": 5,
    "quality": 6,
    "stopped": 7,
}


class EvaluationSession:
    def __init__(
        self,
        *,
        config_path: Path,
        source_root: Path,
        workdir: Path,
        backend: str,
        stack_name: str,
        port_offset: int,
        startup_timeout: float,
        request_timeout: float,
        runtime: TargetRuntime | None = None,
        layer: str = "system",
        model_root: Path | None = None,
        adapter_path: Path | None = None,
        data_path: Path | None = None,
        measure_path: Path | None = None,
        router_bin: Path | None = None,
        campaign_workdir: Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.source_root = source_root
        self.store = SessionStore(workdir)
        self.backend = backend
        self.stack_name = stack_name
        self.port_offset = port_offset
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.runtime = runtime or build_runtime(backend)
        self.layer = normalize_layer(layer)
        self.model_root = model_root
        self.adapter_path = adapter_path
        self.data_path = data_path
        self.measure_path = measure_path
        self.router_bin = router_bin
        self.campaign_workdir = campaign_workdir

    def identity(self) -> dict[str, Any]:
        try:
            identity = self._identity()
        except FileNotFoundError as exc:
            return candidate_failure("identity", str(exc))
        return receipt("identity", identity=identity)

    def scope(self, layer: str | None = None) -> dict[str, Any]:
        try:
            identity = self._identity()
            declared = declare_scope(layer or self.layer, identity)
        except (FileNotFoundError, ValueError) as exc:
            return candidate_failure("scope", str(exc))
        return self.apply_scope(declared, identity)

    def apply_scope(
        self,
        declared: dict[str, Any],
        identity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.store.ensure()
        (self.store.workdir / "scope.json").write_text(
            json.dumps(declared, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        payload = dict(declared)
        if identity is not None:
            payload["identity"] = identity
        return receipt("scope", **payload)

    def build(self) -> dict[str, Any]:
        try:
            built = build_candidate(
                self.source_root,
                self.store.workdir,
                backend=self.backend,
                router_bin=self.router_bin,
            )
        except (OSError, ValueError) as exc:
            return inconclusive("build", str(exc))
        return receipt("build", **built)

    def precheck(self) -> dict[str, Any]:
        identity_receipt = self.identity()
        if identity_receipt["status"] != "completed":
            return identity_receipt | {"stage": "precheck", "passed": False}
        try:
            self._enforce_scope(identity_receipt["identity"])
            config = parse_user_config(str(self.config_path), log_summary=False)
            errors = validate_user_config(config, log_summary=False)
        except (ConfigParseError, OSError, ValueError) as exc:
            failed = candidate_failure("precheck", str(exc), passed=False)
            self._write_session(
                "prechecked", identity_receipt["identity"], None, passed=False
            )
            return failed
        if errors:
            reason = "; ".join(error.message for error in errors)
            self._write_session(
                "prechecked", identity_receipt["identity"], None, passed=False
            )
            return candidate_failure("precheck", reason, passed=False)
        self.store.clear_stop()
        self._write_session(
            "prechecked", identity_receipt["identity"], None, passed=True
        )
        return receipt("precheck", passed=True, identity=identity_receipt["identity"])

    def start_service(self) -> dict[str, Any]:
        session = self.store.load()
        if session is None or session.get("stage") != "prechecked":
            return inconclusive("service", "precheck has not passed")
        if not session.get("passed"):
            return candidate_failure("service", "precheck rejected the candidate")
        adapter = self._adapter_path()
        config_path = self.config_path.resolve()
        if self.model_root is not None and adapter is not None:
            try:
                overlay = materialize_runtime_model(
                    self.model_root,
                    adapter,
                    overlay_root(self.store.workdir),
                )
                config_path = bind_runtime_config(
                    self.config_path,
                    self.store.workdir,
                    self.model_root,
                    Path(overlay["runtime_model"]),
                )
            except (OSError, ValueError) as exc:
                failed = candidate_failure("service", str(exc))
                self._emit_start(failed)
                return failed
        spec = StartSpec(
            config_path=config_path,
            workdir=self.store.workdir,
            stack_name=self.stack_name,
            port_offset=self.port_offset,
            startup_timeout=self.startup_timeout,
            source_root=self.source_root.resolve(),
            router_bin=self.router_bin,
        )
        try:
            handle = self.runtime.start(spec)
        except Exception as exc:
            failed = inconclusive("service", str(exc))
            self._emit_start(failed)
            return failed
        binding = self._binding(session, handle)
        session.update(
            {
                "stage": "serving",
                "handle": handle.as_dict(),
                "binding": binding,
                "service_pid": os.getpid(),
            }
        )
        self.store.save(session)
        started = receipt("service", binding=binding, endpoint=handle.inference_url)
        self._emit_start(started)
        return started

    def hold_service(self) -> None:
        session = self.store.load()
        handle = self._handle(session)
        if handle is None:
            return
        while not self.store.stop_requested() and self.runtime.alive(handle):
            time.sleep(0.2)

    def serve_forever(self) -> dict[str, Any]:
        started = self.start_service()
        if started.get("status") == "completed":
            self.hold_service()
        return started

    def ready(self) -> dict[str, Any]:
        session = self._require("serving")
        handle = self._handle(session)
        if session is None or handle is None:
            return inconclusive("ready", "service is not running")
        if not self.runtime.alive(handle) or not self.runtime.ready(
            handle, self.startup_timeout
        ):
            return inconclusive("ready", "target is not ready")
        current = self._identity()
        if current["config_digest"] != session["identity"]["config_digest"]:
            return inconclusive("ready", "config changed after precheck")
        try:
            self._enforce_scope(current)
        except ValueError as exc:
            return inconclusive("ready", str(exc))
        binding = self._binding(session, handle)
        session["stage"] = "ready"
        session["binding"] = binding
        self.store.save(session)
        return receipt(
            "ready",
            binding=binding,
            ready=True,
            loaded_root=handle.loaded_root,
            loaded_revision=session["identity"]["source_revision"],
        )

    def warmup(self, manifest_path: Path | None) -> dict[str, Any]:
        return self._traffic("warmup", manifest_path, next_stage="warmed")

    def measure(self, manifest_path: Path | None) -> dict[str, Any]:
        return self._traffic("measure", manifest_path, next_stage="measured")

    def quality(self, benchmark_report: Path | None) -> dict[str, Any]:
        session = self._require("measured")
        handle = self._handle(session)
        if session is None or handle is None:
            return inconclusive("quality", "measure has not completed")
        binding = session["binding"]
        try:
            if benchmark_report is not None:
                report_path = benchmark_report
            else:
                stored = session.get("bench_report")
                if not stored:
                    return inconclusive(
                        "quality",
                        "measure did not save an sr-bench report",
                        binding=binding,
                    )
                report_path = Path(stored)
            scored = score_benchmark_report(_read_json(report_path))
            scored["report_path"] = str(report_path)
        except (OSError, ValueError) as exc:
            return inconclusive("quality", str(exc), binding=binding)
        session["stage"] = "quality"
        self.store.save(session)
        return receipt("quality", binding=binding, **scored)

    def stop(self) -> dict[str, Any]:
        session = self.store.load()
        if session is None:
            return receipt("stop", cleanup_complete=True)
        handle = self._handle(session)
        self.store.request_stop()
        cleaned = True
        if handle is not None:
            bind_stack = getattr(self.runtime, "bind_stack", None)
            if callable(bind_stack):
                bind_stack(
                    str(session.get("stack_name") or self.stack_name),
                    int(session.get("port_offset") or self.port_offset),
                )
            cleaned = self.runtime.stop(handle)
        session["stage"] = "stopped"
        self.store.save(session)
        binding = session.get("binding")
        if not cleaned:
            return inconclusive(
                "stop",
                "target cleanup could not be verified",
                binding=binding,
                cleanup_complete=False,
            )
        return receipt("stop", binding=binding, cleanup_complete=True)

    def _traffic(
        self, stage: str, manifest_path: Path | None, *, next_stage: str
    ) -> dict[str, Any]:
        session = self._require("ready")
        handle = self._handle(session)
        if session is None or handle is None:
            return inconclusive(stage, "target is not ready")
        try:
            measured = run_bench(
                load_manifest(manifest_path, backend=self.backend),
                inference_url=handle.inference_url,
                management_url=handle.management_url,
                store_root=self.store.workdir / "sr-bench" / stage,
            )
        except (OSError, ValueError) as exc:
            return inconclusive(stage, str(exc), binding=session.get("binding"))
        session["stage"] = next_stage
        if stage == "measure":
            session["bench_report"] = measured["report_path"]
        self.store.save(session)
        return receipt(stage, binding=session["binding"], **measured)

    def _identity(self) -> dict[str, Any]:
        return collect_identity(
            self.source_root,
            self.config_path,
            model_root=self.model_root,
            adapter_path=self._adapter_path(),
            data_path=self.data_path,
            measure_path=self.measure_path,
            workdir=self.campaign_workdir or self.store.workdir,
        ).as_dict()

    def _adapter_path(self) -> Path | None:
        if self.adapter_path is not None:
            return self.adapter_path
        binding = load_binding(self.store.workdir)
        if binding and binding.get("path"):
            return Path(str(binding["path"]))
        return None

    def _enforce_scope(self, identity: dict[str, Any]) -> None:
        path = self.store.workdir / "scope.json"
        if not path.is_file():
            return
        scope = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(scope, dict):
            raise ValueError("scope.json must be a JSON object")
        enforce_scope(scope, identity)

    def _require(self, minimum: str) -> dict[str, Any] | None:
        session = self.store.load()
        if session is None:
            return None
        current = _ORDER.get(str(session.get("stage")), 0)
        if current < _ORDER[minimum]:
            return None
        return session

    def _handle(self, session: dict[str, Any] | None) -> ServiceHandle | None:
        if not session or not isinstance(session.get("handle"), dict):
            return None
        payload = session["handle"]
        return ServiceHandle(
            backend=str(payload["backend"]),
            pid=int(payload["pid"]),
            inference_url=str(payload["inference_url"]),
            management_url=str(payload["management_url"]),
            loaded_root=str(payload["loaded_root"]),
        )

    def _binding(
        self, session: dict[str, Any], handle: ServiceHandle
    ) -> dict[str, Any]:
        identity = session["identity"]
        adapter = self._adapter_path()
        return {
            "service_id": session["service_id"],
            "backend": handle.backend,
            "layer": self.layer,
            "source_revision": identity["source_revision"],
            "source_digest": identity["source_digest"],
            "config_digest": identity["config_digest"],
            "model_digest": identity.get("model_digest") or "",
            "adapter_digest": identity.get("adapter_digest") or "",
            "adapter_path": str(adapter) if adapter else "",
            "loaded_root": handle.loaded_root,
            "inference_url": handle.inference_url,
            "management_url": handle.management_url,
            "owner_pid": session.get("service_pid") or os.getpid(),
        }

    def _write_session(
        self,
        stage: str,
        identity: dict[str, Any],
        handle: dict[str, Any] | None,
        *,
        passed: bool,
    ) -> None:
        self.store.save(
            {
                "stage": stage,
                "passed": passed,
                "backend": self.backend,
                "layer": self.layer,
                "stack_name": self.stack_name,
                "port_offset": self.port_offset,
                "identity": identity,
                "handle": handle,
                "binding": None,
                "service_id": uuid.uuid4().hex,
            }
        )

    def _emit_start(self, started: dict[str, Any]) -> None:
        path = self.store.workdir / "service.receipt.json"
        path.write_text(
            json.dumps(started, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("benchmark report must be a JSON object")
    return payload
