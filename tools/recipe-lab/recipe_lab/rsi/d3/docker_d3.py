"""Runs ``ft_trainer`` and the d3 server in a GPU container; implements ``Trainer``.

Single-GPU lab layout: chat vLLMs share the card with d3. Training pauses the
d3 server and temporarily stops the cheapest chat model (7B) so LoRA on
d3-flash (9B) can fit without OOM. Artifacts are LoRA adapters plus a merged
serveable package for the stock ``d3_server``.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from recipe_lab.rsi.d3.local import LOCAL_URL, LocalD3Client

HERE = Path(__file__).parent


class DockerD3:
    def __init__(
        self,
        container: str = "d3-local",
        *,
        host_root: str = "/mnt/scratch/ben",
        guest_root: str = "/ben",
        port: int = 8765,
        pythonpath: str = "/ben/pylib",
        pause_server: bool = True,
        free_chat: str = "vllm-q7B",
    ) -> None:
        # Training and serving on one GPU starve each other, so the server is
        # stopped while a version trains and restarted on the active package after.
        self.pause_server, self.serving = pause_server, None
        self.free_chat = free_chat
        self._chat_stopped = False
        self.c, self.host, self.guest, self.port, self.pp = (
            container,
            Path(host_root),
            guest_root,
            port,
            pythonpath,
        )
        self.tmp = self.host / "tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "docker",
                "cp",
                str(HERE / "ft_trainer.py"),
                f"{container}:{guest_root}/ft_trainer.py",
            ],
            check=True,
        )

    def _g(self, p: str | Path) -> str:
        return self.guest + str(p)[len(str(self.host)) :]

    def _exec(
        self, cmd: str, timeout: float | None = None
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                "docker",
                "exec",
                self.c,
                "sh",
                "-c",
                f"cd {self.guest} && PYTHONPATH={self.pp} {cmd}",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    @staticmethod
    def _dump(path: Path, items: Sequence[Mapping[str, Any]]) -> None:
        path.write_text("".join(json.dumps(dict(i)) + "\n" for i in items))

    def _free_vram(self) -> None:
        if self.pause_server:
            self._stop()
        if self.free_chat:
            st = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.free_chat],
                capture_output=True,
                text=True,
                check=False,
            )
            if st.stdout.strip() == "true":
                subprocess.run(
                    ["docker", "stop", self.free_chat], check=False, capture_output=True
                )
                self._chat_stopped = True
                time.sleep(5)

    def _restore_vram(self) -> None:
        if self._chat_stopped and self.free_chat:
            subprocess.run(
                ["docker", "start", self.free_chat], check=False, capture_output=True
            )
            self._chat_stopped = False
            # wait until 7B answers again (best-effort)
            for _ in range(60):
                try:
                    r = subprocess.run(
                        ["curl", "-s", "-m", "2", "http://127.0.0.1:8001/v1/models"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if r.returncode == 0 and r.stdout.strip():
                        break
                except Exception:
                    pass
                time.sleep(2)
        if self.pause_server and self.serving:
            self.serve(self.serving)

    def train(
        self,
        base: str,
        items: Sequence[Mapping[str, Any]],
        out: str,
        *,
        epochs: int = 3,
    ) -> dict[str, Any]:
        data = self.tmp / f"train_{int(time.time())}.jsonl"
        self._dump(data, items)
        t0 = time.time()
        self._free_vram()
        try:
            # Prefer small batches on the shared card; retry once smaller on failure.
            for bs in (2, 1):
                info = self._train(base, data, out, epochs, t0, bs=bs)
                if info.get("ok") or "no improvement" in (info.get("log_tail") or ""):
                    return info
                if (
                    "out of memory" not in (info.get("log_tail") or "").lower()
                    and "oom" not in (info.get("log_tail") or "").lower()
                ):
                    return info
            return info
        finally:
            self._restore_vram()

    def _train(
        self, base: str, data: Path, out: str, epochs: int, t0: float, *, bs: int = 2
    ) -> dict[str, Any]:
        # drop a half-written out dir from a previous OOM attempt
        out_p = Path(out)
        if out_p.exists() and not (out_p / "ft_note.json").exists():
            subprocess.run(["rm", "-rf", str(out_p)], check=False)
        r = self._exec(
            f"python3 ft_trainer.py train --base {self._g(base)} --data {self._g(data)} "
            f"--out {self._g(out)} --epochs {epochs} --bs {bs}",
            timeout=None,
        )
        ok = (Path(out) / "ft_note.json").exists()
        adapter_ok = (Path(out) / "adapter" / "adapter_model.safetensors").exists()
        info = json.loads((Path(out) / "ft_note.json").read_text()) if ok else {}
        log = "\n".join(
            (r.stdout or "").replace("\r", "\n").splitlines()[-12:]
            + (r.stderr or "").splitlines()[-6:]
        )
        return {
            "ok": ok,
            "adapter_ok": adapter_ok,
            "bs": bs,
            "seconds": time.time() - t0,
            "log_tail": log,
            **info,
        }

    def evaluate(
        self, pkg: str, items: Sequence[Mapping[str, Any]]
    ) -> dict[str, tuple[float, int]]:
        data, outp = (
            self.tmp / f"eval_{int(time.time()*1000)}.jsonl",
            self.tmp / f"eval_{int(time.time()*1000)}.json",
        )
        self._dump(data, items)
        r = self._exec(
            f"python3 ft_trainer.py eval --pkg {self._g(pkg)} --data {self._g(data)} --out {self._g(outp)}"
        )
        if not outp.exists():
            raise RuntimeError("eval failed: " + r.stdout[-400:] + r.stderr[-400:])
        return {
            x["id"]: (x["loss"], x["correct"])
            for x in json.loads(outp.read_text())["rows"]
        }

    def _stop(self) -> None:
        subprocess.run(
            ["docker", "exec", self.c, "sh", "-c", "pkill -f d3_server.py || true"],
            check=False,
        )
        time.sleep(3)

    def serve(self, pkg: str) -> None:
        self._stop()
        self.serving = pkg
        g = self._g(pkg)
        subprocess.run(
            [
                "docker",
                "exec",
                "-d",
                self.c,
                "sh",
                "-c",
                f"PYTHONPATH={self.pp} python3 {g}/d3_server.py --device cuda:0 --host 0.0.0.0 --port {self.port} --verify none "
                f"--name {Path(pkg).name} > {self.guest}/d3server.log 2>&1",
            ],
            check=True,
        )
        cl = LocalD3Client(url=LOCAL_URL)
        for _ in range(120):
            if cl.healthy():
                return
            time.sleep(2)
        raise RuntimeError("d3 server did not come up")
