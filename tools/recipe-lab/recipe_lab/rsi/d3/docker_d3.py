"""Runs ``ft_trainer`` and the d3 server in a GPU container; implements ``Trainer``."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    ) -> None:
        # Training and serving on one GPU starve each other (measured: requests stalled for 40 minutes),
        # so the server is stopped while a version trains and restarted on the active package after.
        self.pause_server, self.serving = pause_server, None
        self.c, self.host, self.guest, self.port, self.pp = container, Path(host_root), guest_root, port, pythonpath
        self.tmp = self.host / "tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", str(HERE / "ft_trainer.py"), f"{container}:{guest_root}/ft_trainer.py"], check=True)

    def _g(self, p: str | Path) -> str:
        return self.guest + str(p)[len(str(self.host)):]

    def _exec(self, cmd: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(["docker", "exec", self.c, "sh", "-c", f"cd {self.guest} && PYTHONPATH={self.pp} {cmd}"],
                              capture_output=True, text=True, timeout=timeout)

    @staticmethod
    def _dump(path: Path, items: Sequence[Mapping[str, Any]]) -> None:
        path.write_text("".join(json.dumps(dict(i)) + "\n" for i in items))

    def train(self, base: str, items: Sequence[Mapping[str, Any]], out: str, *, epochs: int = 3) -> dict[str, Any]:
        data = self.tmp / f"train_{int(time.time())}.jsonl"
        self._dump(data, items)
        t0 = time.time()
        paused = self.pause_server and self.serving is not None
        if paused:
            self._stop()
        try:
            return self._train(base, data, out, epochs, t0)
        finally:
            if paused:
                self.serve(self.serving)

    def _train(self, base: str, data: Path, out: str, epochs: int, t0: float) -> dict[str, Any]:
        r = self._exec(f"python3 ft_trainer.py train --base {self._g(base)} --data {self._g(data)} --out {self._g(out)} --epochs {epochs}")
        ok = (Path(out) / "ft_note.json").exists()
        info = json.loads((Path(out) / "ft_note.json").read_text()) if ok else {}
        return {"ok": ok, "seconds": time.time() - t0, "log_tail": "\n".join(r.stdout.replace("\r", "\n").splitlines()[-6:]), **info}

    def evaluate(self, pkg: str, items: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, int]]:
        data, outp = self.tmp / f"eval_{int(time.time()*1000)}.jsonl", self.tmp / f"eval_{int(time.time()*1000)}.json"
        self._dump(data, items)
        r = self._exec(f"python3 ft_trainer.py eval --pkg {self._g(pkg)} --data {self._g(data)} --out {self._g(outp)}")
        if not outp.exists():
            raise RuntimeError("eval failed: " + r.stdout[-400:] + r.stderr[-400:])
        return {x["id"]: (x["loss"], x["correct"]) for x in json.loads(outp.read_text())["rows"]}

    def _stop(self) -> None:
        subprocess.run(["docker", "exec", self.c, "sh", "-c", "pkill -f d3_server.py || true"], check=False)
        time.sleep(3)

    def serve(self, pkg: str) -> None:
        self._stop()
        self.serving = pkg
        g = self._g(pkg)
        subprocess.run(["docker", "exec", "-d", self.c, "sh", "-c",
                        f"PYTHONPATH={self.pp} python3 {g}/d3_server.py --device cuda:0 --host 0.0.0.0 --port {self.port} --verify none "
                        f"--name {Path(pkg).name} > {self.guest}/d3server.log 2>&1"], check=True)
        cl = LocalD3Client(url=LOCAL_URL)
        for _ in range(120):
            if cl.healthy():
                return
            time.sleep(2)
        raise RuntimeError("d3 server did not come up")
