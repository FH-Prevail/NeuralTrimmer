"""Host side of the sandboxed kernel: bubblewrap (no network, no GPU, read-only model and practice data) inside a
systemd user scope with a memory cap. Restarts the kernel after a timeout or a crash and says so."""
from __future__ import annotations

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PKG = Path(__file__).resolve().parent


def _site_packages() -> Path:
    return next((VENV / "lib").glob("python3.*/site-packages"))


class Kernel:
    def __init__(self, work: Path, model_view: Path, weights: Path, practice: Path,
                 timeout: int = 900, mem: str = "12G", threads: int = 8):
        self.work, self.model_view, self.weights, self.practice = map(Path, (work, model_view, weights, practice))
        self.timeout, self.mem, self.threads = timeout, mem, threads
        self.proc: subprocess.Popen | None = None
        self.harness = self.work.parent / "harness_ro"
        self.harness.mkdir(parents=True, exist_ok=True)
        for f in ("kernel_main.py", "rules.py"):
            shutil.copy(PKG / f, self.harness / f)
        self.restarts = 0

    def _cmd(self) -> list[str]:
        sp = _site_packages()
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={self.mem}", "-p", "MemorySwapMax=0",
               "--", "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for etc in ("/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives"):
            if os.path.exists(etc):
                cmd += ["--ro-bind", etc, etc]
        cmd += ["--ro-bind", str(VENV), str(VENV),
                "--tmpfs", str(sp / "timesfm"),           # the model package is not importable in the sandbox
                "--ro-bind", str(self.harness), "/harness",
                "--dir", "/model",
                "--ro-bind", str(self.weights.resolve()), "/model/model.safetensors"]
        for p in sorted(self.model_view.iterdir()):
            cmd += ["--ro-bind", str(p), f"/model/{p.name}"]
        cmd += ["--ro-bind", str(self.practice), "/practice",
                "--bind", str(self.work), "/work", "--chdir", "/work",
                "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/work",
                "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "CUDA_VISIBLE_DEVICES", "",
                "--setenv", "OMP_NUM_THREADS", str(self.threads), "--setenv", "MKL_NUM_THREADS", str(self.threads),
                str(VENV / "bin" / "python"), "-I", "/harness/kernel_main.py"]
        return cmd

    def start(self) -> str:
        self.stop()
        log = open(self.work.parent / "kernel_stderr.log", "ab")
        self.proc = subprocess.Popen(self._cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                     start_new_session=True)
        msg = self._read(timeout=300)
        if msg is None:
            raise RuntimeError("kernel did not start; see kernel_stderr.log")
        if not msg.get("ok"):
            raise RuntimeError("kernel prelude failed:\n" + msg.get("output", ""))
        return msg.get("output", "")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=30)
        self.proc = None

    def _read(self, timeout: float) -> dict | None:
        assert self.proc and self.proc.stdout
        deadline = time.time() + timeout
        buf = b""
        fd = self.proc.stdout.fileno()
        while time.time() < deadline:
            r, _, _ = select.select([fd], [], [], min(5.0, max(0.0, deadline - time.time())))
            if r:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    return None  # EOF: the kernel died
                buf += chunk
                if b"\n" in buf:
                    line, _, _ = buf.partition(b"\n")
                    return json.loads(line.decode("utf-8", "replace"))
            elif self.proc.poll() is not None:
                return None
        return {"timeout": True}

    def execute(self, code: str) -> tuple[str, bool, str | None]:
        """Returns (output, ok, notice). notice is set when the kernel was restarted."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((json.dumps({"code": code}) + "\n").encode())
        self.proc.stdin.flush()
        msg = self._read(timeout=self.timeout)
        if msg is None or msg.get("timeout"):
            why = (f"the run exceeded the time limit of {self.timeout} seconds" if msg else
                   f"the kernel died (most likely the memory limit of {self.mem})")
            self.restarts += 1
            self.start()
            return "", False, f"KERNEL RESTARTED: {why}. All variables are lost; files in /work are kept."
        return msg.get("output", ""), bool(msg.get("ok")), None


if __name__ == "__main__":  # smoke test
    import tempfile

    from neuraltrimmer.model import checkpoint_path

    tmp = Path(tempfile.mkdtemp(dir=ROOT / "runs")) if (ROOT / "runs").exists() else Path(tempfile.mkdtemp())
    work = tmp / "work"
    work.mkdir()
    k = Kernel(work, ROOT / "model_view", checkpoint_path(), ROOT / "data" / "practice", timeout=60)
    print(k.start())
    for code in sys.argv[1:] or ["len(NAMES), NAMES[:3], PRACTICE.shape"]:
        print(k.execute(code))
    k.stop()
