"""NeuralTrimmer agent loop: an LLM edits TimesFM 2.5's weights through a sandboxed kernel and a forward-pass tool.

Mirrors the harness of "Sparks of Weight Space Programming" (RikiyaT/lm_understand-logs, Experiment 8):
one model call per turn, the model has no tools of its own, every reply must hold exactly one ```python or
```forward block, the printed result is the next message, a budget of forward passes and Python runs, and a
fresh conversation (handoff with the task, the agent's notes and its current edit) every HANDOFF_EVERY turns.

Backends: "claude" (Claude Code headless, e.g. claude-sonnet-5-5) and "codex" (codex exec, e.g. gpt-6-astra).

Usage:  uv run python -m neuraltrimmer.harness --run runs/s55_p50 --passes 50 --model claude-sonnet-5-5
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_HOME = Path.home() / ".local/share/neuraltrimmer/agent_home"   # outside every git repo: no CLAUDE.md, no memory
MAX_OUTPUT_CHARS = 10_000
HANDOFF_EVERY = 40
MAX_FORMAT_RETRIES = 3
SYSTEM_PROMPT = "Answer the user's request."

BLOCK = re.compile(r"```(python|forward)[ \t]*\n(.*?)```", re.S)


# --------------------------------------------------------------------------------------------- backends
class ClaudeBackend:
    def __init__(self, model: str, effort: str, cwd: Path):
        self.model, self.effort, self.cwd = model, effort, cwd
        self.session: str | None = None

    def new_conversation(self):
        self.session = None

    def send(self, message: str, turn_dir: Path) -> str:
        base = ["claude", "-p", "--model", self.model, "--effort", self.effort, "--tools", "",
                "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "local",
                "--settings", json.dumps({"autoMemoryEnabled": False}),
                "--system-prompt", SYSTEM_PROMPT, "--output-format", "json"]
        env = {**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
        resuming = self.session is not None
        for attempt in range(6):
            if resuming:
                cmd = base + ["--resume", self.session]
            else:  # a new conversation; a failed first call may have left a half-made session, so use a fresh id
                self.session = str(uuid.uuid4())
                cmd = base + ["--session-id", self.session]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, input=message, capture_output=True, text=True, cwd=self.cwd, env=env,
                                   timeout=4 * 3600)
                out, err, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                out, err, rc = "", f"timeout after {e.timeout}s", -1
            try:
                d = json.loads(out)
            except json.JSONDecodeError:
                d = {"is_error": True, "result": out[-2000:] + err[-2000:]}
            (turn_dir / f"run_{attempt}.json").write_text(json.dumps(
                {"cmd": cmd, "returncode": rc, "seconds": round(time.time() - t0, 1),
                 "response": {k: d.get(k) for k in ("session_id", "total_cost_usd", "usage", "num_turns", "is_error",
                                                    "duration_ms", "modelUsage", "stop_reason")}},
                indent=1, default=str))
            if not d.get("is_error") and d.get("result") is not None:
                return d["result"]
            wait = min(1800, 60 * 2 ** attempt)
            (turn_dir / "errors.log").open("a").write(f"attempt {attempt}: {str(d.get('result'))[:2000]}\nretry in {wait}s\n")
            time.sleep(wait)
        raise RuntimeError("backend failed 6 times; see errors.log")


class CodexBackend:
    """codex exec with the user config, rules and AGENTS.md ignored and every tool route switched off.

    Probe on 2026-11-04 (codex-cli 0.164.0, gpt-6-astra): the model still SEES functions.exec, wait,
    request_user_input and collaboration.* tool names, but exec fails closed ("code-mode host is disabled"), the
    shell tool is off and web search is disabled, so it cannot read the disk (sealed data) or the network.
    Any tool attempt is counted in turn_dir/tool_attempts.json and the agent's last message is used as its reply.
    """
    DISABLE = ["shell_tool", "unified_exec", "view_image", "image_generation", "multi_agent", "plugins", "apps",
               "browser_use", "browser_use_external", "computer_use", "in_app_browser", "goals", "skill_search",
               "tool_suggest", "sleep_tool", "hooks", "memories", "remote_plugin", "workspace_dependencies",
               "code_mode_host"]

    def __init__(self, model: str, effort: str, cwd: Path):
        self.model, self.effort, self.cwd = model, effort, cwd
        self.thread: str | None = None
        self.tool_attempts = 0

    def new_conversation(self):
        self.thread = None

    def _opts(self) -> list[str]:
        o = ["--json", "-m", self.model, "-c", f'model_reasoning_effort="{self.effort}"', "--ignore-user-config",
             "--ignore-rules", "--skip-git-repo-check", "-c", 'sandbox_mode="read-only"', "-c", 'web_search="disabled"',
             "-c", "project_doc_max_bytes=0"]
        for f in self.DISABLE:
            o += ["--disable", f]
        return o

    def send(self, message: str, turn_dir: Path) -> str:
        for attempt in range(6):
            if self.thread:
                cmd = ["codex", "exec", "resume"] + self._opts() + [self.thread, "-"]
            else:
                cmd = ["codex", "exec"] + self._opts() + ["-"]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, input=message, capture_output=True, text=True, cwd=self.cwd,
                                   timeout=4 * 3600)
                out, err, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                out, err, rc = "", f"timeout after {e.timeout}s", -1
            (turn_dir / f"events_{attempt}.jsonl").write_text(out)
            text, usage, tools = "", None, []
            for line in out.splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "thread.started" and ev.get("thread_id"):
                    self.thread = ev["thread_id"]
                if ev.get("type") == "turn.completed":
                    usage = ev.get("usage")
                item = ev.get("item") or {}
                kind = item.get("type")
                if kind in ("agent_message", "assistant_message") and item.get("text"):
                    text = item["text"]
                elif kind and kind not in ("reasoning", "error") and ev.get("type") == "item.completed":
                    tools.append(item)
            if tools:
                self.tool_attempts += len(tools)
                (turn_dir / "tool_attempts.json").write_text(json.dumps(tools, indent=1, default=str))
            (turn_dir / f"run_{attempt}.json").write_text(json.dumps(
                {"cmd": cmd, "returncode": rc, "seconds": round(time.time() - t0, 1), "thread": self.thread,
                 "usage": usage, "tool_attempts": len(tools), "stderr_tail": err[-1500:]}, indent=1, default=str))
            if rc == 0 and text:
                return text
            wait = min(1800, 60 * 2 ** attempt)
            (turn_dir / "errors.log").open("a").write(f"attempt {attempt}: rc={rc} {err[-2000:]}\nretry in {wait}s\n")
            time.sleep(wait)
        raise RuntimeError("backend failed 6 times; see errors.log")


# ----------------------------------------------------------------------------------------------- state
class Run:
    def __init__(self, run_dir: Path, passes: int, max_python: int, backend_name: str, model: str, effort: str,
                 prompt_file: Path):
        self.dir = run_dir
        self.work = run_dir / "work"
        self.turns = run_dir / "turns"
        self.state_path = run_dir / "state.json"
        for d in (self.work, self.turns, run_dir / "requests"):
            d.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"budget": passes, "max_python": max_python, "backend": backend_name, "model": model,
                          "effort": effort, "prompt": prompt_file.name, "turn": 0, "python_runs": 0, "passes": 0,
                          "failed_requests": 0, "handoffs": 0, "since_handoff": 0, "session": None,
                          "format_retries": 0, "kernel_restarts": 0, "done": False, "next": None,
                          "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.task = prompt_file.read_text().replace("{PASSES}", str(self.state["budget"])).replace(
            "{MAX_PYTHON}", str(self.state["max_python"]))
        (run_dir / "message.txt").write_text(self.task)

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def log(self, kind: str, **kw):
        with (self.dir / "tool_calls.jsonl").open("a") as f:
            f.write(json.dumps({"kind": kind, "turn": self.state["turn"], "time": time.strftime("%H:%M:%S"), **kw},
                               default=str) + "\n")

    def driver(self, text: str):
        with (self.dir / "driver.log").open("a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")


def _cut(s: str) -> str:
    if len(s) <= MAX_OUTPUT_CHARS:
        return s
    half = MAX_OUTPUT_CHARS // 2
    return s[:half] + f"\n... [{len(s) - MAX_OUTPUT_CHARS} characters cut] ...\n" + s[-half:]


def _ascii(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


def handoff_message(run: Run) -> str:
    st = run.state
    notes = (run.work / "notes.md").read_text() if (run.work / "notes.md").exists() else "(no /work/notes.md yet)"
    edits = sorted(p.stem for p in (run.work / "edited").glob("*.npy")) if (run.work / "edited").exists() else []
    return (run.task + "\n\nHANDOFF. This conversation continues an earlier one that reached its length limit. "
            f"Used so far: {st['passes']} of {st['budget']} forward passes and {st['python_runs']} of "
            f"{st['max_python']} Python runs. The kernel was restarted for the new conversation: its variables are "
            f"gone, the files in /work are kept. Current edit (/work/edited): {edits or 'none'}.\n"
            f"Your notebook /work/notes.md:\n```\n{_cut(notes)}\n```\n"
            + (f"\nThe last output you received:\n{st['next']}\n" if st.get("next") else "")
            + "\nContinue the task.")


# ------------------------------------------------------------------------------------------------ loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--passes", type=int, default=50)
    ap.add_argument("--max-python", type=int, default=300)
    ap.add_argument("--backend", default="claude", choices=["claude", "codex"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="max")
    ap.add_argument("--prompt", type=Path, default=ROOT / "prompts" / "task_v1.md")
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--kernel-timeout", type=int, default=900)
    args = ap.parse_args()

    from .data import PRACTICE_DIR
    from .model import checkpoint_path
    from .sandbox import Kernel
    from .server import ForwardServer, RequestError

    run = Run(args.run.resolve(), args.passes, args.max_python, args.backend, args.model, args.effort, args.prompt)
    st = run.state
    cwd = AGENT_HOME / run.dir.name
    cwd.mkdir(parents=True, exist_ok=True)
    backend = (ClaudeBackend if st["backend"] == "claude" else CodexBackend)(st["model"], st["effort"], cwd)
    if st["backend"] == "claude":
        backend.session = st.get("session")
    else:
        backend.thread = st.get("session")
    kernel = Kernel(run.work, ROOT / "model_view", checkpoint_path(), PRACTICE_DIR, timeout=args.kernel_timeout)
    kernel.start()
    server = ForwardServer(run.work)
    run.driver(f"start: turn {st['turn']}, passes {st['passes']}/{st['budget']}, python {st['python_runs']}/{st['max_python']}")

    message = st["next"] if st["turn"] > 0 and st.get("next") else run.task
    if st["turn"] > 0:  # resumed after a harness restart: start a fresh conversation with the handoff
        backend.new_conversation()
        message = handoff_message(run)
        st["handoffs"] += 1
        st["since_handoff"] = 0
    try:
        while not st["done"] and st["turn"] < args.max_turns:
            if st["since_handoff"] >= HANDOFF_EVERY:
                backend.new_conversation()
                kernel.start()
                message = handoff_message(run)
                st["handoffs"] += 1
                st["since_handoff"] = 0
                run.driver(f"handoff {st['handoffs']} at turn {st['turn'] + 1}")
            st["turn"] += 1
            st["since_handoff"] += 1
            tdir = run.turns / f"t{st['turn']:03d}"
            tdir.mkdir(exist_ok=True)
            (tdir / "prompt.txt").write_text(message)
            reply = backend.send(message, tdir)
            st["session"] = backend.session if st["backend"] == "claude" else backend.thread
            (tdir / "answer.md").write_text(reply)
            blocks = BLOCK.findall(reply)
            budget_left = st["budget"] - st["passes"]

            if len(blocks) == 0:
                if budget_left <= 0:
                    (run.dir / "final_answer.md").write_text(reply)
                    st["done"] = True
                    run.driver(f"final answer at turn {st['turn']}")
                    break
                message = (f"Your reply contained no ```python or ```forward block. The session continues until all "
                           f"{st['budget']} forward passes are used ({budget_left} left; {st['max_python'] - st['python_runs']} "
                           "Python runs left). Reply with your explanation and exactly one block.")
            elif len(blocks) > 1:
                st["format_retries"] += 1
                message = (f"Your reply contained {len(blocks)} code blocks; nothing was run. Send exactly one "
                           "```python or ```forward block per reply.")
            else:
                kind, body = blocks[0]
                if kind == "python":
                    if st["python_runs"] >= st["max_python"]:
                        message = f"All {st['max_python']} Python runs are used; the block was not run."
                    else:
                        st["python_runs"] += 1
                        t0 = time.time()
                        out, ok, notice = kernel.execute(body)
                        run.log("python", n=st["python_runs"], code=body, output=out, ok=ok, notice=notice,
                                seconds=round(time.time() - t0, 1))
                        if notice:
                            st["kernel_restarts"] += 1
                        message = (f"OUTPUT of Python run {st['python_runs']} of at most {st['max_python']}:\n```\n"
                                   f"{_ascii(_cut(out)) if out else '(no output)'}\n```" + (f"\n{notice}" if notice else ""))
                else:
                    if budget_left <= 0:
                        message = (f"All {st['budget']} forward passes are used; the request was not run. Make your final "
                                   "choice (the tensors in /work/edited are submitted) and reply without a code block.")
                    else:
                        k = st["passes"] + st["failed_requests"] + 1
                        (run.dir / "requests" / f"fwd_{k}.json").write_text(body)
                        try:
                            req = json.loads(body)
                            res = server.run(req, st["passes"] + 1)
                            st["passes"] += 1
                            (run.dir / "requests" / f"fwd_{k}.done.json").write_text(json.dumps(res, indent=1))
                            run.log("forward", n=st["passes"], request=req, result=res)
                            left = st["budget"] - st["passes"]
                            message = (f"RESULT of forward pass {st['passes']} of {st['budget']} ({left} left):\n```\n"
                                       f"{_cut(json.dumps(res, indent=1))}\n```")
                            if left == 0:
                                message += ("\nThat was your last forward pass. You may still run Python (for example "
                                            "to restore your best edit into /work/edited). When done, make your final "
                                            "choice and reply without a code block, saying what you changed, the "
                                            "evidence for it and why you expect it to help.")
                        except (json.JSONDecodeError, RequestError) as e:
                            st["failed_requests"] += 1
                            run.log("forward_refused", request=body, error=str(e))
                            message = f"The forward request was refused and does not count against the budget: {e}"
                        except Exception as e:  # server bug: does not count, tell the agent briefly
                            st["failed_requests"] += 1
                            run.log("forward_error", request=body, error=traceback.format_exc())
                            message = f"The forward request failed with an internal error and does not count: {type(e).__name__}: {e}"
            st["next"] = message
            run.save()
    finally:
        run.save()
        kernel.stop()
        run.driver(f"stop: turn {st['turn']}, passes {st['passes']}/{st['budget']}, done={st['done']}")


if __name__ == "__main__":
    main()
