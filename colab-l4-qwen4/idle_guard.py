#!/usr/bin/env python3
"""Idle auto-stop guard for the Colab L4 Qwen4 stack.

The Colab VM bills at 2.73 CU/hr whether or not anything uses it, and Google
does not publish the idle timeout. This guard watches llama-server for real
request activity and stops the whole stack (local SSH tunnel + Colab session)
after a period of silence.

Activity is read from llama-server's `/slots` endpoint: `id_task` increments for
every request and `is_processing` is true while one is running. `/slots` itself
is a cheap GET that does not count as a task, so polling it does not keep the
stack alive. This avoids needing `--metrics` (which would require a restart).

Usage:
    ./idle_guard.py start          # background daemon, 20 min idle default
    ./idle_guard.py status         # is it running? how long until stop?
    ./idle_guard.py stop           # stop the guard only (leaves Colab running)
    ./idle_guard.py run --dry-run  # foreground, log decisions, never stop

Config (flags or env):
    --session / QWEN4_SESSION        Colab session name      (qwen4-l4)
    --port    / QWEN4_PORT           local tunnel port       (18100)
    --idle-minutes / QWEN4_IDLE_MINUTES   silence before stop (20)
    --poll-seconds / QWEN4_POLL_SECONDS   poll interval       (30)
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

STATE_DIR = Path(
    os.environ.get("QWEN4_GUARD_STATE", Path.home() / ".local/state/colab-l4-qwen4")
)
PIDFILE = STATE_DIR / "idle-guard.pid"
STATEFILE = STATE_DIR / "idle-guard.json"
LOGFILE = STATE_DIR / "idle-guard.log"

# Warn about an unreachable server at most this often; it still counts as
# inactivity, so a dead tunnel/session eventually gets stopped.
UNREACHABLE_LOG_EVERY = 300


def colab_bin() -> str:
    found = os.popen("command -v colab 2>/dev/null").read().strip()
    if found:
        return found
    fallback = Path.home() / ".local/bin/colab"
    return str(fallback) if fallback.exists() else "colab"


def log(msg: str) -> None:
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)


def http_json(path: str, port: int, timeout: float = 10.0):
    url = "http://127.0.0.1:%d%s" % (port, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.load(resp), None
    except urllib.error.HTTPError as exc:
        return None, "HTTP %d" % exc.code
    except Exception as exc:  # connection refused, timeout, bad json
        return None, str(exc)


def read_activity(port: int):
    """Return (task_id, busy, prompt_tokens) or (None, None, None)."""
    slots, err = http_json("/slots", port)
    if not isinstance(slots, list) or not slots:
        return None, None, None, err or "empty /slots"
    tasks = [s.get("id_task") for s in slots if isinstance(s.get("id_task"), int)]
    busy = any(bool(s.get("is_processing")) for s in slots)
    tokens = sum(int(s.get("n_prompt_tokens") or 0) for s in slots)
    return (max(tasks) if tasks else -1), busy, tokens, None


def tunnel_pids(port: int):
    """PIDs of local `ssh -N -L ...` tunnel processes for this port.

    Scans /proc instead of `pkill -f`, so the guard can never match (and kill)
    its own shell/argv the way a pattern-based pkill does.
    """
    needle = "127.0.0.1:%d:" % port
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            comm = (entry / "comm").read_text().strip()
            if comm != "ssh":
                continue
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode("utf-8", "replace") for a in argv if a]
        if any(a.startswith("-L") or a.startswith("-R") for a in args) and any(
            needle in a for a in args
        ):
            pids.append(pid)
    return sorted(pids)


def stop_stack(session: str, port: int, dry_run: bool) -> bool:
    pids = tunnel_pids(port)
    log("stop: tunnel pids for port %d: %s" % (port, pids or "none"))
    if dry_run:
        log("stop: dry-run, not stopping session %s" % session)
        return True

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as exc:
            log("stop: SIGTERM %d failed: %s" % (pid, exc))
    for _ in range(10):
        if not tunnel_pids(port):
            break
        time.sleep(0.5)
    for pid in tunnel_pids(port):
        try:
            os.kill(pid, signal.SIGKILL)
            log("stop: SIGKILL %d (tunnel ignored SIGTERM)" % pid)
        except OSError:
            pass

    cmd = [colab_bin(), "stop", "-s", session]
    for attempt in range(1, 4):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except Exception as exc:
            log("stop: attempt %d failed: %s" % (attempt, exc))
            time.sleep(5 * attempt)
            continue
        out = (res.stdout + res.stderr).strip()
        log("stop: attempt %d exit %d: %s" % (attempt, res.returncode, out))
        if res.returncode == 0:
            return True
        time.sleep(5 * attempt)
    return False


def write_state(**kw) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATEFILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(kw, indent=1))
    tmp.replace(STATEFILE)


def read_state() -> dict:
    try:
        return json.loads(STATEFILE.read_text())
    except Exception:
        return {}


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return "idle_guard" in Path("/proc/%d/cmdline" % pid).read_text()
    except OSError:
        return False


def read_pidfile():
    try:
        pid = int(PIDFILE.read_text().strip())
    except Exception:
        return None
    return pid if pid_alive(pid) else None


def human(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds >= 3600:
        return "%dh%02dm" % (seconds // 3600, (seconds % 3600) // 60)
    if seconds >= 60:
        return "%dm%02ds" % (seconds // 60, seconds % 60)
    return "%ds" % seconds


def cmd_run(args) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    existing = read_pidfile()
    if existing and existing != os.getpid():
        log("run: guard already running as pid %d" % existing)
        return 1
    PIDFILE.write_text(str(os.getpid()))

    stop_requested = threading.Event()

    def on_signal(signum, _frame):
        stop_requested.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    idle_seconds = args.idle_minutes * 60
    log(
        "run: pid %d session=%s port=%d idle=%s poll=%ds dry_run=%s"
        % (
            os.getpid(),
            args.session,
            args.port,
            human(idle_seconds),
            args.poll_seconds,
            args.dry_run,
        )
    )

    started = time.time()
    last_activity = started
    last_task = None
    last_tokens = None
    last_unreachable_log = 0.0
    reason = ""

    try:
        while not stop_requested.is_set():
            now = time.time()
            task, busy, tokens, err = read_activity(args.port)

            if task is None:
                if now - last_unreachable_log >= UNREACHABLE_LOG_EVERY:
                    log("run: server unreachable (%s); counting as idle" % err)
                    last_unreachable_log = now
            else:
                if last_task is None:
                    last_task = task
                elif task != last_task:
                    log("run: activity: task %s -> %s" % (last_task, task))
                    last_task = task
                    last_activity = now
                if tokens != last_tokens and last_tokens is not None:
                    last_activity = now
                last_tokens = tokens
                if busy:
                    last_activity = now

            idle_for = time.time() - last_activity
            write_state(
                pid=os.getpid(),
                session=args.session,
                port=args.port,
                idle_seconds=idle_seconds,
                poll_seconds=args.poll_seconds,
                dry_run=args.dry_run,
                started_at=started,
                last_activity=last_activity,
                last_task=last_task,
                busy=bool(busy),
                updated_at=time.time(),
            )

            if idle_for >= idle_seconds:
                # Re-check right before acting: never kill mid-request.
                task2, busy2, _tokens2, _err2 = read_activity(args.port)
                if busy2:
                    log("run: idle threshold hit but a request is running; resetting")
                    last_activity = time.time()
                    continue
                log(
                    "run: idle for %s (threshold %s), stopping stack"
                    % (human(idle_for), human(idle_seconds))
                )
                ok = stop_stack(args.session, args.port, args.dry_run)
                reason = "idle timeout"
                log("run: stop %s" % ("succeeded" if ok else "FAILED"))
                return 0 if ok else 1

            stop_requested.wait(max(1, args.poll_seconds))

        log("run: stopped by signal (leaving stack running)")
        return 0
    finally:
        try:
            if read_pidfile() == os.getpid():
                PIDFILE.unlink()
            write_state(
                pid=0,
                stopped_at=time.time(),
                reason=reason or "signal",
                session=args.session,
                port=args.port,
            )
        except OSError:
            pass


def cmd_start(args) -> int:
    existing = read_pidfile()
    if existing:
        log("start: guard already running as pid %d" % existing)
        return 1
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(LOGFILE, "a", buffering=1)
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--session",
        args.session,
        "--port",
        str(args.port),
        "--idle-minutes",
        str(args.idle_minutes),
        "--poll-seconds",
        str(args.poll_seconds),
    ]
    if args.dry_run:
        argv.append("--dry-run")
    proc = subprocess.Popen(
        argv,
        stdout=logf,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.5)
    if proc.poll() is not None:
        log("start: guard exited immediately; see %s" % LOGFILE)
        return 1
    log("start: guard running as pid %d, idle threshold %s" % (proc.pid, human(args.idle_minutes * 60)))
    log("start: log %s" % LOGFILE)
    return 0


def cmd_stop(_args) -> int:
    pid = read_pidfile()
    if not pid:
        log("stop: no guard running")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(20):
        if not pid_alive(pid):
            log("stop: guard pid %d stopped (Colab session untouched)" % pid)
            return 0
        time.sleep(0.25)
    os.kill(pid, signal.SIGKILL)
    try:
        PIDFILE.unlink()
    except OSError:
        pass
    log("stop: guard pid %d force-killed" % pid)
    return 0


def cmd_status(args) -> int:
    pid = read_pidfile()
    state = read_state()
    task, busy, _tokens, err = read_activity(args.port)
    pids = tunnel_pids(args.port)

    log("status: guard %s" % ("RUNNING pid %d" % pid if pid else "not running"))
    log("status: tunnel %s" % (pids or "not running"))
    if task is None:
        log("status: server unreachable (%s)" % err)
    else:
        log("status: server OK, last task %s, busy=%s" % (task, bool(busy)))

    if pid and state.get("last_activity"):
        idle_for = time.time() - state["last_activity"]
        idle_seconds = state.get("idle_seconds") or args.idle_minutes * 60
        log(
            "status: idle for %s of %s; auto-stop in %s%s"
            % (
                human(idle_for),
                human(idle_seconds),
                human(idle_seconds - idle_for),
                " (dry-run: will not stop)" if state.get("dry_run") else "",
            )
        )
    elif not pid and state.get("stopped_at"):
        log(
            "status: last guard run ended %s ago, reason=%s"
            % (human(time.time() - state["stopped_at"]), state.get("reason", "?"))
        )
    return 0


def main() -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--session", default=os.environ.get("QWEN4_SESSION", "qwen4-l4"))
    common.add_argument("--port", type=int, default=int(os.environ.get("QWEN4_PORT", "18100")))
    common.add_argument(
        "--idle-minutes",
        type=int,
        default=int(os.environ.get("QWEN4_IDLE_MINUTES", "20")),
    )
    common.add_argument(
        "--poll-seconds",
        type=int,
        default=int(os.environ.get("QWEN4_POLL_SECONDS", "30")),
    )
    common.add_argument("--dry-run", action="store_true")

    parser = argparse.ArgumentParser(
        description="Stop the Colab L4 Qwen4 stack after a period of no requests.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("start", "run", "stop", "status"):
        sub.add_parser(name, parents=[common])
    args = parser.parse_args()

    if args.cmd in ("start", "run") and args.idle_minutes <= 0:
        log("error: --idle-minutes must be positive")
        return 2
    return {
        "start": cmd_start,
        "run": cmd_run,
        "stop": cmd_stop,
        "status": cmd_status,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
