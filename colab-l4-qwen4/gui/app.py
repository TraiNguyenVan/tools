#!/usr/bin/env python3
"""Local control panel for the Colab L4 Qwen4 stack.

Serves a single-page UI on 127.0.0.1 and drives the same pieces the README
documents: `colab start/stop`, the remote llama-server bootstrap, the SSH
tunnel, and `idle_guard.py`. Everything is stdlib only.

    ./app.py                 # serve + open a Chrome app window
    ./app.py --no-open       # serve only (http://127.0.0.1:18200)
    ./app.py --port 18205 --no-open
    QWEN4_GUI_DRY_RUN=1 ./app.py --no-open   # log commands, run none

The backend must stay up while you use it; the tunnel and the Colab session are
independent processes, so closing the window only stops the panel.
"""

import argparse
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import idle_guard  # noqa: E402  (tunnel_pids, guard state helpers)

CONFIG_PATH = HERE / "config.json"
INDEX_PATH = HERE / "index.html"

DEFAULT_CONFIG = {
    "session": "qwen4-l4",
    "gpu": "L4",
    "port": 18100,
    "remote_port": 8090,
    "ctx": 131072,
    "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
    "llama_dir": "/content/llama-b13051",
    "llama_url": (
        "https://github.com/ggml-org/llama.cpp/releases/download/"
        "b13051/llama-b13051-bin-ubuntu-cuda-13.5-x64.tar.gz"
    ),
    "idle_minutes": 20,
}

DRY_RUN = os.environ.get("QWEN4_GUI_DRY_RUN") == "1"


# ---------------------------------------------------------------- config / cli


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        except Exception:
            pass
    cfg["session"] = os.environ.get("QWEN4_SESSION", cfg["session"])
    cfg["port"] = int(os.environ.get("QWEN4_PORT", cfg["port"]))
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")


def colab_bin() -> str:
    return shutil.which("colab") or str(Path.home() / ".local/bin/colab")


def run_cli(cmd, timeout=120):
    if DRY_RUN:
        return 0, "[dry-run] " + " ".join(cmd)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        return 1, str(exc)
    return res.returncode, (res.stdout + res.stderr).strip()


def colab_sessions():
    code, out = run_cli([colab_bin(), "sessions"], timeout=60)
    names = []
    for line in out.splitlines():
        m = re.match(r"^\[([^\]]+)\]", line.strip())
        if not m:
            continue
        name = m.group(1)
        if name == "colab":  # "[colab] No active sessions found on server."
            continue
        names.append(name)
    return names if code == 0 else []


def colab_usage():
    code, out = run_cli([colab_bin(), "usage"], timeout=60)
    usage = {"balance": None, "rate": None, "assignments": None}
    m = re.search(r"Current balance:\s*([\d.]+)", out)
    if m:
        usage["balance"] = float(m.group(1))
    m = re.search(r"Usage rate:\s*([\d.]+)", out)
    if m:
        usage["rate"] = float(m.group(1))
    m = re.search(r"Active assignments:\s*(\d+)", out)
    if m:
        usage["assignments"] = int(m.group(1))
    return usage if code == 0 else usage


# ------------------------------------------------------------------ http utils


def http_json(path, port, timeout=6.0):
    url = "http://127.0.0.1:%d%s" % (port, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.load(resp), None
    except urllib.error.HTTPError as exc:
        return None, "HTTP %d" % exc.code
    except Exception as exc:
        return None, str(exc)


def health(port):
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:%d/health" % port, timeout=4
        ) as resp:
            return resp.status, None
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception as exc:
        return None, str(exc)


# ---------------------------------------------------------------------- status


class Monitor(threading.Thread):
    """Background snapshot builder, so /api/status never blocks on the network."""

    def __init__(self, cfg, jobs):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.jobs = jobs
        self.lock = threading.Lock()
        self.snap = {"ts": time.time()}
        self.sessions_at = 0.0
        self.sessions = []
        self.usage_at = 0.0
        self.usage = {}

    def refresh(self):
        cfg = self.cfg
        now = time.time()
        snap = {"ts": now, "config": cfg}

        if self.jobs.running():
            show = self.sessions if now - self.sessions_at < 600 else []
        else:
            show = None
        if show is None and now - self.sessions_at > 12:
            self.sessions = colab_sessions()
            self.sessions_at = now
            show = self.sessions
        snap["session"] = {
            "name": cfg["session"],
            "present": cfg["session"] in (show or []),
            "others": [s for s in (show or []) if s != cfg["session"]],
        }
        if now - self.usage_at > 90:
            self.usage = colab_usage()
            self.usage_at = now
        snap["usage"] = self.usage

        code, err = health(cfg["port"])
        snap["http"] = code
        snap["http_error"] = err
        if code == 200:
            slots, serr = http_json("/slots", cfg["port"], timeout=6)
            if isinstance(slots, list) and slots:
                tasks = [s.get("id_task") for s in slots if isinstance(s.get("id_task"), int)]
                snap["server"] = {
                    "ctx": slots[0].get("n_ctx"),
                    "task": max(tasks) if tasks else None,
                    "busy": any(bool(s.get("is_processing")) for s in slots),
                    "prompt_tokens": sum(int(s.get("n_prompt_tokens") or 0) for s in slots),
                }
            else:
                snap["server"] = {"error": serr}
        else:
            snap["server"] = None

        snap["tunnel"] = idle_guard.tunnel_pids(cfg["port"])
        gstate = idle_guard.read_state()
        gpid = idle_guard.read_pidfile()
        snap["guard"] = {
            "running": bool(gpid),
            "pid": gpid,
            "state": gstate,
            "idle_for": (now - gstate["last_activity"]) if gstate.get("last_activity") else None,
        }
        snap["job"] = self.jobs.snapshot()

        with self.lock:
            self.snap = snap

    def run(self):
        while True:
            try:
                self.refresh()
            except Exception as exc:
                with self.lock:
                    self.snap = {"ts": time.time(), "error": str(exc)}
            time.sleep(2.5)

    def get(self):
        with self.lock:
            return dict(self.snap)


# ------------------------------------------------------------------------ jobs


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {
            "running": False,
            "kind": None,
            "step": "",
            "log": [],
            "started": None,
            "finished": None,
            "ok": None,
        }

    def running(self):
        with self.lock:
            return self.state["running"]

    def log(self, msg):
        line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
        with self.lock:
            self.state["log"].append(line)
            if len(self.state["log"]) > 800:
                del self.state["log"][:-800]
        print(line, flush=True)

    def step(self, msg):
        with self.lock:
            self.state["step"] = msg
        self.log(msg)

    def start(self, kind, fn):
        with self.lock:
            if self.state["running"]:
                return False, "a job is already running (%s)" % self.state["kind"]
            self.state = {
                "running": True,
                "kind": kind,
                "step": "starting",
                "log": [],
                "started": time.time(),
                "finished": None,
                "ok": None,
            }

        def target():
            ok = False
            try:
                fn(self)
                ok = True
            except Exception as exc:
                self.log("ERROR: %s" % exc)
            finally:
                with self.lock:
                    self.state.update(
                        running=False,
                        step="done" if ok else "failed",
                        finished=time.time(),
                        ok=ok,
                    )

        threading.Thread(target=target, daemon=True).start()
        return True, None

    def snapshot(self):
        with self.lock:
            return dict(self.state, log=list(self.state["log"]))


# ------------------------------------------------------------------- stack ops


def bootstrap_script(cfg):
    d = cfg["llama_dir"]
    return f"""set -euo pipefail
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo none)"
mkdir -p /content
cd /content
if [ ! -x {d}/llama-server ]; then
  echo "downloading llama.cpp prebuilt..."
  curl -fsSL -o /content/llama.tar.gz {cfg['llama_url']}
  mkdir -p {d}
  tar -xzf /content/llama.tar.gz -C {d} --strip-components=1
  rm -f /content/llama.tar.gz
  echo "llama.cpp ready"
else
  echo "llama.cpp already present"
fi
pkill -x llama-server 2>/dev/null || true
sleep 2
echo "starting llama-server (ctx {cfg['ctx']})"
cd /content
nohup {d}/llama-server \\
  -hf {cfg['model']} \\
  -c {cfg['ctx']} -np 1 -ngl 99 -fa on \\
  --cache-type-k q8_0 --cache-type-v q8_0 \\
  --no-mmproj -b 2048 -ub 512 \\
  --host 0.0.0.0 --port {cfg['remote_port']} > /content/qwen4.log 2>&1 &
echo "server pid: $!"
sleep 6
tail -n 4 /content/qwen4.log || true
"""


def remote_script(cfg):
    body = bootstrap_script(cfg)
    b64 = base64.b64encode(body.encode()).decode()
    return (
        "import base64, subprocess\n"
        "script = base64.b64decode(%r).decode()\n"
        "p = subprocess.run(['bash', '-lc', script], capture_output=True, text=True)\n"
        "print(p.stdout[-6000:])\n"
        "if p.returncode:\n"
        "    print(p.stderr[-3000:])\n"
        "    raise SystemExit(p.returncode)\n" % b64
    )


class Stack:
    def __init__(self, cfg, jobs):
        self.cfg = cfg
        self.jobs = jobs
        self.tunnel_proc = None

    # -- session
    def ensure_session(self, job):
        cfg = self.cfg
        job.step("checking for session %s" % cfg["session"])
        if cfg["session"] in colab_sessions():
            job.log("session already running")
            return
        job.step("allocating %s on %s (~1 min)" % (cfg["session"], cfg["gpu"]))
        code, out = run_cli(
            [colab_bin(), "start", "-s", cfg["session"], "--gpu", cfg["gpu"]],
            timeout=600,
        )
        job.log(out.strip()[-1000:] or "(no output)")
        if code != 0:
            raise RuntimeError("colab start failed")

    # -- remote server
    def start_server(self, job):
        cfg = self.cfg
        job.step("bootstrapping llama-server on the VM")
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", prefix="qwen4-bootstrap-", delete=False
        ) as fh:
            fh.write(remote_script(cfg))
            path = fh.name
        try:
            code, out = run_cli(
                [colab_bin(), "exec", "-s", cfg["session"], "-f", path,
                 "--timeout", "600"],
                timeout=900,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        job.log(out.strip()[-2500:] or "(no output)")
        if code != 0:
            raise RuntimeError("remote bootstrap failed")

    def remote_log(self, job):
        """Peek at the remote server: is the process alive, what did it print?"""
        src = (
            "import subprocess\n"
            "p = subprocess.run(['bash', '-lc', 'pgrep -x llama-server; "
            "tail -n 6 /content/qwen4.log'], capture_output=True, text=True)\n"
            "print(p.stdout[-2500:])\n"
        )
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", prefix="qwen4-log-", delete=False
        ) as fh:
            fh.write(src)
            path = fh.name
        try:
            code, out = run_cli(
                [colab_bin(), "exec", "-s", self.cfg["session"], "-f", path,
                 "--timeout", "120"],
                timeout=180,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if out.strip():
            for line in out.strip().splitlines()[-7:]:
                job.log("remote: " + line)
        else:
            job.log("remote: (no output)")

    # -- tunnel
    def start_tunnel(self, job):
        cfg = self.cfg
        if idle_guard.tunnel_pids(cfg["port"]):
            job.log("tunnel already up")
            return
        job.step("opening tunnel 127.0.0.1:%d -> remote %d" % (cfg["port"], cfg["remote_port"]))
        colab = colab_bin()
        cmd = [
            "ssh", "-N",
            "-L", "127.0.0.1:%d:127.0.0.1:%d" % (cfg["port"], cfg["remote_port"]),
            "-i", str(Path.home() / ".ssh/id_ed25519_colab"),
            "-o", "ProxyCommand=%s ssh --proxy-mode -s %s -i %s"
            % (colab, cfg["session"], Path.home() / ".ssh/id_ed25519_colab"),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=20",
            "root@colab",
        ]
        if DRY_RUN:
            job.log("[dry-run] " + " ".join(cmd))
            return
        logf = open("/tmp/qwen4-tunnel.log", "ab", buffering=0)
        self.tunnel_proc = subprocess.Popen(
            cmd, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(40):
            if idle_guard.tunnel_pids(cfg["port"]):
                return
            if self.tunnel_proc.poll() is not None:
                raise RuntimeError("tunnel process exited; see /tmp/qwen4-tunnel.log")
            time.sleep(0.5)
        raise RuntimeError("tunnel did not come up")

    def kill_tunnel(self):
        for pid in idle_guard.tunnel_pids(self.cfg["port"]):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    # -- wait
    def wait_ready(self, job, timeout=1200):
        cfg = self.cfg
        if DRY_RUN:
            job.log("[dry-run] skipping readiness wait")
            return
        job.step("waiting for the model to load (first start ~8 min)")
        t0 = time.time()
        last_note = 0.0
        peeks = [60, 300]
        while time.time() - t0 < timeout:
            elapsed = time.time() - t0
            code, _err = health(cfg["port"])
            if code == 200:
                job.log("server ready after %ds" % elapsed)
                return
            if peeks and elapsed >= peeks[0]:
                peeks.pop(0)
                job.log("peeking at the remote log (%ds)" % elapsed)
                try:
                    self.remote_log(job)
                except Exception as exc:
                    job.log("remote peek failed: %s" % exc)
            if elapsed - last_note > 20:
                job.log("still loading... %ds (health %s)" % (elapsed, code))
                last_note = elapsed
            time.sleep(5)
        raise RuntimeError("server did not become healthy within %ds" % timeout)

    # -- guard
    def arm_guard(self, job, minutes=None):
        cfg = self.cfg
        minutes = minutes or cfg["idle_minutes"]
        if idle_guard.read_pidfile():
            job.log("guard already armed")
            return
        cmd = [sys.executable, str(ROOT / "idle_guard.py"), "start",
               "--session", cfg["session"], "--port", str(cfg["port"]),
               "--idle-minutes", str(minutes)]
        code, out = run_cli(cmd, timeout=60)
        job.log(out.strip() or "(no output)")
        if code != 0:
            raise RuntimeError("could not arm idle guard")

    def disarm_guard(self, job):
        code, out = run_cli(
            [sys.executable, str(ROOT / "idle_guard.py"), "stop"], timeout=60
        )
        job.log(out.strip() or "(no output)")

    # -- composite flows
    def flow_start(self, job, minutes=None):
        self.ensure_session(job)
        self.start_server(job)
        self.start_tunnel(job)
        self.wait_ready(job)
        self.arm_guard(job, minutes)
        job.step("stack ready")

    def flow_restart_server(self, job, minutes=None):
        self.start_server(job)
        self.start_tunnel(job)
        self.wait_ready(job)
        self.arm_guard(job, minutes)
        job.step("server restarted")

    def flow_stop(self, job):
        job.step("disarming idle guard")
        self.disarm_guard(job)
        job.step("closing tunnel")
        self.kill_tunnel()
        for _ in range(10):
            if not idle_guard.tunnel_pids(self.cfg["port"]):
                break
            time.sleep(0.5)
        job.step("stopping Colab session")
        code, out = run_cli(
            [colab_bin(), "stop", "-s", self.cfg["session"]], timeout=300
        )
        job.log(out.strip() or "(no output)")
        if code != 0:
            raise RuntimeError("colab stop failed")
        job.step("stack stopped")


# --------------------------------------------------------------------- handler

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "qwen4-gui/1.0"
    protocol_version = "HTTP/1.1"

    # silence per-request logging; job log is the useful one
    def log_message(self, *_args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except Exception:
            return {}

    # ---------------------------------------------------------------- routing
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, INDEX_PATH.read_bytes(), STATIC_TYPES[".html"])
        if path == "/api/status":
            return self._send(200, self.server.monitor.get())
        if path == "/api/logs":
            which = self.path.split("which=")[-1] if "which=" in self.path else "job"
            return self._send(200, {"text": self._logs(which)})
        return self._send(404, {"error": "not found"})

    def _logs(self, which):
        if which == "job":
            snap = self.server.jobs.snapshot()
            return "\n".join(snap["log"]) or "(no job output yet)"
        path = {
            "guard": Path.home() / ".local/state/colab-l4-qwen4/idle-guard.log",
            "tunnel": Path("/tmp/qwen4-tunnel.log"),
        }.get(which)
        if not path or not path.exists():
            return "(no log yet: %s)" % (path or which)
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError as exc:
            return "(unreadable: %s)" % exc
        return "\n".join(lines[-200:])

    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._body()
        stack = self.server.stack
        jobs = self.server.jobs
        cfg = self.server.cfg

        if path == "/api/chat":
            return self._chat(body)

        if path == "/api/config":
            ctx = body.get("ctx")
            if ctx is not None:
                try:
                    ctx = int(ctx)
                except Exception:
                    return self._send(400, {"error": "bad ctx"})
                if ctx < 4096 or ctx > 1048576:
                    return self._send(400, {"error": "ctx out of range"})
                cfg["ctx"] = ctx
                save_config(cfg)
            return self._send(200, {"config": cfg})

        if path == "/api/stack/start":
            minutes = body.get("idle_minutes") or cfg["idle_minutes"]
            ok, err = jobs.start("start", lambda j: stack.flow_start(j, minutes))
            return self._send(200 if ok else 409, {"started": ok, "error": err})
        if path == "/api/stack/stop":
            ok, err = jobs.start("stop", stack.flow_stop)
            return self._send(200 if ok else 409, {"started": ok, "error": err})
        if path == "/api/server/restart":
            ok, err = jobs.start(
                "restart", lambda j: stack.flow_restart_server(j)
            )
            return self._send(200 if ok else 409, {"started": ok, "error": err})

        if path == "/api/tunnel":
            action = body.get("action")
            if action == "down":
                stack.kill_tunnel()
                return self._send(200, {"tunnel": idle_guard.tunnel_pids(cfg["port"])})
            if action == "up":
                ok, err = jobs.start("tunnel", stack.start_tunnel)
                return self._send(200 if ok else 409, {"started": ok, "error": err})
            return self._send(400, {"error": "action must be up or down"})

        if path == "/api/guard":
            action = body.get("action")
            minutes = body.get("idle_minutes") or cfg["idle_minutes"]
            if action == "on":
                ok, err = jobs.start(
                    "guard", lambda j: stack.arm_guard(j, minutes)
                )
                return self._send(200 if ok else 409, {"started": ok, "error": err})
            if action == "off":
                ok, err = jobs.start("guard", stack.disarm_guard)
                return self._send(200 if ok else 409, {"started": ok, "error": err})
            return self._send(400, {"error": "action must be on or off"})

        if path == "/api/quit":
            self._send(200, {"bye": True})
            threading.Timer(0.4, self.server.shutdown).start()
            return

        return self._send(404, {"error": "not found"})

    # ------------------------------------------------------------------ chat
    def _chat(self, body):
        """Stream llama-server's SSE straight through to the browser."""
        cfg = self.server.cfg
        messages = body.get("messages") or []
        if not messages:
            return self._send(400, {"error": "messages required"})
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "max_tokens": int(body.get("max_tokens") or 2048),
            "temperature": float(body.get("temperature") or 0.6),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if body.get("thinking") is False:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % cfg["port"],
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=1800)
        except Exception as exc:
            return self._send(502, {"error": "model unreachable: %s" % exc})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for line in upstream:
                if not line.startswith(b"data:"):
                    continue
                self.wfile.write(line)
                self.wfile.flush()
        except Exception:
            pass
        finally:
            try:
                upstream.close()
            except Exception:
                pass
        self.close_connection = True


# ------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description="Control panel for the Colab L4 Qwen4 stack")
    ap.add_argument("--port", type=int, default=int(os.environ.get("QWEN4_GUI_PORT", "18200")))
    ap.add_argument("--no-open", action="store_true", help="do not open a browser window")
    args = ap.parse_args()

    cfg = load_config()
    jobs = Jobs()
    monitor = Monitor(cfg, jobs)
    stack = Stack(cfg, jobs)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    httpd.daemon_threads = True
    httpd.cfg = cfg
    httpd.jobs = jobs
    httpd.monitor = monitor
    httpd.stack = stack
    monitor.start()

    url = "http://127.0.0.1:%d" % args.port
    print("control panel: %s" % url, flush=True)
    if DRY_RUN:
        print("DRY RUN: commands are logged, not executed", flush=True)

    if args.no_open:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nbye", flush=True)
        return

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no Chrome found; open %s manually" % url, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return

    proc = subprocess.Popen(
        [chrome, "--app=%s" % url, "--window-size=1500,950",
         "--class=ColabQwen4", "--no-first-run",
         "--no-default-browser-check"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            proc.terminate()
        print("bye", flush=True)


if __name__ == "__main__":
    main()
