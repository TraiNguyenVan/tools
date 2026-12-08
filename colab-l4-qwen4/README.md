# Qwen4-35B-A3B on Google Colab L4

Companion to [**colab-g4-glm53**](../colab-g4-glm53) for the G4 path. Use this
profile when the G4 pool returns `503 Service Unavailable`, or when you want a
much cheaper box: an **L4 (24 GB)** at **2.73 CU/hr** serving
`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` with stock `llama.cpp`.

Measured 2026-12-08 on Colab L4 with the prebuilt `llama-b13051` CUDA 13.5
binary (no compile step), at a **131,072-token** context:

| Metric | Value |
|---|---|
| Context | **131,072** (24 GB card; 1M needs a bigger GPU) |
| Generation | **~53 tok/s** short prompt, **~53** at 13k, **31** at 120k |
| Prefill | **~2,400 tok/s** at 13k, **2,097 tok/s** at 120k |
| 13,053-token prompt (Claude Code-sized) | **9.6 s** end to end |
| 120,063-token prompt | **58.4 s** end to end |
| Trivial Claude Code turn (11,996 input tokens) | **5.7 s** warm |
| Agentic write-file + run-file task | ~82 s |
| VRAM | **21,240 / 23,034 MiB** at 128k |
| Burn rate | **2.73 CU/hr** (≈42 h on 115 CU) |

## Why 128k fits on 24 GB

Qwen4-35B-A3B is a **hybrid-attention** MoE: only **10 of its 40 layers are full
attention**, with 2 KV heads × 256 head_dim. The KV cache is therefore
**~10.6 KiB/token at q8_0** (20 KiB at fp16) — an order of magnitude smaller than
a dense 35B model:

| Context | KV q8_0 | KV fp16 |
|---|---|---|
| 32k | 0.33 GiB | 0.63 GiB |
| 128k | 1.33 GiB | 2.50 GiB |
| 256k | 2.66 GiB | 5.00 GiB |
| 1M | 10.6 GiB | 20.0 GiB |

Its config declares `max_position_embeddings: 1048576`, so the ceiling on this
card is VRAM, not the model. 128k costs only ~1.3 GiB on top of the ~19.7 GiB of
resident weights.

## Server command

Allocate an L4 session in the Colab CLI (this profile was measured on a session
named `qwen4-l4`), drop the prebuilt `llama.cpp` build into `/content`, then:

```bash
/content/llama-b13051/llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  -c 131072 -np 1 -ngl 99 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --no-mmproj -b 2048 -ub 512 \
  --host 0.0.0.0 --port 8090
```

- **`-c 131072`** is the only flag needed to raise context. `-fa on` is already
  required for quantized KV, and the model needs no rope/YaRN flags.
- **Q8_0 KV + `-fa on`** keeps the cache on the GPU. Flash attention is required
  for quantized KV.
- **`--no-mmproj`** frees ~1 GiB by skipping the vision projector. `-hf` loads
  it automatically otherwise; this profile is text-only.
- **`-np 1`** gives the whole context to one slot; `-np 2` would halve it.
- Colab's internal service occupies port `8080`, so the server binds `8090` and
  the tunnel maps it to local `18100`.

To go beyond ~192k on this card, trade quant for KV headroom:

| Quant | Transformer part | vs IQ4_XS | Rough ceiling on L4 (q8_0) |
|---|---|---|---|
| `UD-Q3_K_XL` | 18.03 GiB | −1.1 GiB | ~192k |
| `UD-IQ3_S` | 17.03 GiB | −2.1 GiB | ~224k |
| `UD-IQ3_XXS` | 16.03 GiB | −3.1 GiB | ~256k |
| `UD-IQ4_XS` *(current)* | 19.11 GiB | — | ~160k |

The GGUF's second split file (~10.7 GiB) is the n-gram/engram table and does not
compete for GPU memory the way the transformer part does.

## Tunnel

The tunnel script in the sibling G4 folder is generic and takes the session name
and local port:

```bash
../colab-g4-glm53/tunnel.sh qwen4-l4 18100        # foreground
../colab-g4-glm53/tunnel.sh qwen4-l4 18100 --bg   # background
```

It is ready when `http://127.0.0.1:18100/v1/models` returns `200`. While the
model downloads and loads, `/health` returns `503`; a cold start took **~7.5
minutes** (30 GB of weights).

## Claude Code

`llama.cpp` serves Anthropic's `/v1/messages` natively, so no translation proxy
is needed:

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:18100" \
ANTHROPIC_AUTH_TOKEN="sk-local" \
ANTHROPIC_MODEL="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS" \
ANTHROPIC_SMALL_FAST_MODEL="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS" \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 \
claude --model "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
```

Both variables matter:

- Claude Code does not recognise this model id and otherwise assumes a **1M**
  window, which makes it compact far too late.
- Its default 32k output reserve is taken out of the context window; cap it
  explicitly so a large prompt still fits. The server must have at least
  `context + output` headroom.
- Do **not** set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` below 100k; values under
  100,000 are rejected and treated as the 100k minimum.

## Verification

`long_prompt_test.py` takes an approximate token target, sends that prompt, and
prints prefill/decode speeds plus the server's real token counts:

```bash
python3 long_prompt_test.py            # ~13k
python3 long_prompt_test.py 120000     # near the 128k limit
```

A 120,063-token prompt returned successfully in 58.4 s, so the window is real,
not just declared.

## Pitfalls

1. **Never use `--no-kv-offload` here.** With KV in host RAM every generated
   token drags the whole cache across PCIe: generation collapsed to **5.6 tok/s**
   (~175 ms/token). Keeping the cache on the GPU with
   `-fa on --cache-type-k q8_0 --cache-type-v q8_0` gave an **8.7× speedup**
   (5.6 → ~50 tok/s).
2. **The first request after a >100k prompt is slow.** The server recycles the
   large KV cache; a 12k Claude Code turn took **31 s** immediately after the
   120k test, then 6–10 s once warm. Sequential work is fine, but don't interleave
   a huge context dump with interactive use and expect the next turn to be fast.
3. **`pkill -f llama-server` kills its own wrapper.** The pattern appears in the
   invoking `bash -c` argv, so the shell dies too (exit `143`). Use
   `pkill -x llama-server`.
4. **`colab ssh --force` tears down the tunnel.** The tunnel *is* an SSH
   session, so `--force` (needed to clear stale sessions / `429`) kills it.
   Re-run `tunnel.sh` after any `--force` call.
5. **The Colab CLI allows one SSH connection at a time** (`429` otherwise), so
   log inspection and tunneling cannot run concurrently. Peek at logs with
   `colab exec -s qwen4-l4 -f script.py` instead.
6. **`/content` is ephemeral:** `colab stop` deletes the VM, the prebuilt
   `llama.cpp` build, and the model cache (~7.5 min to rebuild).

## Idle auto-stop

An idle session still bills **2.73 CU/hr** (~65 CU/day) and Google does not
publish the idle timeout, so `idle_guard.py` stops the whole stack after a period
with no real requests:

```bash
./idle_guard.py start                  # background daemon, 20 min default
./idle_guard.py status                 # running? how long until it stops?
./idle_guard.py stop                   # stop the guard only; Colab keeps running
./idle_guard.py run --dry-run          # foreground, log decisions, never stop
./idle_guard.py start --idle-minutes 45
```

Activity comes from llama-server's `/slots` endpoint: `id_task` increments on
every request and `is_processing` is true while one runs. Both are plain GETs
that do **not** count as tasks, so polling cannot keep the stack alive, and no
server restart with `--metrics` is needed.

When the threshold passes it re-checks that nothing is running, kills only the
local `ssh -N -L` tunnel for the port (found via `/proc`, not `pkill -f`, so it
can never kill its own shell), then runs `colab stop -s qwen4-l4` with retries.
An unreachable server counts as idle, so a session that Colab already reclaimed
or a tunnel that died still gets stopped instead of billing silently.

State and log live in `~/.local/state/colab-l4-qwen4/` (`idle-guard.log` has one
line per activity change and per decision). Env equivalents: `QWEN4_SESSION`,
`QWEN4_PORT`, `QWEN4_IDLE_MINUTES`, `QWEN4_POLL_SECONDS`.

## GUI control panel

`gui/app.py` is a local panel (Python stdlib + one HTML file, no dependencies)
that drives everything above from one window:

```bash
./gui/app.py            # serves http://127.0.0.1:18200 and opens a Chrome app window
./gui/app.py --no-open  # serve only
```

![control panel](gui/panel.png)

- **Start stack** — `colab start`, remote `llama.cpp` bootstrap, tunnel, wait for
  `/health`, arm the idle guard. Idempotent: an existing session or tunnel is
  reused.
- **Restart model server** — re-runs the bootstrap (and picks up a changed
  context size) without losing the VM or the 30 GB model cache.
- **Stop stack** — disarms the guard first, then tunnel, then `colab stop`.
- **Tunnel up/down** and **Guard arm/disarm** for the pieces you want to touch
  individually.
- **Context for next start** — 32k/64k/128k/160k, persisted to `gui/config.json`.
- **Job log** with three tabs (job, guard, tunnel), and a **chat** panel that
  streams from `/v1/chat/completions` through the panel, with tok/s and
  prompt/completion counts.

Closing the window leaves the panel process running (it is local and free);
**quit panel** stops it. Neither affects the Colab session.

For a safe offline smoke test of the orchestration, `QWEN4_GUI_DRY_RUN=1
./gui/app.py --no-open` logs every command instead of running it.

## Stop

```bash
./idle_guard.py stop                        # guard first, or it fires later
pkill -f "127.0.0.1:18100:127.0.0.1:8090"   # local tunnel
colab stop -s qwen4-l4
colab usage
```

Stopping by hand is worth it: leaving the box up overnight costs ~65 CU — more
than half a 115 CU balance — to avoid one ~8-minute cold start.
