# Qwen4-35B-A3B on Google Colab L4

Companion to [**colab-g4-glm53**](../colab-g4-glm53) for the G4 path. Use this
profile when the G4 pool returns `503 Service Unavailable`, or when you want a
much cheaper box: an **L4 (24 GB)** at **2.73 CU/hr** serving
`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` with stock `llama.cpp`.

Measured 2026-12-08 on Colab L4 with the prebuilt `llama-b13051` CUDA 13.5
binary (no compile step):

| Metric | Value |
|---|---|
| Generation | **~50 tok/s** (48.7 short prompt / 52.6 at 13k context) |
| Prefill | **~2,000–2,400 tok/s** |
| 12,963-token prompt (Claude Code-sized) | **9.5 s** end to end |
| Trivial Claude Code turn (11,992 input tokens) | **5.7 s** |
| Agentic write-file + run-file task | ~82 s |
| VRAM | 20,210 / 23,034 MiB |
| Burn rate | **2.73 CU/hr** (≈42 h on 115 CU) |

## Server command

Allocate an L4 session in the Colab CLI (this profile was measured on a session
named `qwen4-l4`), drop the prebuilt `llama.cpp` build into `/content`, then:

```bash
/content/llama-b13051/llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  -c 24576 -np 1 -ngl 99 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --no-mmproj -b 2048 -ub 512 \
  --host 0.0.0.0 --port 8090
```

- **Context is 24,576** because a real Claude Code request is ~13.6k tokens and
  the L4 has no room for a 32k fp16 KV cache next to 20 GB of weights.
- **Q8_0 KV + `-fa on`** keeps the cache on the GPU. Flash attention is required
  for quantized KV.
- **`--no-mmproj`** frees ~1 GiB by skipping the vision projector. `-hf` loads
  it automatically otherwise; this profile is text-only.
- Colab's internal service occupies port `8080`, so the server binds `8090` and
  the tunnel maps it to local `18100`.

## Tunnel

The tunnel script in the sibling G4 folder is generic and takes the session name
and local port:

```bash
../colab-g4-glm53/tunnel.sh qwen4-l4 18100        # foreground
../colab-g4-glm53/tunnel.sh qwen4-l4 18100 --bg   # background
```

It is ready when `http://127.0.0.1:18100/v1/models` returns `200`.

## Claude Code

`llama.cpp` serves Anthropic's `/v1/messages` natively, so no translation proxy
is needed:

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:18100" \
ANTHROPIC_AUTH_TOKEN="sk-local" \
ANTHROPIC_MODEL="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS" \
ANTHROPIC_SMALL_FAST_MODEL="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS" \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=24576 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 \
claude --model "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
```

Both variables are required:

- Claude Code does not recognise this model id and otherwise assumes a **1M**
  window.
- Its default 32k output reserve leaves no room for a 13.6k prompt inside a 24k
  window, so it fails instantly with `Prompt is too long` — hence the 4,096
  output cap.
- Do **not** set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` below 100k; values under
  100,000 are rejected and treated as the 100k minimum.

## Verification

`long_prompt_test.py` sends a ~13k-token prompt and prints prefill/decode speeds
plus the server's token counts — the check that caught the KV regression:

```bash
python3 long_prompt_test.py
```

## Pitfalls

1. **Never use `--no-kv-offload` here.** With KV in host RAM every generated
   token drags the whole cache across PCIe: generation collapsed to **5.6 tok/s**
   (~175 ms/token) at 32k context. Keeping the cache on the GPU with
   `-fa on --cache-type-k q8_0 --cache-type-v q8_0` gave an **8.7× speedup**
   (5.6 → ~50 tok/s).
2. **`pkill -f llama-server` kills its own wrapper.** The pattern appears in the
   invoking `bash -c` argv, so the shell dies too (exit `143`). Use
   `pkill -x llama-server`.
3. **`colab ssh --force` tears down the tunnel.** The tunnel *is* an SSH
   session, so `--force` (needed to clear stale sessions / `429`) kills it.
   Re-run `tunnel.sh` after any `--force` call.
4. **The Colab CLI allows one SSH connection at a time** (`429` otherwise), so
   log inspection and tunneling cannot run concurrently.
5. **`/content` is ephemeral:** `colab stop` deletes the VM, the prebuilt
   `llama.cpp` build, and the model cache.

## Stop

```bash
pkill -f "127.0.0.1:18100:127.0.0.1:8090"   # local tunnel
colab stop -s qwen4-l4
colab usage
```
