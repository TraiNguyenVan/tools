import json, sys, time, urllib.request

URL = "http://127.0.0.1:18100/v1/chat/completions"

# Approximate target prompt size in tokens; ~4 chars/token for this filler.
target = int(sys.argv[1]) if len(sys.argv) > 1 else 13000
repeats = max(1, target // 30)  # one filler copy is ~30 tokens

filler = (
    "The quick brown fox jumps over the lazy dog while the server keeps streaming tokens. "
    "This is filler context used to emulate a large coding-agent system prompt. "
)
prompt = ("You are a coding agent. Read the following context carefully.\n\n"
          + (filler * repeats)
          + "\n\nReply with exactly: LONG_CONTEXT_OK and the number of times the word 'tokens' appears in the context above (estimate is fine).")

payload = {
    "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 200,
    "temperature": 0.2,
    "stream": False,
}

data = json.dumps(payload).encode()
print("target tokens: ~%d | prompt chars: %d" % (target, len(prompt)))
req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=1800) as r:
    out = json.load(r)
dt = time.time() - t0
usage = out.get("usage", {})
print("elapsed: %.1fs" % dt)
print("usage:", usage)
t = out.get("timings", {})
print("prompt tok/s: %.0f | gen tok/s: %.1f" % (t.get("prompt_per_second") or 0, t.get("predicted_per_second") or 0))
msg = out["choices"][0]["message"]
print("content:", (msg.get("content") or "")[:500])
print("reasoning:", (msg.get("reasoning_content") or "")[:200])
