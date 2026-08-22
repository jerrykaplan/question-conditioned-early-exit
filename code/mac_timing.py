"""Wall-clock timing of early exit on Apple silicon.

Measures elapsed time per token for the unmodified model and for the
mixed-depth early-exit system at several exit rates, on the same prompts, in
the same session, interleaved.

The readout matrix is randomly initialized: timing depends on its shape, not
its values. Exit decisions are imposed at fixed rates rather than computed
from confidence, so this measures the cost of a given exit rate, not whether
that rate is achievable. Achievable rates are established separately.

Usage:  python3 mac_timing.py            (defaults: 5 reps, 150 tokens)
        python3 mac_timing.py 3 100      (reps, tokens per run)
"""
import time, sys, json, statistics as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
NTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 150
D = 14                     # exit depth used throughout the paper
RATES = [("full", 0.0), ("prose 26%", 0.26), ("extract 52%", 0.52), ("arith 60%", 0.60)]
PROMPT = "Explain why the seasons change."

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {dev}")
tok = AutoTokenizer.from_pretrained(MODEL)
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(dev).eval()
cfg = m.config
L, NL = m.model.layers, cfg.num_hidden_layers
emb, rot, fnorm, head = m.model.embed_tokens, m.model.rotary_emb, m.model.norm, m.lm_head
NH = cfg.num_attention_heads
NKV = getattr(cfg, "num_key_value_heads", NH)
HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH
H = cfg.hidden_size
g = torch.Generator().manual_seed(0)
A = (torch.randn(H, H, generator=g) * (1.0 / H**0.5)).to(dev).half()
b = torch.zeros(H, device=dev, dtype=torch.half)

class Cache:
    def __init__(s): s.k = [None]*NL; s.v = [None]*NL
    def add(s, i, k, v):
        s.k[i] = k if s.k[i] is None else torch.cat([s.k[i], k], 2)
        s.v[i] = v if s.v[i] is None else torch.cat([s.v[i], v], 2)
    def T(s, i): return 0 if s.k[i] is None else s.k[i].shape[2]

def kv_proj(layer, h, pos):
    hn = layer.input_layernorm(h)
    k = layer.self_attn.k_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
    v = layer.self_attn.v_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
    cos, sin = rot(h, pos); _, k = apply_rotary_pos_emb(k, k, cos, sin)
    return k, v

def blk(layer, h, pos, cache, li):
    hn = layer.input_layernorm(h)
    q = layer.self_attn.q_proj(hn).view(1, -1, NH, HD).transpose(1, 2)
    k = layer.self_attn.k_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
    v = layer.self_attn.v_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
    cos, sin = rot(h, pos); q, k = apply_rotary_pos_emb(q, k, cos, sin)
    cache.add(li, k, v)
    K, V = cache.k[li], cache.v[li]
    rep = NH // NKV
    K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
    Tq, Tk = q.shape[2], K.shape[2]
    mask = torch.triu(torch.full((Tq, Tk), float("-inf"), device=h.device,
                                 dtype=q.dtype), Tk - Tq + 1)
    o = torch.nn.functional.scaled_dot_product_attention(q, K, V, attn_mask=mask)
    o = o.transpose(1, 2).reshape(1, -1, NH * HD)
    h = h + layer.self_attn.o_proj(o)
    return h + layer.mlp(layer.post_attention_layernorm(h))

@torch.no_grad()
def run(rate, ntok):
    """Generate ntok tokens; a deterministic 1-in-k pattern imposes the exit rate."""
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
        add_generation_prompt=True, return_tensors="pt").to(dev)
    cache = Cache(); T0 = ids.shape[1]
    pos = torch.arange(T0, device=dev)[None]
    h = emb(ids)
    for li in range(D): h = blk(L[li], h, pos, cache, li)
    hD = h
    for li in range(D, NL): h = blk(L[li], h, pos, cache, li)
    cur = int(head(fnorm(h[:, -1:]))[0, -1].argmax())
    gh, gp = [], []
    acc = 0.0
    for n in range(ntok):
        ip = torch.tensor([[T0 + n]], device=dev)
        h = emb(torch.tensor([[cur]], device=dev))
        for li in range(D): h = blk(L[li], h, ip, cache, li)
        hD = h; gh.append(hD); gp.append(ip)
        lg = head(fnorm(hD[:, -1:] @ A.T + b))       # readout: always paid
        acc += rate
        exit_now = acc >= 1.0
        if exit_now:
            acc -= 1.0
            cur = int(lg[0, -1].argmax())
        else:
            before = T0 + n
            for li in range(D, NL):
                miss = before - cache.T(li)
                if miss > 0:
                    hh = torch.cat(gh[-(miss+1):-1], 1) if miss < len(gh) else torch.cat(gh[:-1], 1)
                    pp = torch.cat(gp[-(miss+1):-1], 1) if miss < len(gp) else torch.cat(gp[:-1], 1)
                    k, v = kv_proj(L[li], hh, pp); cache.add(li, k, v)
            h = hD
            for li in range(D, NL): h = blk(L[li], h, ip, cache, li)
            cur = int(head(fnorm(h[:, -1:]))[0, -1].argmax())
    return

def timed(rate, ntok):
    if dev == "mps": torch.mps.synchronize()
    t0 = time.perf_counter()
    run(rate, ntok)
    if dev == "mps": torch.mps.synchronize()
    return ntok / (time.perf_counter() - t0)

print(f"warm-up ...", flush=True)
timed(0.0, 20)
results = {name: [] for name, _ in RATES}
for r in range(REPS + 1):
    for name, rate in RATES:
        tps = timed(rate, NTOK)
        if r > 0: results[name].append(tps)          # discard first full round
        print(f"  rep {r} {name:>12}: {tps:6.2f} tok/s", flush=True)

print("\n=== MEDIAN TOKENS PER SECOND ===")
base = st.median(results["full"])
for name, _ in RATES:
    med = st.median(results[name])
    print(f"{name:>12}: {med:6.2f} tok/s   speedup {med/base:.3f}")
json.dump({k: v for k, v in results.items()}, open("mac_timing_results.json", "w"), indent=1)
print("\nwritten: mac_timing_results.json")
