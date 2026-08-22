"""Paper 3 pipeline: record -> reference -> lens train -> open-loop sweep ->
closed-loop gate cells -> scoring, across domains and models.

Usage:
  python3 pipeline.py record  MODEL_KEY N_PROMPTS MAXNEW
  python3 pipeline.py ref     MODEL_KEY
  python3 pipeline.py train   MODEL_KEY DEPTH
  python3 pipeline.py sweep   MODEL_KEY DEPTH          (open-loop, all domains)
  python3 pipeline.py closed  MODEL_KEY DEPTH TAU N_TEST MAXNEW
  python3 pipeline.py score   MODEL_KEY

MODEL_KEY in models dict below. All stages checkpoint per unit of work and
exit cleanly on a time budget; rerun to resume.
"""
import numpy as np, torch, json, os, sys, time, glob

MODELS = {
    "q05": "Qwen/Qwen2.5-0.5B-Instruct",
    "q15": "Qwen/Qwen2.5-1.5B-Instruct",
    "q7":  "Qwen/Qwen2.5-7B-Instruct",
    "l8":  "meta-llama/Llama-3.1-8B-Instruct",
}
DOMAINS = {
    "prose":      "prompts.json",
    "code":       "prompts_code.json",
    "extract":    "prompts_extract.json",
    "zh":         "prompts_zh.json",
    "arith":      "prompts_arith.json",
    "support":    "prompts_support.json",
    "prosefixed": "prompts_prosefixed.json",
}
BUDGET = float(os.environ.get("BUDGET", "200"))
T0 = time.time()
def out_of_time(): return time.time() - T0 > BUDGET

def readout_layer_equiv(cfg, V):
    """Layer-equivalents for one lens readout = (lens affine + unembedding) MACs
    divided by one transformer layer's MACs, from the model's actual config."""
    H = cfg.hidden_size
    NH = cfg.num_attention_heads
    NKV = getattr(cfg, "num_key_value_heads", NH)
    HD = getattr(cfg, "head_dim", None) or H // NH
    I = cfg.intermediate_size
    attn = H*NH*HD + 2*H*NKV*HD + NH*HD*H          # q,k,v,o projections
    mlp = 3 * H * I                                 # gate, up, down (SwiGLU)
    per_layer = attn + mlp
    return (H*V + H*H) / per_layer

def load_model(key, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = MODELS[key]
    dt = dtype or (torch.float32 if key == "q05" else torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(name, token=os.environ.get("HF_TOKEN"))
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dt,
            token=os.environ.get("HF_TOKEN"),
            device_map="cuda" if torch.cuda.is_available() else None)
    m.eval()
    return m, tok

def dev(m): return next(m.parameters()).device

# ---------------------------------------------------------------- record
def stage_record(key, n, maxnew):
    m, tok = load_model(key)
    NL = m.config.num_hidden_layers
    for dom, pj in DOMAINS.items():
        d = f"st_{key}_{dom}"; os.makedirs(d, exist_ok=True)
        prompts = json.load(open(pj))
        for qi in range(n):
            p = f"{d}/q{qi:03d}.npz"
            if os.path.exists(p): continue
            enc = tok.apply_chat_template([{"role": "user", "content": prompts[qi]}],
                add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev(m))
            with torch.no_grad():
                o = m.generate(**enc, max_new_tokens=maxnew, do_sample=False,
                               repetition_penalty=1.0, return_dict_in_generate=True,
                               output_hidden_states=True, pad_token_id=tok.eos_token_id)
            steps = [np.stack([h[0, -1, :].float().cpu().numpy() for h in hs])
                     for hs in o.hidden_states]
            S = np.stack(steps).astype(np.float16)
            plen = enc["input_ids"].shape[1]
            toks = o.sequences[0, plen:].cpu().numpy().astype(np.int32)
            np.savez_compressed(p, states=S, tokens=toks)
            if out_of_time():
                print(f"{dom} q{qi} saved; resume", flush=True); return
        print(f"{dom}: recorded {n}", flush=True)
    print("record complete")

# ---------------------------------------------------------------- reference
def stage_ref(key):
    m, tok = load_model(key)
    W_U = m.get_output_embeddings().weight.detach().float()
    NL = m.config.num_hidden_layers
    for dom in DOMAINS:
        d = f"st_{key}_{dom}"; rp = f"{d}/ref.npz"
        if os.path.exists(rp): continue
        files = sorted(glob.glob(f"{d}/q*.npz"))
        if not files: continue
        X, toks = [], []
        for f in files:
            z = np.load(f); X.append(z["states"][:, NL, :].astype(np.float32)); toks.append(z["tokens"])
        X = torch.tensor(np.concatenate(X)).to(W_U.device); toks = np.concatenate(toks)
        thr = np.zeros(len(toks), np.float32); argm = np.zeros(len(toks), np.int64)
        for i in range(0, len(toks), 128):
            lg = X[i:i+128] @ W_U.T
            p = torch.softmax(lg.float(), -1)
            ps, _ = torch.sort(p, -1, descending=True)
            idx = (torch.cumsum(ps, -1) < 0.9).sum(-1)
            thr[i:i+128] = ps[torch.arange(len(ps)), idx].cpu().numpy()
            argm[i:i+128] = p.argmax(-1).cpu().numpy()
        match = float((argm == toks).mean())
        np.savez(rp, thr=thr, argm=argm, match=match)
        print(f"{dom}: ref built, argmax==emitted {100*match:.1f}%", flush=True)
        if out_of_time(): return
    print("ref complete")

# ---------------------------------------------------------------- lens train
def stage_train(key, D, epochs=3, lr=1e-3):
    m, tok = load_model(key)
    W_U = m.get_output_embeddings().weight.detach().float()
    norm_w = m.model.norm.weight.detach().float()
    eps = getattr(m.model.norm, "variance_epsilon", 1e-6)
    H = m.config.hidden_size
    del m
    def rms(x): return x * torch.rsqrt((x**2).mean(-1, keepdim=True) + eps) * norm_w
    X, Y = [], []
    for dom in DOMAINS:
        d = f"st_{key}_{dom}"
        if not os.path.exists(f"{d}/ref.npz"): continue
        ref = np.load(f"{d}/ref.npz"); files = sorted(glob.glob(f"{d}/q*.npz")); off = 0
        ntr = max(1, int(0.8 * len(files)))
        for qi, f in enumerate(files):
            z = np.load(f); S = z["states"]; n = S.shape[0]
            if qi < ntr:
                X.append(S[:, D, :].astype(np.float32)); Y.append(ref["argm"][off:off+n])
            off += n
    X = torch.tensor(np.concatenate(X)).to(W_U.device)
    Y = torch.tensor(np.concatenate(Y).astype(np.int64)).to(W_U.device)
    ck = f"lens_{key}_L{D}.pt"
    A = torch.eye(H, device=W_U.device).requires_grad_(True)
    b = torch.zeros(H, device=W_U.device).requires_grad_(True)
    opt = torch.optim.Adam([A, b], lr=lr); state = {"epoch": 0, "pos": 0}
    if os.path.exists(ck):
        s = torch.load(ck); A.data, b.data = s["A"].to(W_U.device), s["b"].to(W_U.device)
        opt.load_state_dict(s["opt"]); state = s["state"]
    rng = np.random.default_rng(42); BS = 256
    while state["epoch"] < epochs:
        perm = rng.permutation(len(X))
        for _ in range(state["epoch"]): perm = rng.permutation(len(X))
        i = state["pos"]
        while i < len(X):
            idx = perm[i:i+BS]
            loss = torch.nn.functional.cross_entropy(rms(X[idx] @ A.T + b) @ W_U.T, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); i += BS
            if out_of_time():
                state["pos"] = i
                torch.save({"A": A.data.cpu(), "b": b.data.cpu(), "opt": opt.state_dict(),
                            "state": state}, ck)
                print(f"ckpt ep{state['epoch']} {i}/{len(X)} loss {loss.item():.3f}"); return
        state["epoch"] += 1; state["pos"] = 0
        torch.save({"A": A.data.cpu(), "b": b.data.cpu(), "opt": opt.state_dict(),
                    "state": state}, ck)
        print(f"L{D} epoch {state['epoch']} done", flush=True)
    print(f"train L{D} complete")

# ---------------------------------------------------------------- open-loop sweep
def stage_sweep(key, D):
    """Per-domain open-loop analysis at exit depth D. Captures everything the
    closed-loop stage cannot afford to explore:
      - acceptance, exit rate and acceptance-given-exit across thresholds
      - GLOBAL-SAFE vs DOMAIN-CALIBRATED threshold at matched quality (headline)
      - three confidence signals (max-prob, top1-top2 margin, negative entropy)
      - oracle upper bound (perfect per-token knowledge) -> headroom for any gate
      - reliability curve (acceptance by confidence decile) -> calibration quality
      - intrinsic difficulty of the traffic (full-model top-1 prob, entropy)
      - per-answer variance for error bars
    """
    m, tok = load_model(key)
    W_U = m.get_output_embeddings().weight.detach().float()
    norm_w = m.model.norm.weight.detach().float()
    eps = getattr(m.model.norm, "variance_epsilon", 1e-6)
    NL = m.config.num_hidden_layers; H = m.config.hidden_size; V = W_U.shape[0]
    cfg_saved = m.config
    del m
    def rms(x): return x * torch.rsqrt((x**2).mean(-1, keepdim=True) + eps) * norm_w
    s = torch.load(f"lens_{key}_L{D}.pt")
    A, b = s["A"].to(W_U.device), s["b"].to(W_U.device)
    # readout cost in layer-equivalents: unembed MACs / per-layer MACs
    read_eq = readout_layer_equiv(cfg_saved, V)
    TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    res = {"_meta": {"depth": D, "layers": NL, "hidden": H, "vocab": V,
                     "readout_layer_equiv": read_eq}}
    per_dom_arrays = {}
    for dom in DOMAINS:
        d = f"st_{key}_{dom}"
        if not os.path.exists(f"{d}/ref.npz"): continue
        ref = np.load(f"{d}/ref.npz"); files = sorted(glob.glob(f"{d}/q*.npz"))
        ntr = max(1, int(0.8 * len(files))); off = 0
        Xt, Xf, thr, aid = [], [], [], []
        for qi, f in enumerate(files):
            z = np.load(f); S = z["states"]; n = S.shape[0]
            if qi >= ntr:
                Xt.append(S[:, D, :].astype(np.float32))
                Xf.append(S[:, NL, :].astype(np.float32))
                thr.append(ref["thr"][off:off+n]); aid += [qi]*n
            off += n
        if not Xt: continue
        Xt = torch.tensor(np.concatenate(Xt)).to(W_U.device)
        Xf = torch.tensor(np.concatenate(Xf)).to(W_U.device)
        thr = torch.tensor(np.concatenate(thr)).to(W_U.device); aid = np.array(aid)
        N = len(Xt)
        acc = np.zeros(N, np.int8)
        cmax = np.zeros(N, np.float32); cmar = np.zeros(N, np.float32); cent = np.zeros(N, np.float32)
        ftop = np.zeros(N, np.float32); fent = np.zeros(N, np.float32)
        for i in range(0, N, 128):
            lp = torch.softmax(rms(Xt[i:i+128] @ A.T + b) @ W_U.T, -1)
            top2 = torch.topk(lp, 2, -1)
            c, t1 = top2.values[:, 0], top2.indices[:, 0]
            cmax[i:i+128] = c.cpu().numpy()
            cmar[i:i+128] = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy()
            cent[i:i+128] = (-(lp * torch.log(lp + 1e-12)).sum(-1)).neg().cpu().numpy()
            fp = torch.softmax(Xf[i:i+128] @ W_U.T, -1)
            p1 = fp[torch.arange(len(t1)), t1]
            acc[i:i+128] = (p1 >= thr[i:i+128]).cpu().numpy()
            ftop[i:i+128] = fp.max(-1).values.cpu().numpy()
            fent[i:i+128] = (-(fp * torch.log(fp + 1e-12)).sum(-1)).cpu().numpy()
        per_dom_arrays[dom] = dict(acc=acc, cmax=cmax, cmar=cmar, cent=cent, aid=aid)
        row = {"n": int(N), "accept_all": float(acc.mean()),
               "full_top1_prob": float(ftop.mean()), "full_entropy": float(fent.mean()),
               "oracle_exit_rate": float(acc.mean()),   # perfect knowledge = exit on all acceptable
               }
        # per-answer variance of acceptance
        pa = [acc[aid == q].mean() for q in np.unique(aid)]
        row["accept_sd_across_answers"] = float(np.std(pa))
        for sig, arr in (("max", cmax), ("margin", cmar), ("negent", cent)):
            for tau_q in TAUS:
                # thresholds as QUANTILES for margin/negent (scale differs), raw for max
                t = tau_q if sig == "max" else float(np.quantile(arr, 1 - tau_q))
                ex = arr >= t
                row[f"{sig}_t{tau_q}_exit"] = float(ex.mean())
                row[f"{sig}_t{tau_q}_accgiven"] = float(acc[ex].mean()) if ex.any() else 0.0
        # reliability curve on max-prob: acceptance by confidence decile
        q = np.quantile(cmax, np.linspace(0, 1, 11))
        rel = []
        for i in range(10):
            sel = (cmax >= q[i]) & (cmax <= q[i+1])
            rel.append(float(acc[sel].mean()) if sel.any() else 0.0)
        row["reliability_deciles"] = rel
        res[dom] = row
        print(f"{dom}: n={N} accept={row['accept_all']:.3f} "
              f"exit@0.7={row['max_t0.7_exit']:.2f} accgiven={row['max_t0.7_accgiven']:.2f} "
              f"fullp1={row['full_top1_prob']:.2f}", flush=True)
    # ---- GLOBAL-SAFE vs DOMAIN-CALIBRATED threshold at matched quality ----
    BAR = 0.90   # required acceptance-given-exit
    doms = [k for k in res if not k.startswith("_")]
    def exit_at(dom, t):
        a = per_dom_arrays[dom]; ex = a["cmax"] >= t
        return (float(ex.mean()), float(a["acc"][ex].mean()) if ex.any() else 0.0)
    grid = np.arange(0.30, 0.999, 0.01)
    dom_tau, dom_exit = {}, {}
    for dom in doms:
        ok = [t for t in grid if exit_at(dom, t)[1] >= BAR]
        t = min(ok) if ok else 0.99
        dom_tau[dom] = float(t); dom_exit[dom] = exit_at(dom, t)[0]
    # global tau: smallest tau meeting BAR on EVERY domain (worst-case safe)
    ok_all = [t for t in grid if all(exit_at(dom, t)[1] >= BAR for dom in doms)]
    gtau = float(min(ok_all)) if ok_all else 0.99
    comp = {"bar": BAR, "global_tau": gtau, "per_domain": {}}
    for dom in doms:
        ge = exit_at(dom, gtau)[0]
        comp["per_domain"][dom] = {"domain_tau": dom_tau[dom], "domain_exit": dom_exit[dom],
                                   "global_exit": ge, "gain_points": 100*(dom_exit[dom]-ge)}
    res["_threshold_comparison"] = comp
    print(f"\nGLOBAL-SAFE tau={gtau:.2f} (bar={BAR}) vs DOMAIN-CALIBRATED:")
    for dom in doms:
        c = comp["per_domain"][dom]
        print(f"  {dom:>11}: tau={c['domain_tau']:.2f} exit {100*c['global_exit']:.1f}% -> "
              f"{100*c['domain_exit']:.1f}%  (+{c['gain_points']:.1f} pts)", flush=True)
    json.dump(res, open(f"sweep_{key}_L{D}.json", "w"), indent=1)
    np.savez(f"sweepraw_{key}_L{D}.npz",
             **{f"{dom}_{k}": v for dom, a in per_dom_arrays.items() for k, v in a.items()})


# ---------------------------------------------------------------- closed loop
def _mk_generator(m, tok, D, A, b):
    """Mixed-depth generator: exit at D via lens when gated, else full pass with
    state-copied KV fill for skipped positions. Ported from the verified
    mixed_loop.py (resync-1 equivalence checked)."""
    import torch, importlib
    # rotary helper lives in each architecture's module; identical signature
    _mt = getattr(m.config, "model_type", "qwen2")
    try:
        _mod = importlib.import_module(f"transformers.models.{_mt}.modeling_{_mt}")
        apply_rotary_pos_emb = getattr(_mod, "apply_rotary_pos_emb")
    except (ImportError, AttributeError):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    L = m.model.layers; NL = len(L); cfg = m.config
    emb = m.model.embed_tokens; rot = m.model.rotary_emb
    fnorm = m.model.norm; head = m.lm_head
    NKV = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    NH = cfg.num_attention_heads
    HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH; dv = dev(m)

    class Cache:
        def __init__(s): s.k = [None]*NL; s.v = [None]*NL
        def add(s, li, k, v):
            s.k[li] = k if s.k[li] is None else torch.cat([s.k[li], k], 2)
            s.v[li] = v if s.v[li] is None else torch.cat([s.v[li], v], 2)
        def T(s, li): return 0 if s.k[li] is None else s.k[li].shape[2]

    def kv_proj(layer, h, pos):
        hn = layer.input_layernorm(h)
        k = layer.self_attn.k_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
        v = layer.self_attn.v_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
        cos, sin = rot(h, pos)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        return k, v

    def blk(layer, h, pos, cache, li):
        hn = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(hn).view(1, -1, NH, HD).transpose(1, 2)
        k = layer.self_attn.k_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
        v = layer.self_attn.v_proj(hn).view(1, -1, NKV, HD).transpose(1, 2)
        cos, sin = rot(h, pos)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        cache.add(li, k, v)
        K, V = cache.k[li], cache.v[li]
        rep = NH // NKV
        K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
        Tq, Tk = q.shape[2], K.shape[2]
        mask = torch.triu(torch.full((Tq, Tk), float("-inf"), device=dv, dtype=q.dtype), Tk - Tq + 1)
        o = torch.nn.functional.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        o = o.transpose(1, 2).reshape(1, -1, NH * HD)
        h = h + layer.self_attn.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    @torch.no_grad()
    def gen(prompt_ids, max_new, policy, param):
        cache = Cache(); T0_ = prompt_ids.shape[1]
        pos = torch.arange(T0_, device=dv)[None]
        h = emb(prompt_ids)
        for li in range(D): h = blk(L[li], h, pos, cache, li)
        hD = h
        for li in range(D, NL): h = blk(L[li], h, pos, cache, li)
        toks = [int(head(fnorm(h[:, -1:]))[0, -1].argmax())]; kinds = ["F"]
        gh, gp = [], []
        while len(toks) < max_new:
            ip = torch.tensor([[T0_ + len(toks) - 1]], device=dv)
            ids = torch.tensor([[toks[-1]]], device=dv)
            h = emb(ids)
            for li in range(D): h = blk(L[li], h, ip, cache, li)
            hD = h; gh.append(hD); gp.append(ip)
            lg = head(fnorm(hD[:, -1:] @ A.T + b))
            conf = float(torch.softmax(lg[0, -1].float(), -1).max())
            if policy == "resync":
                n = int(param); use_full = (n > 0) and (len(toks) % n == 0)
            else:
                use_full = conf < float(param)
            if use_full:
                before = T0_ + len(toks) - 1
                for li in range(D, NL):
                    miss = before - cache.T(li)
                    if miss > 0:
                        hh = torch.cat(gh[-(miss+1):-1], 1); pp = torch.cat(gp[-(miss+1):-1], 1)
                        k, v = kv_proj(L[li], hh, pp); cache.add(li, k, v)
                h = hD
                for li in range(D, NL): h = blk(L[li], h, ip, cache, li)
                nxt = int(head(fnorm(h[:, -1:]))[0, -1].argmax()); kinds.append("F")
            else:
                nxt = int(lg[0, -1].argmax()); kinds.append("e")
            if nxt == tok.eos_token_id: break
            toks.append(nxt)
        return toks, "".join(kinds)
    return gen

def stage_closed(key, D, policy, param, ntest, maxnew, doms=None):
    m, tok = load_model(key)
    s = torch.load(f"lens_{key}_L{D}.pt")
    A = s["A"].to(dev(m)).to(next(m.parameters()).dtype)
    b = s["b"].to(dev(m)).to(next(m.parameters()).dtype)
    gen = _mk_generator(m, tok, D, A, b)
    for dom in (doms or DOMAINS):
        prompts = json.load(open(DOMAINS[dom]))
        files = sorted(glob.glob(f"st_{key}_{dom}/q*.npz"))
        ntr = max(1, int(0.8 * len(files)))
        outp = f"cl_{key}_{dom}_L{D}_{policy}{param}.json"
        out = json.load(open(outp)) if os.path.exists(outp) else {}
        for qi in range(ntr, min(ntr + ntest, len(prompts))):
            if str(qi) in out: continue
            enc = tok.apply_chat_template([{"role": "user", "content": prompts[qi]}],
                add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev(m))
            toks, kinds = gen(enc["input_ids"], maxnew, policy, param)
            out[str(qi)] = {"text": tok.decode(toks, skip_special_tokens=True), "kinds": kinds}
            json.dump(out, open(outp, "w"))
            if out_of_time():
                print(f"{dom} q{qi} saved; resume", flush=True); return
        ex = np.mean([v["kinds"].count("e")/len(v["kinds"]) for v in out.values()])
        print(f"{dom} {policy}{param}: {len(out)} answers, exit={100*ex:.1f}%", flush=True)
    print("closed complete")

# ---------------------------------------------------------------- scoring
def stage_score(key):
    import re
    m, tok = load_model(key)
    NL = m.config.num_hidden_layers; H = m.config.hidden_size
    V = m.get_output_embeddings().weight.shape[0]
    read_eq = readout_layer_equiv(m.config, V)
    ans = json.load(open("arith_answers.json"))
    rows = []
    for f in sorted(glob.glob(f"cl_{key}_*.json")):
        base = os.path.basename(f)[:-5]
        parts = base.split("_"); dom = parts[2]
        Dp = int(parts[3][1:]); pol = parts[4]
        prompts = json.load(open(DOMAINS[dom])); data = json.load(open(f))
        nll = ntok = 0; surv = []; exits = []; correct = tot = 0
        for qi_s, v in data.items():
            txt = v["text"]; kinds = v["kinds"]
            exits.append(kinds.count("e")/max(len(kinds),1))
            enc = tok.apply_chat_template([{"role":"user","content":prompts[int(qi_s)]}],
                add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev(m))
            plen = enc["input_ids"].shape[1]
            tt = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev(m))
            if tt.shape[1] < 2: continue
            ids = torch.cat([enc["input_ids"], tt], 1)
            with torch.no_grad(): lg = m(ids).logits[0].float()
            lp = torch.log_softmax(lg[plen-1:-1], -1); tgt = ids[0, plen:]
            nl = (-lp[torch.arange(len(tgt)), tgt]).cpu().numpy()
            nll += nl.sum(); ntok += len(nl)
            w = np.convolve(nl, np.ones(8)/8, mode="valid")
            bad = np.where(w > 4.0)[0]
            surv.append(int(bad[0]+8) if len(bad) else len(nl))
            if dom == "arith":
                nums = re.findall(r"-?\d[\d,]*", txt.replace(",", ""))
                tot += 1
                if nums and any(int(x) == ans[int(qi_s)] for x in nums[-3:] if x.lstrip("-").isdigit()):
                    correct += 1
        ef = float(np.mean(exits))
        cost = ef*(Dp + read_eq) + (1-ef)*(NL + read_eq)
        row = dict(domain=dom, depth=Dp, policy=pol, ppl=float(np.exp(nll/max(ntok,1))),
                   exit=ef, cost=cost, speedup=(NL+read_eq)/cost,
                   survival=float(np.median(surv)), n=len(surv))
        if dom == "arith" and tot: row["answer_acc"] = correct/tot
        rows.append(row)
        extra = f" acc={row['answer_acc']:.2f}" if "answer_acc" in row else ""
        print(f"{dom:>11} L{Dp} {pol:>8}: ppl={row['ppl']:7.2f} exit={100*ef:5.1f}% "
              f"speedup={row['speedup']:.2f}x surv={row['survival']:.0f}{extra}", flush=True)
    json.dump(rows, open(f"scores_{key}.json", "w"), indent=1)


def stage_preflight(key):
    """Cheap correctness gate for a new architecture: resync-1 must reproduce
    plain greedy generation exactly. Run before recording."""
    m, tok = load_model(key)
    NL = m.config.num_hidden_layers; H = m.config.hidden_size
    D = max(2, NL // 2)
    A = torch.eye(H, device=dev(m), dtype=next(m.parameters()).dtype)
    b = torch.zeros(H, device=dev(m), dtype=next(m.parameters()).dtype)
    gen = _mk_generator(m, tok, D, A, b)
    p = "Explain why the sky is blue."
    enc = tok.apply_chat_template([{"role": "user", "content": p}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev(m))
    toks, kinds = gen(enc["input_ids"], 24, "resync", "1")
    mine = tok.decode(toks, skip_special_tokens=True)
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=24, do_sample=False, repetition_penalty=1.0,
                       pad_token_id=tok.eos_token_id)
    ref = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    same = mine.strip() == ref.strip()
    print(f"PREFLIGHT {key}: layers={NL} hidden={H} exit_depth={D}")
    print(f"  resync-1 == greedy : {'PASS' if same else 'FAIL'}")
    if not same:
        print(f"  ref : {ref[:90]!r}")
        print(f"  mine: {mine[:90]!r}")
        sys.exit(1)
    read_eq = readout_layer_equiv(m.config, m.get_output_embeddings().weight.shape[0])
    print(f"  readout cost = {read_eq:.2f} layer-equivalents")

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "record": stage_record(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif st == "ref": stage_ref(sys.argv[2])
    elif st == "train": stage_train(sys.argv[2], int(sys.argv[3]))
    elif st == "sweep": stage_sweep(sys.argv[2], int(sys.argv[3]))
    elif st == "closed": stage_closed(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5],
                                      int(sys.argv[6]), int(sys.argv[7]),
                                      sys.argv[8].split(",") if len(sys.argv) > 8 else None)
    elif st == "score": stage_score(sys.argv[2])
    elif st == "preflight": stage_preflight(sys.argv[2])
