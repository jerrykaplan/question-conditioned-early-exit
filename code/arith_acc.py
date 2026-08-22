"""Arithmetic accuracy: unmodified model vs confidence-gated early exit.

Runs 60 FRESH problems (never used for fitting anything) through:
  - the unmodified model                      -> baseline accuracy
  - the gated system at thresholds 0.7, 0.85  -> accuracy under early exit
Scores by whether the correct integer appears among the last three numbers
in the response. Checkpoints per prompt; rerun to resume.

Usage: python3 arith_acc.py MODEL_KEY DEPTH [MAXNEW] [CONDITIONS]
  e.g. python3 arith_acc.py q7 14                  (all conditions, 400 tokens)
       python3 arith_acc.py q7 14 400 full         (full model only)
       python3 arith_acc.py l8 16 400 0.7,0.85     (gated conditions only)
Reports how many responses hit the length limit, so a truncated response is
never silently scored as wrong.
"""
import json, os, re, sys, time, torch, numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("pl", "pipeline.py")
pl = importlib.util.module_from_spec(spec)
_argv = sys.argv; sys.argv = ["pipeline.py"]
spec.loader.exec_module(pl)
sys.argv = _argv

KEY, D = sys.argv[1], int(sys.argv[2])
MAXNEW = int(sys.argv[3]) if len(sys.argv) > 3 else 400
CONDS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["full", "0.7", "0.85"]
prompts = json.load(open("prompts_arith_test.json"))
answers = json.load(open("arith_test_answers.json"))
m, tok = pl.load_model(KEY)
dev = pl.dev(m)

def gen_full(pid, maxnew=MAXNEW):
    enc = tok.apply_chat_template([{"role": "user", "content": prompts[pid]}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=maxnew, do_sample=False,
                       repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True), ""

sd = torch.load(f"lens_{KEY}_L{D}.pt")
A = sd["A"].to(dev).to(next(m.parameters()).dtype)
b = sd["b"].to(dev).to(next(m.parameters()).dtype)
gate = pl._mk_generator(m, tok, D, A, b)

def gen_gate(pid, tau, maxnew=MAXNEW):
    enc = tok.apply_chat_template([{"role": "user", "content": prompts[pid]}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    toks, kinds = gate(enc["input_ids"], maxnew, "gate", tau)
    return tok.decode(toks, skip_special_tokens=True), kinds

def correct(txt, target):
    nums = [int(x) for x in re.findall(r"-?\d[\d,]*", txt.replace(",", ""))
            if x.lstrip("-").isdigit()]
    return int(any(n == target for n in nums[-3:]))

for cond in CONDS:
    outp = f"arithacc_{KEY}_{cond}.json"
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    t0 = time.time()
    for pid in range(60):
        if str(pid) in out: continue
        txt, kinds = gen_full(pid) if cond == "full" else gen_gate(pid, cond)
        ntok = len(tok(txt, add_special_tokens=False).input_ids)
        out[str(pid)] = {"text": txt, "kinds": kinds,
                         "ok": correct(txt, answers[pid]),
                         "truncated": int(ntok >= MAXNEW - 2)}
        json.dump(out, open(outp, "w"))
    acc = np.mean([v["ok"] for v in out.values()])
    ex = np.mean([v["kinds"].count("e")/max(len(v["kinds"]),1)
                  for v in out.values() if v["kinds"]]) if cond != "full" else 0.0
    ntr = sum(v.get("truncated", 0) for v in out.values())
    print(f"{KEY} {cond:>5}: accuracy={acc:.3f} ({sum(v['ok'] for v in out.values())}/60)"
          + (f"  exit={100*ex:.1f}%" if cond != "full" else "")
          + (f"  [{ntr} hit the length limit]" if ntr else "  [no truncation]"), flush=True)
print(f"--- {KEY} complete ---")
