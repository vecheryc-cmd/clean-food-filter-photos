"""The gray 'clean' photos made white, upright, straight and closer on this machine, without a GPU and without the full-size
original (hires.fallback: the old gray plate and its drawn shadow are taken away, the outline stays). About 1 s a photo and core.
    python3 jobs/p2/local_clean.py <out dir> <codes.json>      (run from the repo root; finished files are skipped)"""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hires
T = json.load(open("jobs/p2/turns.json"))
def one(a):
    c, out = a; f = f"{out}/{c}.webp"
    if os.path.exists(f): return c, "have", {}
    s = hires.stage1((c, open(f"p/{c[:3]}/{c}.webp", "rb").read(), []))
    if s[1] is None: return c, "fail", {"why": s[2]}
    r = hires.stage3((c, s[1][0], s[1][1], None, dict(s[2], turn=T.get(c, 0))))
    if r[1] is None: return c, "fail", r[2]
    open(f, "wb").write(r[1]); return c, "ok", {"lean": r[2]["lean"]}
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); L = json.load(open(sys.argv[2])); n = 0
    with cf.ProcessPoolExecutor(2) as ex, open(out + ".log", "a") as g:
        for c, st, i in ex.map(one, [(c, out) for c in L], chunksize=8):
            n += 1; g.write(json.dumps([c, st, i]) + "\n")
            if n % 200 == 0: g.flush(); print(n, flush=True)
    print("DONE", n, flush=True)
