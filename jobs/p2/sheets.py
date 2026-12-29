# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Contact sheets for the eye check: --spec JSON {"name": [["pack_01", "0001...", "label"], ...]} -> p2/sheets/<name>_NN.jpg"""
import argparse, io, os, tarfile, requests, concurrent.futures as cf
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--spec", default=""); P.add_argument("--auto", default=""); P.add_argument("--cols", type=int, default=14); P.add_argument("--rows", type=int, default=9); P.add_argument("--px", type=int, default=138); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"]); S = requests.get(A.spec, timeout=60).json() if A.spec else {}; T = {}; F = ImageFont.load_default(12); ops = []; t = A.px
def tar(f):
    if f not in T: T[f] = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"])); T[f].getmembers()
    return T[f]
def load(b): return Image.open(io.BytesIO(b)).convert("RGB").resize((t, t), Image.LANCZOS)
if A.auto:      # from the repair lists: every photo turned, every lean of 4 degrees or more, and 126 others at random per file
    import csv, random; random.seed(7); S = {"rturn": [], "rlean": [], "rrand": []}
    for f in A.auto.split(","):
        R = [r for r in csv.DictReader(open(hf_hub_download(A.repo, f"p2/out_{f}.csv", repo_type="dataset", token=os.environ["HF_TOKEN"]))) if r["state"] == "fixed"]
        tu = [r for r in R if r["turn"] != "0"]; le = [r for r in R if r["turn"] == "0" and abs(float(r["deg"])) >= 4]; ot = [r for r in R if r not in tu and r not in le]
        for k, L in (("rturn", tu), ("rlean", le), ("rrand", random.sample(ot, min(63, len(ot))))): S[k] += [["out_" + f, r["c"], f"{r['deg']}"] for r in L]
    ops.append(CommitOperationAdd("p2/sheets/auto.json", __import__("json").dumps(S).encode())); print({k: len(v) for k, v in S.items()}, flush=True)
for nm, L in S.items():
    n = A.cols * A.rows
    for k in range(0, len(L), n):
        X = L[k:k + n]; B = []
        for f, c, l in X:
            try: B.append(tar(f).extractfile(c + ".webp").read())
            except KeyError: B.append(None)
        with cf.ThreadPoolExecutor(8) as ex: I = list(ex.map(lambda b: load(b) if b else Image.new("RGB", (t, t), "red"), B))
        W = Image.new("RGB", (A.cols * (t + 6), ((len(X) + A.cols - 1) // A.cols) * (t + 22)), (120, 120, 120)); d = ImageDraw.Draw(W)
        for i, (im, (f, c, l)) in enumerate(zip(I, X)): x, y = i % A.cols * (t + 6) + 3, i // A.cols * (t + 22); W.paste(im, (x, y + 18)); d.text((x, y + 2), f"{k + i} {l}"[:int(t / 6.3)], fill="white", font=F)
        b = io.BytesIO(); W.save(b, "JPEG", quality=85); ops.append(CommitOperationAdd(f"p2/sheets/{nm}_{k // n:02d}.jpg", b.getvalue()))
for i in range(0, len(ops), 60): api.create_commit(A.repo, repo_type="dataset", operations=ops[i:i + 60], commit_message="p2 sheets")
print("SHEETS", len(ops), flush=True)
