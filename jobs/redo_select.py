# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub<1", "numpy", "pillow", "scikit-learn", "pandas", "requests"]
# ///
"""Sort out clear fails by shape (trained on the 601 judged photos), then build review sheets of the rest from the tiles of the
run's own sheets. redo_select.py --tag pop --verdicts URL --drop 0.45 -> redo_sheets/<tag>_pick/{<tag>_pick_pNNN.jpg, manifest.json, scores.csv}"""
import argparse, collections, io, json, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
from sklearn.ensemble import ExtraTreesClassifier
P = argparse.ArgumentParser(); P.add_argument("--tag", required=True); P.add_argument("--verdicts", required=True); P.add_argument("--drop", type=float, default=0.45)
P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args(); api = HfApi(); DS = dict(repo_id=A.repo, repo_type="dataset")
def load(tag):
    d = pd.read_csv(hf_hub_download(A.repo, f"redo_sheets/{tag}_features.csv", repo_type="dataset"), dtype={"barcode": str})
    for k in "ab":
        n = d[f"note_{k}"].fillna("").astype(str)
        d[f"{k}_touch"] = n.str.extract(r"touch (\d)")[0].astype(float); d[f"{k}_hip"] = n.str.extract(r"hand-in-pack ([\d.]+)")[0].astype(float).fillna(0)
        d[f"{k}_over"] = n.str.contains("OVER").astype(int); d[f"{k}_frame"] = n.str.contains("fills").astype(int)
        d[f"{k}_box"] = n.str.extract(r"box ([\d.]+)")[0].astype(float); d[f"{k}_none"] = d[f"{k}_sol"].isna().astype(int)
    return d
F = lambda d: d.drop(columns=[c for c in ("barcode", "note_a", "note_b", "r1", "r2") if c in d]).apply(pd.to_numeric, errors="coerce").fillna(-1)
tr = load("test600").merge(pd.read_csv(io.StringIO(requests.get(A.verdicts, timeout=60).text), dtype=str), on="barcode")
y = (tr.r1.isin(["A", "B"]) & tr.r2.isin(["A", "B"])).astype(int); X = F(tr)
m = ExtraTreesClassifier(600, min_samples_leaf=3, random_state=0).fit(X, y)
d = load(A.tag); d["score"] = m.predict_proba(F(d.drop(columns=["score"], errors="ignore"))[X.columns])[:, 1]
d["empty"] = (d.a_none == 1) & (d.b_none == 1); live = d[~d["empty"]]; cut = np.quantile(d.score, A.drop); keep = live[live.score > cut].sort_values("score", ascending=False)
print("photos", len(d), "no cutout", int(d["empty"].sum()), "sent to review", len(keep), "cut", round(cut, 3), flush=True)
# where each photo sits in the run's sheets
files = api.list_repo_files(A.repo, repo_type="dataset"); T = 300; where = {}
for f in files:
    if f.startswith(f"redo_sheets/{A.tag}_s") and f.endswith("manifest.json"):
        for s, codes in json.load(open(hf_hub_download(A.repo, f, repo_type="dataset"))).items():
            for i, c in enumerate(codes): where[c] = (f.rsplit("/", 1)[0] + "/" + s, i)
need = collections.defaultdict(list)
for c in keep.barcode: need[where[c][0]].append(c)
tiles = {}
def cutout(kv):
    s, cs = kv; im = Image.open(hf_hub_download(A.repo, s, repo_type="dataset")).convert("RGB")
    for c in cs:
        i = where[c][1]; x = (i % 2) * (3 * T + 40) + 10; yy = (i // 2) * (T + 24) + 6; b = io.BytesIO(); im.crop((x, yy + 14, x + 3 * T + 8, yy + 14 + T)).save(b, "JPEG", quality=92); tiles[c] = b.getvalue()
with ThreadPoolExecutor(8) as ex: list(ex.map(cutout, need.items()))
ops = []; man = {}; L = list(keep.barcode)
for k in range(0, len(L), 12):
    ch = L[k:k + 12]; sh = Image.new("RGB", (2 * (3 * T + 40), 6 * (T + 24) + 8), (190, 190, 190)); dr = ImageDraw.Draw(sh); fn = f"{A.tag}_pick_p{k // 12 + 1:03d}.jpg"; man[fn] = ch
    for i, c in enumerate(ch):
        x = (i % 2) * (3 * T + 40) + 10; yy = (i // 2) * (T + 24) + 6; dr.text((x, yy), f"{i + 1}  {c}   original | A | B", fill=(0, 0, 0)); sh.paste(Image.open(io.BytesIO(tiles[c])), (x, yy + 14))
    b = io.BytesIO(); sh.save(b, "JPEG", quality=88); ops.append(CommitOperationAdd(f"redo_sheets/{A.tag}_pick/{fn}", b.getvalue()))
s = io.StringIO(); d[["barcode", "score", "empty"]].round(4).to_csv(s, index=False)
ops += [CommitOperationAdd(f"redo_sheets/{A.tag}_pick/manifest.json", json.dumps(man).encode()), CommitOperationAdd(f"redo_sheets/{A.tag}_pick/scores.csv", s.getvalue().encode())]
for k in range(0, len(ops), 150): api.create_commit(operations=ops[k:k + 150], commit_message=f"{A.tag} review sheets", **DS)
if A.tag == "test600":
    t = d.merge(tr[["barcode", "r1", "r2"]], on="barcode"); print("(trained on these) passes kept", int((t.score[(t.r1.isin(["A","B"])) & (t.r2.isin(["A","B"]))] > cut).sum()))
print("SHEETS", len(man), flush=True)
