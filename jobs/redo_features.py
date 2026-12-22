# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub<1", "numpy", "opencv-python-headless", "pillow"]
# ///
"""Shape numbers for every redo cutout (redo/<tag>_sNNN.zip): A/B agreement, solidity, edge raggedness, touch, brightness.
Used to sort clear passes and clear fails without a reviewer; calibrated on the 601-photo test. Writes redo_sheets/<tag>_features.csv"""
import argparse, csv, io, json, zipfile, numpy as np, cv2
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
P = argparse.ArgumentParser(); P.add_argument("--tag", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
api = HfApi(); fs = sorted(f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith(f"redo/{A.tag}_s") and f.endswith(".zip"))
def load(z, n):
    try: return np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"))
    except KeyError: return None
def feat(im):
    if im is None: return None, ["", "", "", "", "", "", ""]
    m = (im.min(2) < 246).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None, ["", "", "", "", "", "", ""]
    c = max(cs, key=cv2.contourArea); f = np.zeros_like(m); cv2.drawContours(f, [c], -1, 1, -1); h = cv2.convexHull(c)
    ar = cv2.contourArea(c); s = ar / max(1, cv2.contourArea(h)); r = cv2.arcLength(c, True) / max(1, cv2.arcLength(h, True))
    sm = cv2.morphologyEx(cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    rag = float((sm != f).sum()) / max(1, ar); (_, (w, hh), _) = cv2.minAreaRect(c); rect = ar / max(1, w * hh)
    L = im.mean(2)[f > 0]
    d = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False)) if len(c) > 5 else None
    dep = float(d.reshape(-1, 4)[:, 3].max() / 256 / np.sqrt(ar)) if d is not None and len(d) else 0
    return f, [round(s, 3), round(r, 3), round(rag, 4), round(rect, 3), round(dep, 3), round(float(L.mean()), 1), round(float(L.std()), 1)]
rows = [["barcode", "iou"] + [f"{k}_{n}" for k in "ab" for n in ("sol", "per", "rag", "rect", "dent", "lum", "std")] + ["note_a", "note_b", "hand_area"]]
for fn in fs:
    z = zipfile.ZipFile(hf_hub_download(A.repo, fn, repo_type="dataset"))
    for bc, st, js in csv.reader(io.StringIO(z.read("log.csv").decode())):
        if st != "ok": rows.append([bc, "", *[""] * 14, st, st, ""]); continue
        j = json.loads(js); fa, a = feat(load(z, f"a/{bc}.webp")); fb, b = feat(load(z, f"b/{bc}.webp"))
        iou = round(float((fa & fb).sum() / max(1, (fa | fb).sum())), 3) if fa is not None and fb is not None else ""
        rows.append([bc, iou, *a, *b, j["a"], j["b"], j["hand_area"]])
s = io.StringIO(); csv.writer(s).writerows(rows)
api.upload_file(path_or_fileobj=s.getvalue().encode(), path_in_repo=f"redo_sheets/{A.tag}_features.csv", repo_id=A.repo, repo_type="dataset"); print("rows", len(rows) - 1)
