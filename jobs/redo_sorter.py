# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub<1", "numpy", "pillow", "scikit-learn", "pandas", "torch==2.6.0", "transformers==4.47.1", "requests"]
# ///
"""Can clear fails / clear passes be sorted without a reviewer? One row per cutout (A and B separately): shape numbers plus
CLIP ViT-B/32 pictures of the original-free cutout. Label = both reviewers passed the photo and picked something. 10-fold check."""
import io, json, zipfile, numpy as np, pandas as pd, requests, torch
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor
R = "DrNimbus/cff-photo-ai"; api = HfApi()
f = pd.read_csv(hf_hub_download(R, "redo_sheets/test600_features.csv", repo_type="dataset"), dtype={"barcode": str})
import sys
v = pd.read_csv(io.StringIO(requests.get(sys.argv[1], timeout=60).text), dtype=str); d = f.merge(v, on="barcode")
d["y"] = d.r1.isin(["A", "B"]) & d.r2.isin(["A", "B"]); d["e"] = d.r1.isin(["A", "B"]) | d.r2.isin(["A", "B"])
for k in "ab":
    n = d[f"note_{k}"].fillna("").astype(str)
    d[f"{k}_touch"] = n.str.extract(r"touch (\d)")[0].astype(float); d[f"{k}_hip"] = n.str.extract(r"hand-in-pack ([\d.]+)")[0].astype(float).fillna(0)
    d[f"{k}_over"] = n.str.contains("OVER").astype(int); d[f"{k}_frame"] = n.str.contains("fills").astype(int); d[f"{k}_box"] = n.str.extract(r"box ([\d.]+)")[0].astype(float); d[f"{k}_none"] = d[f"{k}_sol"].isna().astype(int)
X = d.drop(columns=["barcode", "note_a", "note_b", "r1", "r2", "y", "e"]).astype(float); X = X.fillna(-1).values
M = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval(); PR = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
Z = [zipfile.ZipFile(hf_hub_download(R, f"redo/test600_s00{i}.zip", repo_type="dataset")) for i in (0, 1)]
names = {n: z for z in Z for n in z.namelist()}
def emb(k):
    out = []
    for i in range(0, len(d), 32):
        ims = [Image.open(io.BytesIO(names[f"{k}/{b}.webp"].read(f"{k}/{b}.webp"))).convert("RGB") if f"{k}/{b}.webp" in names else Image.new("RGB", (224, 224), (128, 128, 128)) for b in d.barcode[i:i + 32]]
        with torch.no_grad(): e = M.get_image_features(**PR(images=ims, return_tensors="pt")); out.append((e / e.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out)
EA, EB = emb("a"), emb("b"); y = d.y.values.astype(int); cv = StratifiedKFold(10, shuffle=True, random_state=1)
def cvp(m, X): return cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
p1 = cvp(ExtraTreesClassifier(600, min_samples_leaf=3, random_state=0), X)
p2 = cvp(make_pipeline(StandardScaler(), PCA(60, random_state=0), LogisticRegression(C=0.05, max_iter=2000)), np.hstack([EA, EB]))
p = (p1 + p2) / 2
for n, q in (("shape", p1), ("picture", p2), ("both", p)):
    print(n, "auc", round(roc_auc_score(y, q), 3)); o = np.argsort(q)
    for cut in (0.2, 0.3, 0.4, 0.5, 0.6): i = o[:int(cut * len(q))]; print(f"  drop lowest {cut:.0%}: loses {y[i].sum() / y.sum():.1%} of the passes")
    for cut in (0.05, 0.1, 0.15, 0.2, 0.3): i = o[::-1][:int(cut * len(q))]; print(f"  top {cut:.0%}: both pass {y[i].mean():.1%}, at least one {d.e.values[i].mean():.1%}")
