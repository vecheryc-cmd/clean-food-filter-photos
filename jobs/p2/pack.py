# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow", "numpy"]
# ///
"""Dec 29 check of the published photos (Worker P2): pack the photos the app shows (final/ of the private dataset and p/ of
the public photos repo) into p2/pack_NN.tar, most popular first, and print a short-lived download link for each.
Also measures each photo without any model: p2/measure.csv (box fill, border white, corner shade, cut sides)."""
import argparse, csv, io, os, tarfile, time, requests, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from huggingface_hub import HfApi, hf_hub_url
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--size", type=int, default=4800)
P.add_argument("--links", action="store_true"); A = P.parse_args()
api = HfApi(); H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}; L = requests.get(A.list, timeout=60).json()
def link(path):
    r = requests.head(hf_hub_url(A.repo, path, repo_type="dataset"), headers=H, allow_redirects=False, timeout=60); print("LINK", path, r.status_code, r.headers.get("Location"), flush=True)
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
def get(x):
    c, s = x[0], x[1]
    u = f"https://raw.githubusercontent.com/vecheryc-cmd/clean-food-filter-photos/main/p/{c[:3]}/{c}.webp" if s == "clean" else hf_hub_url(A.repo, f"final/{c[:3]}/{c}.webp", repo_type="dataset")
    for i in range(6):
        try:
            r = requests.get(u, headers=H if s == "ai" else {}, timeout=40)
            if r.status_code == 200: return c, r.content
            if r.status_code == 404: return c, None
            time.sleep(20 if r.status_code == 429 else 2)
        except Exception: time.sleep(2)
    return c, None
def measure(d):
    a = np.asarray(Image.open(io.BytesIO(d)).convert("RGB")).astype(int); m = a.min(2) < 245
    ys = np.where(m.sum(1) > 3)[0]; xs = np.where(m.sum(0) > 3)[0]; h, w = m.shape
    if not len(ys) or not len(xs): return [w, h, 0, 0, 0, 0, 1, 255]
    e = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]); c = np.concatenate([a[:25, :25], a[:25, -25:], a[-25:, :25], a[-25:, -25:]]).reshape(-1, 3)
    return [w, h, xs[0], ys[0], xs[-1] + 1, ys[-1] + 1, round(float((e.min(1) > 244).mean()), 3), round(float(c.min(1).mean()), 1)]
for n in range(0, len(L), A.size):
    t = f"p2/pack_{n // A.size:02d}.tar"
    if t in have or A.links: link(t); continue
    t0 = time.time(); rows = []; miss = []
    with tarfile.open("/tmp/x.tar", "w") as T, ThreadPoolExecutor(12) as ex:
        for c, d in ex.map(get, L[n:n + A.size]):
            if d is None: miss.append(c); continue
            i = tarfile.TarInfo(f"{c}.webp"); i.size = len(d); T.addfile(i, io.BytesIO(d))
            try: rows.append([c] + measure(d))
            except Exception as e: rows.append([c, "err", repr(e)[:60]])
    b = io.StringIO(); csv.writer(b).writerows(rows)
    api.upload_file(path_or_fileobj=b.getvalue().encode(), path_in_repo=t[:-4] + ".csv", repo_id=A.repo, repo_type="dataset")
    api.upload_file(path_or_fileobj="/tmp/x.tar", path_in_repo=t, repo_id=A.repo, repo_type="dataset")
    print("packed", t, len(rows), "missing", miss[:20], len(miss), f"{time.time() - t0:.0f}s", flush=True); link(t); link(t[:-4] + ".csv")
print("ALL DONE", flush=True)
