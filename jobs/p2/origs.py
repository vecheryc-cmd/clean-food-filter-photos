# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Originals of the 'clean' photos, shrunk to 1,600 px -> p2/orig_NN.tar (1,100 each). From Open Food Facts' public bulk bucket on AWS
(made for bulk use: the uploads the front was made from), and from images.openfoodfacts.org, six at a time, where the upload is not known."""
import argparse, io, os, tarfile, time, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
from huggingface_hub import HfApi
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--size", type=int, default=1100); A = P.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"]); L = requests.get(A.list, timeout=60).json(); S = requests.Session(); S.headers["User-Agent"] = "CleanFoodFilter/1.0 (photo check)"
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
def small(b):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB"); im.thumbnail((1600, 1600)); o = io.BytesIO(); im.save(o, "JPEG", quality=92); return o.getvalue()
def get(u):
    for k in range(4):
        try:
            r = S.get(u, timeout=60)
            if r.status_code in (403, 404): return None
            if r.status_code == 200: return small(r.content)
            time.sleep(5)
        except Exception: time.sleep(3)
    return None
def s3(x):
    fo = x[1].rsplit("/", 1)[0]; return x, [d for d in (get(f"https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/{fo}/{i}.jpg") for i in x[2]) if d]
def web(x): return x, [d for d in [get("https://images.openfoodfacts.org/images/products/" + x[1])] if d]
def both(L):
    with ThreadPoolExecutor(24) as ex: R = list(ex.map(s3, L))
    with ThreadPoolExecutor(6) as ex: W = list(ex.map(web, [x for x, d in R if not d]))
    print("bucket", sum(bool(d) for _, d in R), "web", sum(bool(d) for _, d in W), flush=True); return [r for r in R if r[1]] + W
for n in range(0, len(L), A.size):
    t = f"p2/orig_{n // A.size:02d}.tar"
    if t in have: print("skip", t); continue
    t0 = time.time(); miss = []
    with tarfile.open("/tmp/o.tar", "w") as T:
        for x, D in both(L[n:n + A.size]):
            if not D: miss.append(x[0])
            for q, d in enumerate(D): i = tarfile.TarInfo(f"{x[0]}.{q}.jpg"); i.size = len(d); T.addfile(i, io.BytesIO(d))
    api.upload_file(path_or_fileobj="/tmp/o.tar", path_in_repo=t, repo_id=A.repo, repo_type="dataset"); print("packed", t, "missing", len(miss), miss[:30], f"{time.time() - t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
