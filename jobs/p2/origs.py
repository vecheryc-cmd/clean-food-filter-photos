# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Full-size Open Food Facts fronts of the 'clean' photos, six at a time, shrunk to 1,600 px -> p2/orig_NN.tar (1,100 each)."""
import argparse, io, os, tarfile, time, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
from huggingface_hub import HfApi
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--size", type=int, default=1100); A = P.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"]); L = requests.get(A.list, timeout=60).json(); S = requests.Session(); S.headers["User-Agent"] = "CleanFoodFilter/1.0 (photo check)"
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
def g(x):
    for k in range(4):
        try:
            r = S.get("https://images.openfoodfacts.org/images/products/" + x[1], timeout=60)
            if r.status_code == 404: return x[0], None
            if r.status_code == 200:
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB"); im.thumbnail((1600, 1600)); b = io.BytesIO(); im.save(b, "JPEG", quality=92); return x[0], b.getvalue()
            time.sleep(10)
        except Exception: time.sleep(4)
    return x[0], None
for n in range(0, len(L), A.size):
    t = f"p2/orig_{n // A.size:02d}.tar"
    if t in have: print("skip", t); continue
    t0 = time.time(); miss = []; k = 0
    with tarfile.open("/tmp/o.tar", "w") as T, ThreadPoolExecutor(6) as ex:
        for c, d in ex.map(g, L[n:n + A.size]):
            k += 1
            if k % 200 == 0: print(t, k, f"{time.time() - t0:.0f}s", flush=True)
            if d is None: miss.append(c); continue
            i = tarfile.TarInfo(c + ".jpg"); i.size = len(d); T.addfile(i, io.BytesIO(d))
    api.upload_file(path_or_fileobj="/tmp/o.tar", path_in_repo=t, repo_id=A.repo, repo_type="dataset"); print("packed", t, "missing", len(miss), miss[:30], f"{time.time() - t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
