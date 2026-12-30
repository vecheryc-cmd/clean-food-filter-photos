# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub", "pillow", "numpy", "opencv-python-headless"]
# ///
"""Four marked corners of a box front (per cent of the upload; top left, top right, bottom right, bottom left as one reads it) -> level
front, 768 px long side, centred on 800 x 800 white, WebP.  Perspective correction only: every pixel is the shopper's own photo."""
import io, math
import numpy as np, cv2
from PIL import Image, ImageOps
def warp(data, q):
    im = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")); H, W = im.shape[:2]
    p = np.float32([(q[i] * W / 100, q[i + 1] * H / 100) for i in range(0, 8, 2)]); d = lambda a, b: math.hypot(*(p[a] - p[b]))
    w, h = max(d(0, 1), d(3, 2)), max(d(0, 3), d(1, 2)); k = 768 / max(w, h); w, h = max(1, round(w * k)), max(1, round(h * k))
    s = max(1, math.ceil(1 / k)) if k < 1 else 1   # sample finer, then shrink: no jagged letters
    o = cv2.warpPerspective(im, cv2.getPerspectiveTransform(p, np.float32([(0, 0), (w * s, 0), (w * s, h * s), (0, h * s)])), (w * s, h * s), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if s > 1: o = cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA)
    r = Image.new("RGB", (800, 800), "white"); r.paste(Image.fromarray(o), ((800 - w) // 2, (800 - h) // 2)); f = io.BytesIO(); r.save(f, "WEBP", quality=92, method=4); return f.getvalue()

if __name__ == "__main__":   # --list: raw URL of {"items": {"<code>": [upload, url of the full upload, [8 corner numbers]]}} -> final2/<3 digits>/<code>.webp of the PRIVATE dataset
    import argparse, re, requests
    from huggingface_hub import HfApi, CommitOperationAdd
    P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args(); ops = []; bad = []
    for c, (n, u, q) in requests.get(A.list, timeout=60).json()["items"].items():
        assert re.fullmatch(r"\d{4,14}", c) and u.startswith("https://images.openfoodfacts.org/images/products/")
        try: r = requests.get(u, timeout=60, headers={"User-Agent": "CleanFoodFilter/1.0"}); r.raise_for_status(); ops.append(CommitOperationAdd(f"final2/{c[:3]}/{c}.webp", warp(r.content, q)))
        except Exception as e: bad.append(c); print("failed", c, repr(e)[:100], flush=True)
    api = HfApi(); api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"final2: {len(ops)} box fronts, corners marked by eye")
    have = set(api.list_repo_files(A.repo, repo_type="dataset")); print("QUADS", len(ops), "bad", bad, "not in final2", [o.path_in_repo for o in ops if o.path_in_repo not in have], flush=True)
