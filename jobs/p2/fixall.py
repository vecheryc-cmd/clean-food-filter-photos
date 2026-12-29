# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "numpy", "opencv-contrib-python-headless<5"]
# ///
"""Dec 29 (Worker P2): small repairs on finished photos, no new cutout: quarter turns from turns.json ({code: degrees to turn
counter-clockwise}), a small lean straightened, dark photos lifted mildly, 96% of the frame. Photos that need nothing are left
alone. p2/<file>.tar -> p2/out_<file>.tar + p2/out_<file>.csv."""
import argparse, concurrent.futures as cf, csv, io, json, os, sys, tarfile, time, urllib.request
P = argparse.ArgumentParser(); P.add_argument("--base", required=True); P.add_argument("--files", required=True); P.add_argument("--only", default="ai"); P.add_argument("--all", action="store_true"); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
os.makedirs("/tmp/w", exist_ok=True); sys.path.insert(0, "/tmp/w"); open("/tmp/w/fixpic.py", "wb").write(urllib.request.urlopen(A.base + "/fixpic.py", timeout=60).read()) if not os.path.exists("/tmp/w/fixpic.py") else None
import numpy as np, cv2; cv2.setNumThreads(1)
from fixpic import lean, frame, mask, light_k
def one(a):
    c, b, turn, force = a
    try:
        im = cv2.imdecode(np.frombuffer(b, np.uint8), 1); q = np.ascontiguousarray(np.rot90(im, turn // 90)) if turn else im; d, _ = lean(q); d = round(float(d), 1) if abs(d) >= 1 else 0; m = mask(q); k = light_k(q, m); med = float(np.median(q.mean(2)[m > 0])) * k if m.any() else 128
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]; f = max(ys[-1] - ys[0], xs[-1] - xs[0]) / 800 if len(ys) else 0
        if not (turn or d or k > 1.03 or med < 95 or f < .9 or force): return c, None, turn, d, k, f, "same"
        ok, o = cv2.imencode(".webp", frame(q, 0, d), [cv2.IMWRITE_WEBP_QUALITY, 90]); return c, o.tobytes(), turn, d, round(k, 3), round(f, 3), "fixed"
    except Exception as e: return c, None, turn, 0, 0, 0, repr(e)[:60]
if __name__ == "__main__":
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ["HF_TOKEN"]); J = lambda n: json.load(urllib.request.urlopen(A.base + "/" + n, timeout=60)); TU = J("turns.json"); src = {x[0]: x[1] for x in J("list.json")}
    with cf.ProcessPoolExecutor(8) as ex:
        for f in A.files.split(","):
            t = time.time(); T = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"])); N = [n for n in T.getnames() if A.only == "any" or src.get(n[:-5]) == A.only]; rows = []; out = tarfile.open("/tmp/o.tar", "w")
            for r in ex.map(one, ((n[:-5], T.extractfile(n).read(), TU.get(n[:-5], 0), A.all) for n in N), chunksize=16):
                rows.append([r[0]] + list(r[2:]))
                if r[1]: i = tarfile.TarInfo(r[0] + ".webp"); i.size = len(r[1]); out.addfile(i, io.BytesIO(r[1]))
            out.close(); b = io.StringIO(); w = csv.writer(b); w.writerow(["c", "turn", "deg", "light", "fill", "state"]); w.writerows(rows)
            api.upload_file(path_or_fileobj=b.getvalue().encode(), path_in_repo=f"p2/out_{f}.csv", repo_id=A.repo, repo_type="dataset"); api.upload_file(path_or_fileobj="/tmp/o.tar", path_in_repo=f"p2/out_{f}.tar", repo_id=A.repo, repo_type="dataset")
            print(f, len(rows), "fixed", sum(r[-1] == "fixed" for r in rows), "turned", sum(r[1] > 0 for r in rows), "leaning", sum(bool(r[2]) for r in rows), f"{time.time() - t:.0f}s", flush=True)
    print("ALL DONE", flush=True)
