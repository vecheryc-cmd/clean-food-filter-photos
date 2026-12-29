# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.6.0", "torchvision==0.21.0", "transformers==4.47.1", "timm", "kornia", "einops", "numpy", "opencv-contrib-python-headless<5", "pillow", "huggingface_hub<1", "requests"]
# ///
"""Dec 29 (Worker P2): the 5,766 'clean' photos again at 800 px on white (hires.py). Reads p2/orig_NN.tar and the public photos
repo, writes p2/clean_NN.tar + p2/clean_NN.jsonl. BiRefNet (MIT) only sharpens the edge; nothing is drawn."""
import argparse, io, json, os, sys, tarfile, time, urllib.request, concurrent.futures as cf, multiprocessing as mp
P = argparse.ArgumentParser(); P.add_argument("--base", required=True); P.add_argument("--packs", default="0"); P.add_argument("--limit", type=int, default=0); P.add_argument("--out", default="clean"); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--wait", type=float, default=0); P.add_argument("--only", default=""); P.add_argument("--extra", default="")
A = P.parse_args(); os.makedirs("/tmp/w", exist_ok=True); sys.path.insert(0, "/tmp/w"); os.environ["PYTHONPATH"] = "/tmp/w"
for f in ("fixpic.py", "hires.py", "hub.py"): open("/tmp/w/" + f, "wb").write(urllib.request.urlopen(A.base + "/" + f, timeout=60).read())
import numpy as np, cv2
from huggingface_hub import HfApi, hf_hub_download
import hires, hub
def main():
    T0 = time.time(); api = HfApi(token=os.environ["HF_TOKEN"]); pool = cf.ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")); list(pool.map(abs, range(16)))
    import torch
    from transformers import AutoModelForImageSegmentation
    D = "cuda" if torch.cuda.is_available() else "cpu"; BR = None
    if D == "cuda":
        torch.set_float32_matmul_precision("high"); BR = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(D).eval().half()
    ME = torch.tensor([0.485, 0.456, 0.406], device=D).view(1, 3, 1, 1); SD = torch.tensor([0.229, 0.224, 0.225], device=D).view(1, 3, 1, 1)
    @torch.no_grad()
    def prob(L):
        x = torch.from_numpy(np.stack([cv2.resize(h, (1024, 1024), interpolation=cv2.INTER_AREA)[..., ::-1].copy() for h in L])).to(D).permute(0, 3, 1, 2).float() / 255
        return [(cv2.resize(q, (L[0].shape[1], L[0].shape[0])) * 255).astype(np.uint8) for q in BR(((x - ME) / SD).half())[-1].sigmoid().float()[:, 0].cpu().numpy()]
    Z = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen("https://codeload.github.com/vecheryc-cmd/clean-food-filter-photos/tar.gz/refs/heads/main", timeout=300).read())); G = {}
    for m in Z:
        q = m.name.split("/")
        if len(q) == 4 and q[1] == "p": G[q[3][:-5]] = Z.extractfile(m).read()
    print("ready", len(G), f"{time.time() - T0:.0f}s", flush=True)
    TU = json.load(urllib.request.urlopen(A.base + "/turns.json", timeout=60))   # quarter turns (counter-clockwise), checked by eye
    ONLY = set(json.load(urllib.request.urlopen(A.only, timeout=60))) if A.only else set()
    for pk in A.packs.split(","):
        pk = int(pk); nm = f"p2/{A.out}_{pk:02d}"; src = f"p2/orig_{pk:02d}.tar"
        while True:
            have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
            if src in have or time.time() - T0 > A.wait * 60: break
            time.sleep(30)
        if nm + ".tar" in have or src not in have: print("skip", nm, src in have, flush=True); continue
        t = time.time(); T = tarfile.open(hf_hub_download(A.repo, src, repo_type="dataset", token=os.environ["HF_TOKEN"])); NN = T.getnames(); by = {}; [by.setdefault(n.split(".")[0], []).append(n) for n in NN]; (by.update({c: [] for c in json.load(urllib.request.urlopen(A.extra, timeout=60))}) if A.extra and str(pk) == A.packs.split(",")[-1] else None); names = [c for c in by if not ONLY or c in ONLY][:A.limit or None]; rows = []; out = tarfile.open("/tmp/c.tar", "w"); al = tarfile.open("/tmp/al.tar", "w"); fut = []
        for j in range(0, len(names), 64):
            B = [(n, G[n], [T.extractfile(q).read() for q in by[n]]) for n in names[j:j + 64] if n in G]; S = list(pool.map(hires.stage1, B)); good = [s for s in S if s[1] is not None]; rows += [dict(c=s[0], fail=s[2]) for s in S if s[1] is None]; PR = []
            for k in range(0, len(good), 4): PR += prob([g[1][0] for g in good[k:k + 4]]) if BR is not None else [None] * len(good[k:k + 4])
            fut += [pool.submit(hires.stage3, (g[0], g[1][0], g[1][1], p, dict(g[2], turn=TU.get(g[0], 0)))) for g, p in zip(good, PR)]
            while fut and (len(fut) > 128 or j + 64 >= len(names)):
                c, b, i, b2 = fut.pop(0).result()
                if b is None: rows.append(dict(c=c, fail=i.get("why"))); continue
                ti = tarfile.TarInfo(c + ".webp"); ti.size = len(b); out.addfile(ti, io.BytesIO(b)); rows.append(dict(c=c, **i))
                if b2: ti = tarfile.TarInfo(c + ".webp"); ti.size = len(b2); al.addfile(ti, io.BytesIO(b2))
            if j % 256 == 0: print(nm, j, f"{time.time() - t:.0f}s", flush=True)
        out.close(); al.close(); sent = hub.put({nm + ".jsonl": "\n".join(json.dumps(r) for r in rows).encode(), nm + ".tar": open("/tmp/c.tar", "rb").read(), f"p2/{A.out}alt_{pk:02d}.tar": open("/tmp/al.tar", "rb").read()}, A.repo, f"p2 render {pk}")
        print("wrote", nm, len(rows), "failed", sum("fail" in r for r in rows), "new edge", sum(r.get("edge") == "new" for r in rows), f"{time.time() - t:.0f}s", flush=True)
    print("left to send", len(hub.PEND), hub.put({}, A.repo, "p2 render", wait=25), flush=True)
    print("ALL DONE", f"{(time.time() - T0) / 60:.1f} min", flush=True)
if __name__ == "__main__": main()
