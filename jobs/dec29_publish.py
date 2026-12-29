# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub", "pillow", "numpy", "opencv-python-headless"]
# ///
"""Copy the Dec 29 pictures that passed the eye check into final2/<3 digits>/<code>.webp of the PRIVATE dataset (served by /api/photo as
<code>.2.webp). --list: raw URL of JSON {"items": [["main_000", "<code>_<upload>_<outline>", {"turn": degrees, "erase": [[x0, y0, x1, y1], ...]}?], ...]}
("turn": a leaning pack is put level; "erase": a bit of background left beside the product is made white, then the product is centred again; coordinates in the 800 x 800 picture). Files already there with the same bytes are skipped by the Hub."""
import argparse, collections, io, os, re, zipfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--folder", default="final2", choices=["final2", "final3"])   # final3 = a better picture for a product whose final2 picture is already served
A = P.parse_args()
api = HfApi(); by = collections.OrderedDict(); ops = []; n = 0; bad = []
ER = {}
for z, f, *e in requests.get(A.list, timeout=60).json()["items"]:
    by.setdefault(z, []).append(f)
    if e: ER[f] = e[0]
def erase(d, boxes):
    from PIL import ImageChops
    im = Image.open(io.BytesIO(d)).convert("RGB")
    for b in boxes: im.paste((255, 255, 255), tuple(b))
    bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).convert("L").point(lambda v: 255 if v > 10 else 0).getbbox(); o = im.crop(bb); k = 768 / max(o.size); o = o.resize((max(1, round(o.width * k)), max(1, round(o.height * k))), Image.LANCZOS)
    W = Image.new("RGB", (800, 800), "white"); W.paste(o, ((800 - o.width) // 2, (800 - o.height) // 2)); f = io.BytesIO(); W.save(f, "WEBP", quality=92, method=4); return f.getvalue()
import numpy as np, cv2
def turn(rgb,deg):
    a=(255-rgb.min(2)>6).astype(np.float32); m=(a > .5).astype(np.uint8)
    h,w=rgb.shape[:2]; M=cv2.getRotationMatrix2D((w/2,h/2),deg,1); c,s=abs(M[0,0]),abs(M[0,1]); W,H=int(h*s+w*c)+2,int(h*c+w*s)+2; M[0,2]+=W/2-w/2; M[1,2]+=H/2-h/2
    o=cv2.warpAffine(rgb,M,(W,H),flags=cv2.INTER_CUBIC,borderValue=(255,255,255)); mm=cv2.warpAffine(m,M,(W,H),flags=cv2.INTER_NEAREST); ys,xs=np.where(mm>0); o=o[ys.min():ys.max()+1,xs.min():xs.max()+1]
    k=768/max(o.shape[:2]); o=cv2.resize(o,(max(1,round(o.shape[1]*k)),max(1,round(o.shape[0]*k))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC); r=np.full((800,800,3),255,np.uint8); y,x=(800-o.shape[0])//2,(800-o.shape[1])//2; r[y:y+o.shape[0],x:x+o.shape[1]]=o; return r
def fix(d, e):
    if e.get('turn'): f = io.BytesIO(); Image.fromarray(turn(np.asarray(Image.open(io.BytesIO(d)).convert('RGB')), e['turn'])).save(f, 'WEBP', quality=92, method=4); d = f.getvalue()
    return erase(d, e['erase']) if e.get('erase') else d
def flush(force=False):
    global ops
    if ops and (force or len(ops) >= 500): api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"{A.folder} ({n})"); ops = []
for s, L in by.items():
    z = zipfile.ZipFile(hf_hub_download(A.repo, f"d29/{s}.zip", repo_type="dataset"))
    for f in L:
        c = f.split("_")[0]
        try: d = z.read(f"out/{f}.webp"); assert Image.open(io.BytesIO(d)).size == (800, 800) and re.fullmatch(r"\d{4,14}", c)
        except Exception as e: bad.append(f); print("missing", s, f, repr(e)[:80], flush=True); continue
        if f in ER: d = fix(d, ER[f])
        ops.append(CommitOperationAdd(f"{A.folder}/{c[:3]}/{c}.webp", d)); n += 1; flush()
flush(True); have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith(A.folder + "/")}
miss = [f for L in by.values() for f in L if f"{A.folder}/{f.split('_')[0][:3]}/{f.split('_')[0]}.webp" not in have]
print("PUBLISHED", n, "bad", len(bad), "not in", A.folder, len(miss), miss[:10], "| now", len(have), flush=True)
