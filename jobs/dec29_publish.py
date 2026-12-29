# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub", "pillow"]
# ///
"""Copy the Dec 29 pictures that passed the eye check into final2/<3 digits>/<code>.webp of the PRIVATE dataset (served by /api/photo as
<code>.2.webp). --list: raw URL of JSON {"items": [["main_000", "<code>_<upload>_<outline>", {"erase": [[x0, y0, x1, y1], ...]}?], ...]}
("erase": a bit of background left beside the product is made white, then the product is centred again; coordinates in the 800 x 800 picture). Files already there with the same bytes are skipped by the Hub."""
import argparse, collections, io, os, re, zipfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
api = HfApi(); by = collections.OrderedDict(); ops = []; n = 0; bad = []
ER = {}
for z, f, *e in requests.get(A.list, timeout=60).json()["items"]:
    by.setdefault(z, []).append(f)
    if e: ER[f] = e[0]["erase"]
def erase(d, boxes):
    from PIL import ImageChops
    im = Image.open(io.BytesIO(d)).convert("RGB")
    for b in boxes: im.paste((255, 255, 255), tuple(b))
    bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).convert("L").point(lambda v: 255 if v > 10 else 0).getbbox(); o = im.crop(bb); k = 768 / max(o.size); o = o.resize((max(1, round(o.width * k)), max(1, round(o.height * k))), Image.LANCZOS)
    W = Image.new("RGB", (800, 800), "white"); W.paste(o, ((800 - o.width) // 2, (800 - o.height) // 2)); f = io.BytesIO(); W.save(f, "WEBP", quality=92, method=4); return f.getvalue()
def flush(force=False):
    global ops
    if ops and (force or len(ops) >= 500): api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"final2 ({n})"); ops = []
for s, L in by.items():
    z = zipfile.ZipFile(hf_hub_download(A.repo, f"d29/{s}.zip", repo_type="dataset"))
    for f in L:
        c = f.split("_")[0]
        try: d = z.read(f"out/{f}.webp"); assert Image.open(io.BytesIO(d)).size == (800, 800) and re.fullmatch(r"\d{4,14}", c)
        except Exception as e: bad.append(f); print("missing", s, f, repr(e)[:80], flush=True); continue
        if f in ER: d = erase(d, ER[f])
        ops.append(CommitOperationAdd(f"final2/{c[:3]}/{c}.webp", d)); n += 1; flush()
flush(True); have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("final2/")}
miss = [f for L in by.values() for f in L if f"final2/{f.split('_')[0][:3]}/{f.split('_')[0]}.webp" not in have]
print("PUBLISHED", n, "bad", len(bad), "not in final2", len(miss), miss[:10], "| final2 now", len(have), flush=True)
