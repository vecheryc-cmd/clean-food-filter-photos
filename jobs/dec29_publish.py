# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub", "pillow"]
# ///
"""Copy the Dec 29 pictures that passed the eye check into final2/<3 digits>/<code>.webp of the PRIVATE dataset (served by /api/photo as
<code>.2.webp). --list: raw URL of JSON {"items": [["main_000", "<code>_<upload>_<outline>"], ...]}. Files already there with the same bytes are skipped by the Hub."""
import argparse, collections, io, os, re, zipfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
api = HfApi(); by = collections.OrderedDict(); ops = []; n = 0; bad = []
for z, f in requests.get(A.list, timeout=60).json()["items"]: by.setdefault(z, []).append(f)
def flush(force=False):
    global ops
    if ops and (force or len(ops) >= 500): api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"final2 ({n})"); ops = []
for s, L in by.items():
    z = zipfile.ZipFile(hf_hub_download(A.repo, f"d29/{s}.zip", repo_type="dataset"))
    for f in L:
        c = f.split("_")[0]
        try: d = z.read(f"out/{f}.webp"); assert Image.open(io.BytesIO(d)).size == (800, 800) and re.fullmatch(r"\d{4,14}", c)
        except Exception as e: bad.append(f); print("missing", s, f, repr(e)[:80], flush=True); continue
        ops.append(CommitOperationAdd(f"final2/{c[:3]}/{c}.webp", d)); n += 1; flush()
flush(True); have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("final2/")}
miss = [f for L in by.values() for f in L if f"final2/{f.split('_')[0][:3]}/{f.split('_')[0]}.webp" not in have]
print("PUBLISHED", n, "bad", len(bad), "not in final2", len(miss), miss[:10], "| final2 now", len(have), flush=True)
