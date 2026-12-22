# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Copy redo cutouts that both reviewers passed into final/<3 digits>/<code>.webp of the PRIVATE dataset (served by
/api/photo). --list: JSON {"items": [["test600_s000", "a", "0810019600302"], ...]}."""
import argparse, collections, io, os, zipfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--codes", default=""); A = P.parse_args()
api = HfApi(); by = collections.OrderedDict(); ops = []; n = miss = 0
J = requests.get(A.list, timeout=60).json()
if A.codes:   # the barcodes the reviewers wrote down must be the ones the sheets were made from
    import json
    real = json.load(open(hf_hub_download(A.repo, A.codes, repo_type="dataset"))); wrong = [(a, b) for a, b in zip(real, J["all"]) if a != b]
    print("barcodes checked", len(real), "wrong", len(wrong), wrong[:5], flush=True); assert len(real) == len(J["all"]) and not wrong
for s, k, c in J["items"]: by.setdefault(s, []).append((k, c))
def flush(force=False):
    global ops
    if ops and (force or len(ops) >= 400): api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"redo photos passed ({n})"); ops = []
for s, L in by.items():
    p = hf_hub_download(A.repo, f"redo/{s}.zip", repo_type="dataset"); z = zipfile.ZipFile(p)
    for k, c in L:
        try: d = z.read(f"{k}/{c}.webp"); assert Image.open(io.BytesIO(d)).size == (800, 800)
        except Exception as e: miss += 1; print("missing", s, k, c, repr(e)[:80], flush=True); continue
        ops.append(CommitOperationAdd(f"final/{c[:3]}/{c}.webp", d)); n += 1; flush()
    z.close(); os.remove(os.path.realpath(p))
flush(True)
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("final/")}
bad = [c for L in by.values() for k, c in L if f"final/{c[:3]}/{c}.webp" not in have]
print("PUBLISHED", n, "missing", miss, "not in final", len(bad), bad[:10], flush=True)
