# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Dec 29 (Worker P2): copy checked photos from p2/<file>.tar into final/<3 digits>/<code>.webp of the PRIVATE dataset (served by
/api/photo). --list JSON {"files": ["out_pack_00", ...], "skip": [codes]}; prints how many are in final/ afterwards."""
import argparse, io, os, tarfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args(); api = HfApi(token=os.environ["HF_TOKEN"]); J = requests.get(A.list, timeout=60).json(); skip = set(J.get("skip", [])); only = set(J.get("only", [])); ops = []; n = bad = 0; done = []
def flush(force=False):
    global ops
    if ops and (force or len(ops) >= 500): api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"p2 checked photos ({n})"); ops = []; print("committed", n, flush=True)
for f in J["files"]:
    T = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"]))
    for m in T.getnames():
        c = m[:-5]
        if c in skip or (only and c not in only): continue
        d = T.extractfile(m).read()
        try: assert Image.open(io.BytesIO(d)).size == (800, 800) and d[:4] == b"RIFF"
        except Exception: bad += 1; print("bad", f, c, flush=True); continue
        ops.append(CommitOperationAdd(f"final/{c[:3]}/{c}.webp", d)); n += 1; done.append(c); flush()
flush(True); have = {x for x in api.list_repo_files(A.repo, repo_type="dataset") if x.startswith("final/")}
print("PUBLISHED", n, "bad", bad, "not in final", sum(f"final/{c[:3]}/{c}.webp" not in have for c in done), flush=True)
