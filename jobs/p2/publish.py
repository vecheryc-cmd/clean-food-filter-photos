# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1", "pillow"]
# ///
"""Dec 29 (Worker P2): copy checked photos from p2/<file>.tar into final2/<3 digits>/<code>.webp of the PRIVATE dataset (served by
/api/photo/<code>.2.webp, list "v2"; rules in docs/photos/dec29_log.md of the app repo). A code already in final2/ is left alone (Worker P1 may have found a
better picture). --list JSON {"files": ["out_pack_00", ...], "skip": [codes], "only": [codes]}; the codes written go to p2/published_<tag>.txt."""
import argparse, io, os, tarfile, requests
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--tag", required=True); P.add_argument("--force", action="store_true"); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args(); api = HfApi(token=os.environ["HF_TOKEN"]); J = requests.get(A.list, timeout=60).json(); skip = set(J.get("skip", [])); only = set(J.get("only", [])); ops = []; n = bad = 0; done = []; seen = set(); old = 0; there = {x for x in api.list_repo_files(A.repo, repo_type="dataset") if x.startswith("final2/")}
def flush(force=False):
    global ops
    import time
    if ops and (force or len(ops) >= 2500):
        for k in range(45):
            try: api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"p2 checked photos ({n})"); break
            except Exception as e:
                print("commit not taken", repr(e)[:120], flush=True)
                if k == 44: raise
                time.sleep(90)
        ops = []; print("committed", n, flush=True)
for f in J["files"]:
    T = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"]))
    for m in T.getnames():
        c = m[:-5]
        if c in skip or c in seen or (only and c not in only): continue
        if f"final2/{c[:3]}/{c}.webp" in there and not A.force: old += 1; continue
        d = T.extractfile(m).read()
        try: assert Image.open(io.BytesIO(d)).size == (800, 800) and d[:4] == b"RIFF"
        except Exception: bad += 1; print("bad", f, c, flush=True); continue
        ops.append(CommitOperationAdd(f"final2/{c[:3]}/{c}.webp", d)); n += 1; done.append(c); seen.add(c); flush()
ops.append(CommitOperationAdd(f"p2/published_{A.tag}.txt", "\n".join(done).encode())); flush(True); have = {x for x in api.list_repo_files(A.repo, repo_type="dataset") if x.startswith("final2/")}
print("PUBLISHED", n, "bad", bad, "left alone", old, "not in final2", sum(f"final2/{c[:3]}/{c}.webp" not in have for c in done), flush=True)
