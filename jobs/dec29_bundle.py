# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub"]
# ///
"""Put several finished parts (d29/<part>.zip) of the PRIVATE dataset into one tar and print one short-lived link. --parts left_006,left_007"""
import argparse, io, os, tarfile, requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
P = argparse.ArgumentParser(); P.add_argument("--parts", default=""); P.add_argument("--json", default="")   # --json left_scores,mid_scores: also d29/<name>.json
A = P.parse_args(); R = "DrNimbus/cff-photo-ai"; H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w"); n = []
for p in [x for x in A.parts.split(",") + [j + ".json" for j in A.json.split(",") if j] if x]:
    g = p if p.endswith(".json") else p + ".zip"
    try: f = hf_hub_download(R, f"d29/{g}", repo_type="dataset")
    except Exception as e: print("missing", p, repr(e)[:60]); continue
    t.add(os.path.realpath(f), g); n.append(p)
t.close(); f = f"d29/bundle_parts.tar"; HfApi().upload_file(path_or_fileobj=b.getvalue(), path_in_repo=f, repo_id=R, repo_type="dataset"); print("PARTS", n)
print("LINK", requests.head(hf_hub_url(R, f, repo_type="dataset"), headers=H, allow_redirects=False, timeout=60).headers.get("Location"), flush=True)
