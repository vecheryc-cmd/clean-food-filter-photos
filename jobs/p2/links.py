# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub<1"]
# ///
"""Bundle small result files of p2/ into one tar and print short-lived download links (the dataset stays private)."""
import fnmatch, io, os, sys, tarfile, time, requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
R = "DrNimbus/cff-photo-ai"; api = HfApi(token=os.environ["HF_TOKEN"]); F = [f for f in api.list_repo_files(R, repo_type="dataset") if f.startswith("p2/")]; big = []; T = tarfile.open("/tmp/b.tar", "w"); n = 0
for f in F:
    if not any(fnmatch.fnmatch(f[3:], p) for p in sys.argv[1:]) or f.startswith("p2/bundle"): continue
    if f.endswith((".tar", ".npz")): big.append(f)
    else: T.add(os.path.realpath(hf_hub_download(R, f, repo_type="dataset", token=os.environ["HF_TOKEN"])), f[3:].replace("/", "_")); n += 1
T.close()
if n: b = f"p2/bundle_{int(time.time())}.tar"; api.upload_file(path_or_fileobj=os.path.realpath("/tmp/b.tar"), path_in_repo=b, repo_id=R, repo_type="dataset"); big.append(b)
for f in big: r = requests.head(hf_hub_url(R, f, repo_type="dataset"), headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]}, allow_redirects=False, timeout=60); print("LINK", f, r.headers.get("Location"), flush=True)
print("FILES", n, "BIG", len(big), flush=True)
