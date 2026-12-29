# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub"]
# ///
"""Bundle some of our finished pictures from the PRIVATE dataset for a contact sheet and print a short-lived link. --list: raw URL of
JSON [[barcode, "final2" or "final"], ...]."""
import argparse, io, os, tarfile, requests
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--name", required=True); A = P.parse_args(); R = "DrNimbus/cff-photo-ai"; H = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
def g(x):
    c, d = x
    try: return c, open(hf_hub_download(R, f"{d}/{c[:3]}/{c}.webp", repo_type="dataset"), "rb").read()
    except Exception as e: print("missing", c, d, repr(e)[:60], flush=True); return c, None
b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w"); n = 0
with ThreadPoolExecutor(12) as ex:
    for c, d in ex.map(g, requests.get(A.list, timeout=60).json()):
        if d: i = tarfile.TarInfo(c + ".webp"); i.size = len(d); t.addfile(i, io.BytesIO(d)); n += 1
t.close(); f = f"d29/bundle_{A.name}.tar"; HfApi().upload_file(path_or_fileobj=b.getvalue(), path_in_repo=f, repo_id=R, repo_type="dataset")
print("PICTURES", n); print("LINK", requests.head(hf_hub_url(R, f, repo_type="dataset"), headers=H, allow_redirects=False, timeout=60).headers.get("Location"), flush=True)
