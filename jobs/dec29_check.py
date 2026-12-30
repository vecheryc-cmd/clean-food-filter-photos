# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub"]
# ///
"""Last check of the round: has every barcode of the app's lists its picture in the PRIVATE dataset (v2 -> final2, v3 -> final3, ai -> final)? Then the
pictures of the barcodes in "want" as one tar (for the contact sheets) with one short-lived link. --list: raw URL of {"v2": [], "v3": [], "ai": [], "want": []}"""
import argparse, io, os, tarfile, requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); A = P.parse_args(); R = "DrNimbus/cff-photo-ai"; L = requests.get(A.list, timeout=60).json(); api = HfApi()
have = set(api.list_repo_files(R, repo_type="dataset")); path = lambda k, c: f"{k}/{c[:3]}/{c}.webp"; print("PRIVATE", api.dataset_info(R).private)
for k, d in (("v2", "final2"), ("v3", "final3"), ("ai", "final")):
    m = [c for c in L[k] if path(d, c) not in have]; print("LIST", k, len(L[k]), "missing in", d, len(m), " ".join(m[:900]))
b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w"); v3, v2 = set(L["v3"]), set(L["v2"]); ai = set(L["ai"]); n = 0
for c in dict.fromkeys(L["want"]):
    p = path("final3" if c in v3 else "final2" if c in v2 else "final", c)
    if (c in v2 or c in ai) and p in have: t.add(os.path.realpath(hf_hub_download(R, p, repo_type="dataset")), c + ".webp"); n += 1
t.close(); f = "d29/bundle_sheet.tar"; api.upload_file(path_or_fileobj=b.getvalue(), path_in_repo=f, repo_id=R, repo_type="dataset")
print("BUNDLE", n, "LINK", requests.head(hf_hub_url(R, f, repo_type="dataset"), headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]}, allow_redirects=False, timeout=60).headers.get("Location"), flush=True)
