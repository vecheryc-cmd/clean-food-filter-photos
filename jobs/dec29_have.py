# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "huggingface_hub"]
# ///
"""Is there a file in final2/ for every barcode of --list (JSON list)? Prints the missing ones."""
import argparse, requests
from huggingface_hub import HfApi
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); A = P.parse_args()
have = {f for f in HfApi().list_repo_files("DrNimbus/cff-photo-ai", repo_type="dataset")}; L = requests.get(A.list, timeout=60).json()
m = [c for c in L if f"final2/{c[:3]}/{c}.webp" not in have]; print("asked", len(L), "missing in final2", len(m), "of them in final", sum(f"final/{c[:3]}/{c}.webp" in have for c in m)); print(" ".join(m[:6000]))
