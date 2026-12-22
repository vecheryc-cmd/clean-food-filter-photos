# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub<1", "pillow", "requests"]
# ///
"""Second look: sheets with original | the chosen cutout only, 18 per sheet, from the first review's own tiles.
redo_second.py --tag pop --list URL ({"items": [[sheet, pos, "A"|"B"], ...]}) -> redo_sheets/<tag>_second/. Also writes final list codes.json"""
import argparse, collections, io, json, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser(); P.add_argument("--tag", required=True); P.add_argument("--list", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); A = P.parse_args()
api = HfApi(); T = 300; base = f"redo_sheets/{A.tag}_pick"; man = json.load(open(hf_hub_download(A.repo, f"{base}/manifest.json", repo_type="dataset")))
items = requests.get(A.list, timeout=60).json()["items"]; by = collections.defaultdict(list)
for k, (s, p, w) in enumerate(items): by[int(s)].append((k, int(p), w))
tiles = {}; codes = {}
def go(kv):
    s, L = kv; fn = f"{A.tag}_pick_p{s:03d}.jpg"; im = Image.open(hf_hub_download(A.repo, f"{base}/{fn}", repo_type="dataset")).convert("RGB")
    for k, p, w in L:
        i = p - 1; codes[k] = man[fn][i]; x = (i % 2) * (3 * T + 40) + 10; y = (i // 2) * (T + 24) + 20; j = 1 if w == "A" else 2
        t = Image.new("RGB", (2 * T + 4, T), (190, 190, 190)); t.paste(im.crop((x, y, x + T, y + T)), (0, 0)); t.paste(im.crop((x + j * (T + 4), y, x + j * (T + 4) + T, y + T)), (T + 4, 0)); tiles[k] = t
with ThreadPoolExecutor(8) as ex: list(ex.map(go, by.items()))
ops = []; order = sorted(tiles)
for n in range(0, len(order), 18):
    ch = order[n:n + 18]; sh = Image.new("RGB", (3 * (2 * T + 24) + 8, 6 * (T + 24) + 8), (190, 190, 190)); d = ImageDraw.Draw(sh)
    for i, k in enumerate(ch):
        x = (i % 3) * (2 * T + 24) + 8; y = (i // 3) * (T + 24) + 6; d.text((x, y), f"{i + 1}   original | new", fill=(0, 0, 0)); sh.paste(tiles[k], (x, y + 14))
    b = io.BytesIO(); sh.save(b, "JPEG", quality=88); ops.append(CommitOperationAdd(f"redo_sheets/{A.tag}_second/{A.tag}_second_p{n // 18 + 1:03d}.jpg", b.getvalue()))
print("SHEETS", len(ops), "items", len(order), flush=True)
for n in range(0, len(ops), 150): api.create_commit(A.repo, repo_type="dataset", operations=ops[n:n + 150], commit_message=f"{A.tag} second look")
# codes in list order, for the publish list (printed in lines so the log can carry them)
api.upload_file(path_or_fileobj=json.dumps([codes[k] for k in order]).encode(), path_in_repo=f"redo_sheets/{A.tag}_second/codes.json", repo_id=A.repo, repo_type="dataset")
