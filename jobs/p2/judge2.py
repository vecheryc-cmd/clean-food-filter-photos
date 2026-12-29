"""Dec 29 (Worker P2), second version of the photo check: six short questions per photo to Qwen3-VL-30B-A3B (Apache-2.0); the
answer kept is how sure the model is (0 to 1), so photos can be ranked and the doubtful ones looked at by eye. The first version
(one JSON checklist, judge.py) called almost everything fine. Reads tars of 800 px photos, writes p2/<out>_<file>_<part>.jsonl."""
import argparse, io, json, math, os, random, tarfile, time, urllib.request, concurrent.futures as cf
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--files", required=True); P.add_argument("--out", default="j2"); P.add_argument("--model", default="Qwen/Qwen3-VL-30B-A3B-Instruct-FP8")
P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--part", type=int, default=1600); P.add_argument("--minutes", type=float, default=50); P.add_argument("--limit", type=int, default=0); P.add_argument("--px", type=int, default=608); A = P.parse_args()
T0 = time.time(); api = HfApi(token=os.environ["HF_TOKEN"]); INFO = {x[0]: x for x in json.load(urllib.request.urlopen(A.list, timeout=60))}
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained(A.model); llm = LLM(A.model, max_model_len=2048, gpu_memory_utilization=.9, limit_mm_per_prompt={"image": 1, "video": 0}, max_num_seqs=256, enable_prefix_caching=True); print(f"model ready {time.time() - T0:.0f}s", flush=True)
HEAD = "This is a cut-out picture of a grocery product on a plain background, for a shop. Be strict. "
def qs(i):
    nm = f'"{i[3][:80]}"' + (f' by "{i[4][:40]}"' if i[4] else "")
    return {"hand": HEAD + "Is any part of a real hand, finger, thumb or skin visible at the edge of or over the product (not a drawing or photo printed on the pack)? Answer yes or no.",
            "bg": HEAD + "Is a leftover of the old surroundings still visible next to the product: a patch of table, shelf, floor, cloth, shadow, dark fringe, or a second object? Answer yes or no.",
            "cut": HEAD + "Is a part of the pack missing: a top, corner, side or bottom cut off in a straight line, a bite out of the outline, or only the label left of the whole pack? Answer yes or no.",
            "front": HEAD + "Is this the front of the pack, with the brand and the product name in large print (not a back, a side, a barcode or a nutrition panel)? Answer yes or no.",
            "match": HEAD + f"Our record for it is {nm}. Could this pack be that product? Answer yes or no.",
            "score": HEAD + "How good does it look for a shop page, considering sharp print, brightness, clean smooth outline, whole pack, standing straight? 5 = studio photo, 4 = good, 3 = passable, 2 = poor, 1 = awful. Answer with one digit."}
def text(q): return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], tokenize=False, add_generation_prompt=True)
SP = SamplingParams(temperature=0, max_tokens=1, logprobs=12)
def read(o, k):
    p = {}
    for v in o.outputs[0].logprobs[0].values(): t = (v.decoded_token or "").strip().lower(); p[t] = p.get(t, 0) + math.exp(v.logprob)
    if k == "score": s = sum(p.get(str(d), 0) for d in range(1, 6)); return round(sum(d * p.get(str(d), 0) for d in range(1, 6)) / s, 2) if s > .2 else None
    y, n = p.get("yes", 0), p.get("no", 0); return round(y / (y + n), 3) if y + n > .2 else None
def load(b): return Image.open(io.BytesIO(b)).convert("RGB").resize((A.px, A.px), Image.LANCZOS)
for f in A.files.split(","):
    if f"p2/{f}.tar" not in have: print("no file", f, flush=True); continue
    T = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"])); N = T.getnames()[:A.limit or None]
    for j in range(0, len(N), A.part):
        nm = f"p2/{A.out}_{f}_{j // A.part:02d}.jsonl"
        if nm in have: print("skip", nm, flush=True); continue
        if (time.time() - T0) / 60 > A.minutes: print("TIME, stopping before", nm, flush=True); raise SystemExit
        t = time.time(); rows = []
        for a in range(j, min(j + A.part, len(N)), 400):
            n = N[a:min(a + 400, j + A.part)]
            with cf.ThreadPoolExecutor(8) as ex: I = list(ex.map(load, [T.extractfile(x).read() for x in n]))
            R, K = [], []
            for x, im in zip(n, I):
                for k, q in qs(INFO.get(x[:-5], [x[:-5], "", 0, "", ""])).items(): R.append({"prompt": text(q), "multi_modal_data": {"image": im}, "multi_modal_uuids": {"image": x}}); K.append((x[:-5], k))
            d = {}
            for o, (c, k) in zip(llm.generate(R, SP, use_tqdm=False), K): d.setdefault(c, {"c": c})[k] = read(o, k)
            rows += list(d.values())
        api.upload_file(path_or_fileobj="\n".join(json.dumps(r) for r in rows).encode(), path_in_repo=nm, repo_id=A.repo, repo_type="dataset"); print(nm, len(rows), f"{time.time() - t:.0f}s {(time.time() - t) / len(rows):.3f}s each", flush=True)
print("ALL DONE", f"{(time.time() - T0) / 60:.1f} min", flush=True)
