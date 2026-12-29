"""Dec 29 check of the published photos (Worker P2): an open vision model (Qwen3-VL, Apache-2.0) reads every photo the app
shows and says what is wrong with it. Two questions per photo: a JSON checklist, and "in which of these four turns is the
pack upright" (the photo shown at 0/90/180/270 degrees, in an order that differs per barcode). Runs in the vllm image.
Reads p2/pack_NN.tar, writes p2/<out>_NN.jsonl after each part; finished parts are skipped."""
import argparse, hashlib, io, json, os, random, re, tarfile, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import HfApi, hf_hub_download
P = argparse.ArgumentParser(); P.add_argument("--list", required=True); P.add_argument("--packs", default="0"); P.add_argument("--out", default="judge"); P.add_argument("--model", default="Qwen/Qwen3-VL-30B-A3B-Instruct-FP8")
P.add_argument("--test", type=int, default=0); P.add_argument("--plant", type=int, default=0); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--part", type=int, default=1200); P.add_argument("--minutes", type=float, default=55)
P.add_argument("--gpu", type=float, default=0.90); P.add_argument("--len", type=int, default=4096); A = P.parse_args()
T0 = time.time(); api = HfApi(token=os.environ["HF_TOKEN"]); INFO = {x[0]: x for x in json.load(urllib.request.urlopen(A.list, timeout=60))}
ROT = [0, 90, 180, 270]
Q = """This is a shop catalogue picture of ONE grocery product, cut out onto a plain background. Our record says: "{n}"{b}.
Look closely, also at the edges, and answer with JSON only:
{{"top": which way the top of the printed words points: "up", "left", "right" or "down",
"tilt": true if the pack leans by about 5 to 40 degrees,
"hand": true if any finger, hand, nail or skin is visible (not a drawing on the pack),
"background": true if a table, counter, shelf, cloth, wall, floor or another object is still visible around the pack,
"cut": true if a part of the pack is missing (corner, top, side or bottom cut off, a bite out of the edge, only the label left),
"ragged": true if the outline is torn, jagged, or has coloured leftovers,
"blurry": true if the big words are blurry or the picture is very dark,
"front": true if this is the front of the pack, false if it is a back, a side or a nutrition or ingredients panel,
"match": "yes", "no" or "unsure": does the pack show the product and brand of our record,
"score": 1 to 5, how professional it looks in a shop (5 = studio photo, 3 = acceptable, 1 = awful),
"why": the main fault in at most 6 words, or ""}}"""
Q4 = "The same picture of a product is shown four times, turned differently, in the tiles A, B, C and D. In exactly one tile the pack is upright: the printed words read normally from left to right and the letters are not upside down. Which tile? Answer with one letter."
def grid(im, bc):
    o = ROT[:]; random.Random(int(hashlib.md5(bc.encode()).hexdigest()[:8], 16)).shuffle(o); t = im.resize((416, 416), Image.LANCZOS)
    W = Image.new("RGB", (864, 928), (90, 90, 90)); d = ImageDraw.Draw(W)
    try: F = ImageFont.load_default(26)
    except TypeError: F = ImageFont.load_default()
    for i, r in enumerate(o):
        x, y = 8 + (i % 2) * 432, 40 + (i // 2) * 464; W.paste(t.rotate(r), (x, y)); d.text((x + 200, y - 34), "ABCD"[i], fill="white", font=F)
    return W, o                                                                # tile i shows the photo turned counter-clockwise by o[i]
def parse(s):
    m = re.search(r"\{.*\}", s, re.S)
    try: return json.loads(m.group(0))
    except Exception: return {"raw": s[:300]}
have = {f for f in api.list_repo_files(A.repo, repo_type="dataset") if f.startswith("p2/")}
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained(A.model)
llm = LLM(A.model, max_model_len=A.len, gpu_memory_utilization=A.gpu, limit_mm_per_prompt={"image": 1, "video": 0}, max_num_seqs=128, enable_prefix_caching=True, trust_remote_code=False)
print(f"model ready {time.time() - T0:.0f}s", flush=True)
def text(q):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    try: return proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: return proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
S1, S2 = SamplingParams(temperature=0, max_tokens=170), SamplingParams(temperature=0, max_tokens=4, logprobs=5)
def run(items):
    reqs, meta = [], []
    for bc, im in items:
        i = INFO.get(bc, [bc, "", 0, "", ""]); W, o = grid(im, bc)
        reqs += [{"prompt": text(Q.format(n=i[3][:90].replace('"', "'"), b=f' by "{i[4][:50]}"' if i[4] else "")), "multi_modal_data": {"image": im.resize((640, 640), Image.LANCZOS)}}, {"prompt": text(Q4), "multi_modal_data": {"image": W}}]; meta.append((bc, o))
    out = llm.generate(reqs, [S1, S2] * len(items), use_tqdm=False); rows = []
    for k, (bc, o) in enumerate(meta):
        d = parse(out[2 * k].outputs[0].text); g = out[2 * k + 1].outputs[0]; m = re.search(r"[ABCD]", g.text); d["turn"] = o["ABCD".index(m.group(0))] if m else None    # turn it counter-clockwise by this
        lp = {}
        for v in (g.logprobs[0].values() if g.logprobs else []):
            t = (v.decoded_token or "").strip()
            if t in list("ABCD"): lp[o["ABCD".index(t)]] = round(v.logprob, 2)
        d["lp"] = lp; rows.append({"c": bc, **d})
    return rows
def put(rows, name): api.upload_file(path_or_fileobj="\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode(), path_in_repo=f"p2/{name}.jsonl", repo_id=A.repo, repo_type="dataset")
if __name__ == "__main__":
    for pk in A.packs.split(","):
        pk = int(pk); T = tarfile.open(hf_hub_download(A.repo, f"p2/pack_{pk:02d}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"])); names = T.getnames()
        if A.test: names = sorted(random.Random(29).sample(names, A.test + A.plant))
        plant = {}
        if A.plant:
            R = random.Random(5); s = R.sample(names, A.plant); plant = {n: [180, 90, 270][i % 3] for i, n in enumerate(s)}
        step = A.part
        for j in range(0, len(names), step):
            nm = f"{A.out}_{pk:02d}_{j // step:02d}"
            if f"p2/{nm}.jsonl" in have: print("skip", nm, flush=True); continue
            if (time.time() - T0) / 60 > A.minutes: print("TIME, stopping before", nm, flush=True); raise SystemExit
            t = time.time(); items = []
            for n in names[j:j + step]:
                im = Image.open(io.BytesIO(T.extractfile(n).read())).convert("RGB")
                if n in plant: im = im.rotate(plant[n])
                items.append((n[:-5], im))
            rows = []
            for q in range(0, len(items), 300): rows += run(items[q:q + 300])
            for r in rows:
                if r["c"] + ".webp" in plant: r["planted"] = plant[r["c"] + ".webp"]
            put(rows, nm); print(nm, len(rows), f"{time.time() - t:.0f}s {(time.time() - t) / len(rows):.3f}s each; bad json {sum('raw' in r for r in rows)}", flush=True)
            if A.test:
                for r in rows: print("R", json.dumps(r, ensure_ascii=False), flush=True)
    print("ALL DONE", f"{(time.time() - T0) / 60:.1f} min", flush=True)
