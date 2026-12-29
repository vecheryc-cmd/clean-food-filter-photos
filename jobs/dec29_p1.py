# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["vllm==0.36.0", "timm", "kornia", "einops", "opencv-contrib-python-headless", "numpy", "pillow", "requests", "huggingface_hub"]
# ///
"""Clean Food Filter, Dec 29 photo pass (P1): for each product look at EVERY upload on Open Food Facts, pick the best fronts, cut them out
on white and judge the results. Qwen3.6-35B-A3B (Apache-2.0) looks and judges, BiRefNet (MIT) and SAM 2.1 (Apache-2.0) cut. Nothing is
drawn. Output to the PRIVATE dataset: d29/<tag>_scores.json, d29/<tag>_<nnn>.zip (out/<code>_<n>.webp + log.json). Re-runs resume.
--mode thumbs (cheap CPU machine) only downloads the small pictures into d29/thumbs_<tag>_<k>.zip."""
import argparse, concurrent.futures as cf, io, json, os, re, sys, time, zipfile, threading
os.environ.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_LOGGING_LEVEL="WARNING", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1", HF_XET_HIGH_PERFORMANCE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
P = argparse.ArgumentParser()
P.add_argument("--list", required=True); P.add_argument("--tag", required=True); P.add_argument("--base", required=True)   # raw URL of the jobs folder
P.add_argument("--mode", default="full"); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--chunk", type=int, default=400)
P.add_argument("--top", type=int, default=3); P.add_argument("--maxup", type=int, default=40); P.add_argument("--start", type=int, default=0); P.add_argument("--n", type=int, default=0)
P.add_argument("--masks", action="store_true"); P.add_argument("--minutes", type=float, default=55); P.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8"); P.add_argument("--workers", type=int, default=16)
P.add_argument("--util", type=float, default=0.62); P.add_argument("--thumbs", default=""); P.add_argument("--scores", default=""); P.add_argument("--next", default=""); P.add_argument("--fake", action="store_true"); P.add_argument("--eager", action="store_true"); P.add_argument("--only", default=""); P.add_argument("--eye", default=""); P.add_argument("--keep", type=int, default=2)
P.add_argument("--queue", default=""); P.add_argument("--wait", type=float, default=90)   # --queue: address of more lists, <queue>01.json, 02 ...: taken one after the other while the models stay loaded   # --eye: uploads a person chose or refused
EYE = {"pref": {}, "bad": {}}   # --only: file with barcodes
A = P.parse_args() if __name__ == "__main__" or "--list" in sys.argv else P.parse_args(["--list", "", "--tag", "", "--base", ""])
OFF = "https://images.openfoodfacts.org/images/products/"
S3 = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/"   # Open Food Facts' own copy for bulk use (AWS open data)
OFFSEM = threading.Semaphore(4)

def folder(c):
    if len(c) <= 8: return c
    c = c.zfill(13); return f"{c[:3]}/{c[3:6]}/{c[6:9]}/{c[9:]}"
loc = threading.local()
def get(u, tries=4):
    if u.startswith(OFF):
        d = get(S3 + u[len(OFF):], 3)
        if d: return d
        with OFFSEM: return get0(u, tries)
    return get0(u, tries)
def get0(u, tries):
    import requests
    if not hasattr(loc, "s"): loc.s = requests.Session(); loc.s.headers["User-Agent"] = "CleanFoodFilter/1.0 (photo clean-up)"
    for k in range(tries):
        try:
            r = loc.s.get(u, timeout=40)
            if r.status_code == 200 and len(r.content) > 400: return r.content
            if r.status_code in (403, 404, 410): return None
        except Exception: pass
        time.sleep(0.7 * 2 ** k)
    return None
def urls(code, p, id_):
    """id 'cur' = the picture the app shows now; a number = an upload"""
    if id_ == "cur": return p["img"], re.sub(r"\.\d+\.jpg$", ".full.jpg", p["img"])
    b = f"{OFF}{p.get('dir') or folder(code)}/{id_}"; return b + ".400.jpg", b + ".jpg"
def ids(p):
    """uploads worth a look, newest first; the ones used as ingredients / nutrition / packaging pictures are left out"""
    u = [x for x in p["u"] if x[0] not in p["o"] or x[0] in p["f"]]; u.sort(key=lambda x: (x[0] in p["f"], x[3], int(x[0])), reverse=True)
    return [x[0] for x in u[:A.maxup]]
def bulk(u): return get0(S3 + u[len(OFF):], 3)
def probe(code, p, g):
    """products the export has no list for: uploads are numbered from 1"""
    out = {}; miss = 0
    for k in range(1, 81):
        d = g(urls(code, p, str(k))[0])
        if d: out[str(k)] = d; miss = 0
        else: miss += 1
        if miss >= 5: break
    return out
TP = cf.ThreadPoolExecutor(24)
def thumbs(code, p):
    """the small pictures of a product: the bulk copy first; only what it lacks comes from the site itself"""
    L = ids(p); r = {}
    if L:
        for i, d in zip(L, TP.map(lambda i: bulk(urls(code, p, i)[0]), L)):
            if d is None and (not r or i in p["f"]): d = get(urls(code, p, i)[0], 2)
            if d: r[i] = d
    else: r = probe(code, p, bulk)
    if not r:
        d = get(p["img"], 3)
        if d: r["cur"] = d
    return code, r

if A.mode == "thumbs":
    from huggingface_hub import HfApi
    import requests
    api = HfApi(); have = set(api.list_repo_files(A.repo, repo_type="dataset")); items = list(requests.get(A.list, timeout=90).json().items())
    T0 = time.time()
    for s in range(0, len(items), A.chunk):
        name = f"d29/thumbs_{A.tag}_{s // A.chunk:03d}.zip"
        if name in have or (A.n and not A.start <= s // A.chunk < A.start + A.n): continue
        if time.time() - T0 > A.minutes * 60: print("time up, run again", flush=True); break
        b = io.BytesIO(); n = 0
        with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z, cf.ThreadPoolExecutor(A.workers) as ex:
            for c, r in ex.map(lambda kv: thumbs(*kv), items[s:s + A.chunk]):
                for i, d in r.items(): z.writestr(f"{c}/{i}.jpg", d); n += 1
        api.upload_file(path_or_fileobj=b.getvalue(), path_in_repo=name, repo_id=A.repo, repo_type="dataset", commit_message=name); print(name, n, "pictures", f"{time.time() - T0:.0f}s", flush=True)
    print("ALL DONE", flush=True); sys.exit(0)

SCORE = """You choose photos for a supermarket's online catalogue. The product is: {name}.
Look at this photo of it and answer with JSON only.
view: "front" (the main panel with brand and product name faces the camera), "back", "side", "top" (lid or top seen from above), "label" (close-up of ingredients, nutrition or a barcode), "food" (the food without its package) or "none".
match: "yes" if brand and product (flavour, variety) on the package fit the product above, "no" if it is clearly another product, "unsure" if it cannot be read.
whole: true only if the entire package is inside the picture; false if any part of it runs out of the picture.
hand: "none", "touching" (a hand or finger holds or touches the package at its edge) or "covering" (fingers lie over the front of the package).
up: the direction in which the TOP of the printed brand letters points in this picture: "up" (readable as it is), "down" (upside down), "left", "right".
bg: "white" (studio shot on plain white), "plain" (one calm surface) or "clutter".
others: true if other products or objects touch or cover the package.
lang: main language on the front: "en", "fr", "es", "other".
q: 1 to 10, how good this photo is as the source for a clean catalogue picture (straight-on view, sharp, evenly lit, whole front readable, no glare).
box: [x1, y1, x2, y2] of the whole package, 0 to 1000."""
JUDGE = """Picture 1 is a shopper's photo of a grocery product. Picture 2 is the cut-out made from it for a supermarket's online catalogue, on pure white. The product is: {name}.
Be a strict photo editor and judge picture 2. Answer with JSON only.
hand: true if any part of a hand, finger, thumb, nail or skin can be seen in picture 2.
background: true if any table, counter, shelf, cloth, wall, shadow patch or other object is left around the product in picture 2.
missing: "none" if the whole package is there, "small" if a sliver, corner or edge is missing, "large" if a clear part of the package (top, bottom, lid, cap, side, a bite where fingers were) is missing or cut off.
edge: "clean", "rough" (slightly uneven) or "ragged" (jagged, torn, melted-looking outline).
up: direction in which the TOP of the brand letters points in picture 2: "up", "down", "left" or "right".
tilt: true if the package leans visibly.
blur: true if the brand and product name are blurry or hard to read.
glare: true if glare or a dark shadow hides part of the front.
front: true if the main front panel is what picture 2 shows.
match: "yes" if it is the product above, "no" if it is clearly another product, "unsure" if it cannot be read.
pro: 1 to 5: 5 = could be the maker's own studio picture, 4 = looks professional in a shop app, 3 = usable but amateur, 2 = poor, 1 = unusable.
why: at most 8 words."""
def S(props): return dict(type="object", properties=props, required=list(props), additionalProperties=False)
def E(*v): return dict(type="string", enum=list(v))
BOOL = dict(type="boolean")
HEAD = "This is a cut-out picture of a grocery product on plain white, for a supermarket's online catalogue. Be strict. "
UPQ = "Look at the large printed words on this package. Is the picture the right way up, so that the words read normally from left to right? Answer yes or no."
PROBE1 = dict(
    cut=HEAD + "Is a part of the package missing: a top, lid, corner, side or bottom cut off, a bite or hole in it, or only the label left of the whole package? Answer yes or no.",
    score=HEAD + "How good does it look for a shop page, considering sharp print, brightness, clean smooth outline, whole package, standing straight, seen from the front? 5 = studio photo, 4 = good, 3 = passable, 2 = poor, 1 = awful. Answer with one digit.")
def PROBE2(nm): return dict(
    hand=HEAD + "Is any part of a real hand, finger, thumb, nail or skin visible at the edge of or over the product (not a drawing or photo printed on the pack)? Answer yes or no.",
    bg=HEAD + "Is a leftover of the old surroundings visible next to the product: a patch of table, shelf, floor, cloth, wall, a shadow, a dark fringe or a second object? Answer yes or no.",
    front=HEAD + "Is this the front of the package, with the brand and the product name in large print? Answer yes or no.",
    open=HEAD + "Has the package been opened or partly used: lid off, seal torn, half empty, food taken out? Answer yes or no.",
    match=HEAD + f'Our record for it is "{nm}". Could this package be that product? Answer yes or no.')
SAMEQ = "Picture 1 shows the package of a product as it is sold now. Picture 2 is a cut-out picture for a shop page. Do both show the same package design, with the same label artwork (angle, light, size and background do not matter)? Answer yes or no."
def weigh1(p, n): return p["score"] - p["cut"] - 2 * max(0, .92 - n.get("solid", 1)) - (.15 if n["k"] == "H" else 0) - .5 * sum(n["cut"])
def weigh(p, n): return round(weigh1(p, n) - 1.5 * p["hand"] - .8 * p["bg"] - 1.5 * (1 - p["front"]) - .6 * p["open"] - .3 * (1 - p["match"]) + .5 * p.get("same", 0) - (.3 if n.get("scale", 1) > 1.6 else 0) - (.4 if max(n["pu"]) < .3 else 0), 2)
SCHEMA_S = S(dict(view=E("front", "back", "side", "top", "label", "food", "none"), match=E("yes", "no", "unsure"), whole=BOOL, hand=E("none", "touching", "covering"), up=E("up", "down", "left", "right"),
                  bg=E("white", "plain", "clutter"), others=BOOL, lang=E("en", "fr", "es", "other"), q=dict(type="integer", minimum=1, maximum=10),
                  box=dict(type="array", items=dict(type="integer", minimum=0, maximum=1000), minItems=4, maxItems=4)))
SCHEMA_J = S(dict(hand=BOOL, background=BOOL, missing=E("none", "small", "large"), edge=E("clean", "rough", "ragged"), up=E("up", "down", "left", "right"), tilt=BOOL, blur=BOOL, glare=BOOL, front=BOOL,
                  match=E("yes", "no", "unsure"), pro=dict(type="integer", minimum=1, maximum=5), why=dict(type="string", maxLength=70)))
def rank(p, sc, dims, c=""):
    """best uploads first. sc: {id: score}; dims: {id: (w, h, t)}"""
    ts = sorted(d[2] for d in dims.values() if d[2]); L = []
    pf = EYE["pref"].get(c); no = EYE["bad"].get(c, [])
    for i, s in sc.items():
        if i in no or not s: continue
        if pf and pf[0] == i: s = {**s, "view": "front", "match": "yes"}
        if not s or s["view"] in ("back", "side", "label", "food", "none") or s["match"] == "no": continue
        v = s["q"] + (3 if s["whole"] else -1) + {"none": 4, "touching": -2, "covering": -7}[s["hand"]] + {"white": 2, "plain": .8, "clutter": 0}[s["bg"]] - (2 if s["others"] else 0) \
            + (1 if s["lang"] == "en" else -.5) - (1 if s["match"] == "unsure" else 0) - (3 if s["view"] == "top" else 0) - (.5 if s["up"] in ("left", "right") else 0)
        w, h, t = dims.get(i, (0, 0, 0))
        if w: v += -3 if max(w, h) < 500 else -1 if max(w, h) < 900 else 0
        if t and len(ts) > 1: v += 1.2 * ts.index(t) / (len(ts) - 1)
        if i in p["f"]: v += .5
        if i == "cur": v -= .4
        if pf and pf[0] == i: v += 4   # seen by a person: a hand-free, tidy front
        L.append((round(v, 2), i))
    return sorted(L, reverse=True)
def good(j): return j and not j["hand"] and not j["background"] and j["missing"] != "large" and j["edge"] != "ragged" and j["up"] == "up" and not j["blur"] and j["front"] and j["match"] != "no" and j["pro"] >= 4
def worth(j):
    if not j: return -9
    return j["pro"] - 3 * j["hand"] - 2 * j["background"] - {"none": 0, "small": .4, "large": 3}[j["missing"]] - {"clean": 0, "rough": .4, "ragged": 2}[j["edge"]] - 3 * (j["up"] != "up") - .3 * j["tilt"] - 1.5 * j["blur"] - .5 * j["glare"] - 2 * (not j["front"]) - {"yes": 0, "unsure": .5, "no": 5}[j["match"]]

def crop(c, i, b, box):
    """the package and a little around it, 1400 px at most"""
    import numpy as np
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(b)); im.draft("RGB", (2000, 2000)); im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception: return None
    W, H = im.size; x0, y0, x1, y1 = [v / 1000 for v in box]
    if (x1 - x0) * (y1 - y0) < .02 or x1 <= x0: x0, y0, x1, y1 = 0, 0, 1, 1
    mx, my = .1 * (x1 - x0), .1 * (y1 - y0); B = [max(0, x0 - mx), max(0, y0 - my), min(1, x1 + mx), min(1, y1 + my)]; R = im.crop((int(B[0] * W), int(B[1] * H), int(B[2] * W), int(B[3] * H)))
    px = max((x1 - x0) * W, (y1 - y0) * H); R.thumbnail((1400, 1400), Image.LANCZOS)
    w, h = B[2] - B[0], B[3] - B[1]; bx = [(x0 - B[0]) / w * R.width, (y0 - B[1]) / h * R.height, (x1 - B[0]) / w * R.width, (y1 - B[1]) / h * R.height]
    return dict(c=c, i=i, rgb=np.ascontiguousarray(np.asarray(R)), box=bx, px=px, sides=[B[0] <= .002, B[1] <= .002, B[2] >= .998, B[3] >= .998])
def enc(o, q=90):
    from PIL import Image
    f = io.BytesIO(); Image.fromarray(o).save(f, "WEBP", quality=q, method=4); return f.getvalue()
def build(d, up_):
    """two outlines -> one or two finished pictures; runs in its own process"""
    import numpy as np, cv2; cv2.setNumThreads(1); sys.path.insert(0, os.getcwd()); import dec29_compose as D
    from PIL import Image
    out = []; V, iou = D.variants(d["A"].astype(np.float32) / 255, d["B"].astype(np.float32) / 255, d["hand"])
    for k, m in V:
        n = dict(iou=round(float(iou), 3), px=int(d["px"]), k=k); mm = m > .5; e = [mm[:, :2].any(1).mean(), mm[:2].any(0).mean(), mm[:, -2:].any(1).mean(), mm[-2:].any(0).mean()]; n["cut"] = [round(float(v), 2) if s else 0 for v, s in zip(e, d["sides"])]
        try: o = D.compose(d["rgb"], m, up_, note=n)
        except Exception as x: o = None; n["err"] = repr(x)[:80]
        if o is not None: out.append((k, np.asarray(Image.fromarray(o).resize((576, 576), Image.LANCZOS)), enc(o), n))
    s = Image.fromarray(np.ascontiguousarray(np.rot90(d["rgb"], {"left": 3, "right": 1, "down": 2}.get(up_, 0)))); s.thumbnail((448, 448)); return np.asarray(s), out

def fake(schema):
    if schema is SCHEMA_S: return dict(view="front", match="yes", whole=True, hand="none", up="up", bg="plain", others=False, lang="en", q=7, box=[100, 100, 900, 900])
    return dict(hand=False, background=False, missing="none", edge="clean", up="up", tilt=False, blur=False, glare=False, front=True, match="yes", pro=4, why="fake")

def main():
    import numpy as np, cv2, requests, multiprocessing as mp
    if not A.fake:
        import torch; torch.set_num_threads(12)
    cv2.setNumThreads(12)
    if not A.fake: pass
    else: torch = None
    from PIL import Image, ImageOps
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, get_token
    open("dec29_compose.py", "w").write(requests.get(A.base + "/dec29_compose.py", timeout=60).text); sys.path.insert(0, os.getcwd()); import dec29_compose as D
    procs = cf.ProcessPoolExecutor(min(20, max(2, len(os.sched_getaffinity(0)))), mp_context=mp.get_context("spawn")); list(procs.map(abs, range(64)))
    T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:.0f}s]", *a, flush=True)
    api = HfApi(); have = set(api.list_repo_files(A.repo, repo_type="dataset")); items = list(requests.get(A.list, timeout=90).json().items())
    if A.only: w = set(requests.get(A.only, timeout=60).text.split()); items = [x for x in items if x[0] in w]
    if A.n: items = items[A.start:A.start + A.n]
    if A.eye: EYE.update(requests.get(A.eye, timeout=60).json())
    prod = dict(items); say(len(items), "products"); up = lambda path, data: [api.upload_file(path_or_fileobj=data, path_in_repo=path, repo_id=A.repo, repo_type="dataset", commit_message=path)]
    # small pictures: from the thumbs zips when they exist, else downloaded now
    ex = cf.ThreadPoolExecutor(A.workers)
    def read_scores(tag): f = f"d29/{tag}_scores.json"; return json.loads(open(hf_hub_download(A.repo, f, repo_type="dataset")).read()) if f in have else {}
    def load_thumbs(tag, items, SC0, T):
        need = {c for c, _ in items if c not in SC0}
        if not need: return
        for f in sorted(f for f in have if re.fullmatch(rf"d29/thumbs_({'|'.join((A.thumbs or tag).split(','))})_\d+\.zip", f)):
            z = zipfile.ZipFile(hf_hub_download(A.repo, f, repo_type="dataset")); t = {}
            for n in z.namelist():
                c, i = n[:-4].split("/")
                if c in need: t.setdefault(c, {})[i] = z.read(n)
            T.update(t)   # whole products only: the reader takes a product as soon as it is here
        for c, r in ex.map(lambda kv: thumbs(*kv), [kv for kv in items if kv[0] in need and kv[0] not in T]): T[c] = r
    SC = read_scores(A.tag)
    for t_ in A.scores.split(",") if A.scores else []: SC = {**read_scores(t_), **SC}   # what earlier runs already looked at
    T = {}; th = threading.Thread(target=load_thumbs, args=(A.tag, items, SC, T)); th.start()
    import tarfile; fc = os.path.expanduser("~/.cache"); ft = "d29/flashinfer_cache.tar"   # compiled kernels from an earlier run: 90 s less at the start
    if ft in have: tarfile.open(hf_hub_download(A.repo, ft, repo_type="dataset")).extractall(fc, filter="data"); say("kernels restored")
    CUT = {}
    def cutters():
        from transformers import AutoModelForImageSegmentation, Sam2Processor, Sam2Model
        CUT["m"] = (AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to("cuda").eval().half(),
                    Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large"), Sam2Model.from_pretrained("facebook/sam2.1-hiera-large", dtype=torch.bfloat16).to("cuda").eval())
    if not A.fake:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        llm = LLM(model=A.model, max_model_len=4096, gpu_memory_utilization=A.util, limit_mm_per_prompt={"image": 2, "video": 0}, max_num_seqs=384, enable_prefix_caching=True, mm_processor_cache_gb=0, seed=1, enforce_eager=A.eager)
        say("model ready"); tc = threading.Thread(target=cutters); tc.start()
    def ask(prompts, schema, maxtok):
        sp = SamplingParams(temperature=0, max_tokens=maxtok, structured_outputs=StructuredOutputsParams(json=schema))
        ms = [[{"role": "user", "content": [{"type": "image_pil", "image_pil": im} for im in ims] + [{"type": "text", "text": t}]}] for ims, t in prompts]; r = []
        for o in llm.chat(ms, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False}):
            try: r.append(json.loads(o.outputs[0].text))
            except Exception: r.append(None)
        return r
    def quick(prompts, digit=()):
        """one-word answers, kept as a probability (yes), or as the expected digit for the prompts in `digit`"""
        import math
        sp = SamplingParams(temperature=0, max_tokens=1, logprobs=12); ms = [[{"role": "user", "content": [{"type": "image_pil", "image_pil": i} for i in (im if isinstance(im, tuple) else (im,))] + [{"type": "text", "text": t}]}] for im, t in prompts]; r = []
        for k, o in enumerate(llm.chat(ms, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})):
            p = {}
            for v in o.outputs[0].logprobs[0].values(): t = (v.decoded_token or "").strip().lower(); p[t] = p.get(t, 0) + math.exp(v.logprob)
            if k in digit: s = sum(p.get(str(d), 0) for d in range(1, 6)); r.append(round(sum(d * p.get(str(d), 0) for d in range(1, 6)) / s, 2) if s > .2 else 0)
            else: y, n = p.get("yes", 0), p.get("no", 0); r.append(round(y / (y + n), 3) if y + n > .2 else .5)
        return r
    pic = lambda b: Image.open(io.BytesIO(b)).convert("RGB")
    title = lambda p: ((p["b"] + " ") if p["b"] and p["b"].lower() not in p["n"].lower() else "") + p["n"] + (f" ({p['q']})" if p.get("q") else "")
    if ft not in have and os.path.isdir(fc + "/flashinfer"):
        b = io.BytesIO(); t = tarfile.open(fileobj=b, mode="w"); t.add(fc + "/flashinfer", "flashinfer"); t.close(); up(ft, b.getvalue())
    BG = []; bgp = cf.ThreadPoolExecutor(2)
    # 1. look at every upload
    if A.fake: ask = lambda prompts, schema, m: [fake(schema) for _ in prompts]; quick = lambda prompts, digit=(): [4.2 if k in digit else .1 if k % 7 else .9 for k in range(len(prompts))]
    full = {}; pool = cf.ThreadPoolExecutor(A.workers)
    def fulls(c):
        """the best uploads at full size: from the bulk copy; the site itself (slow) only when the bulk copy has none of them"""
        p = prod[c]; dims = {x[0]: (x[1], x[2], x[3]) for x in p["u"]}; R = rank(p, SC.get(c, {}), dims, c); out = []
        top = OPT.get(c, (A.top,))[0]
        for v, i in R[:top + 4]:
            if len(out) >= top: break
            b = bulk(urls(c, p, i)[1])
            if b: out.append((v, i, b))
        if not out and R: v, i = R[0]; b = get(urls(c, p, i)[1], 2) or get(urls(c, p, i)[0], 2); out = [(v, i, b)] if b else []
        T_ = {x[0]: x[3] for x in p["u"]}; F = sorted((i for i in p["f"] if i in T_), key=lambda i: T_[i]); ref = bulk(urls(c, p, F[-1])[0]) if F and out else None   # the front picture people chose last: the design sold now
        return out, ref
    done = {f for f in have if re.fullmatch(rf"d29/{re.escape(A.tag)}_\d+\.zip", f)}
    def want(cs):
        for c in cs: full[c] = pool.submit(fulls, c)
    OPT = {}   # per product: how many uploads to cut out, how many results to keep
    codes = [c for c, _ in items]
    want([c for k in range(0, len(codes), A.chunk) if f"d29/{A.tag}_{(A.start + k) // A.chunk:03d}.zip" not in done for c in codes[k:k + A.chunk] if c in SC])
    def look(tag, items, SC, T, th, then):
        """every upload of every product -> SC[code][upload]"""
        P_ = dict(items); todo = [c for c, _ in items if c not in SC]; q = []; n = 0; t1 = time.time(); bad = 0
        def flush():
            nonlocal q, n, bad
            if not q: return
            r = ask([([im], SCORE.format(name=title(P_[c]))) for c, i, im in q], SCHEMA_S, 160)
            for (c, i, _), s in zip(q, r): SC[c][i] = s; bad += s is None
            n += len(q); then(list(dict.fromkeys(c for c, _, _ in q))); q = []; say("looked at", n, "pictures,", f"{n / (time.time() - t1):.1f}/s, unread {bad}")
        for c in todo:
            while c not in T and th.is_alive(): time.sleep(.2)
            SC.setdefault(c, {})
            for i, b in T.pop(c, {}).items():
                try: q.append((c, i, pic(b)))
                except Exception: pass
            if len(q) >= 2000: flush()
        flush()
        if todo: BG.append(bgp.submit(up, f"d29/{tag}_scores.json", json.dumps(SC).encode()))
    parts = [items[k:k + A.chunk] for k in range(0, len(items), A.chunk)]; qn = 0
    def more():
        """the next list of the queue: its products are added at the end; False when there is none within --wait seconds"""
        nonlocal qn, th
        if not A.queue: return False
        t1 = time.time()
        while True:
            r = requests.get(f"{A.queue}{qn + 1:02d}.json?t={int(time.time())}", timeout=90)
            if r.status_code == 200: break
            if time.time() - t1 > A.wait: return False
            time.sleep(10)
        qn += 1; d = r.json(); o = d.pop("_opt", {}); new = [(c, v) for c, v in d.items() if c not in prod]
        if not new: return more()
        for c, _ in new: OPT[c] = (o.get("top", A.top), o.get("keep", A.keep))
        prod.update(new); th.join(); th = threading.Thread(target=load_thumbs, args=(A.tag, new, SC, T)); th.start()
        while len(codes) % A.chunk: codes.append(None)   # a list starts with a part of its own
        codes.extend(c for c, _ in new); parts.extend(new[k:k + A.chunk] for k in range(0, len(new), A.chunk)); say(f"LIST {qn}: {len(new)} products, parts from {(len(codes) - len(new)) // A.chunk:03d}")
        if o.get("look"): look(A.tag, new, SC, T, th, lambda cs: None)
        return True
    # 2. cut out
    if not A.fake:
        tc.join(); BR, SP, SM = CUT["m"]; say("cutters ready")
        MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        import torch.nn.functional as TF
        @torch.inference_mode()
        def cutall(L, bs=12):
            """both outlines on the GPU: BiRefNet (A) and SAM 2.1 prompted with the package's box (B)"""
            for k in range(0, len(L), bs):
                g = L[k:k + bs]; x = torch.cat([TF.interpolate(torch.from_numpy(d["rgb"]).to("cuda").permute(2, 0, 1)[None].float() / 255, (1024, 1024), mode="bilinear", antialias=True) for d in g]); x = (x - MEAN) / STD
                o = BR(x.half())[-1].sigmoid().float()
                bx = torch.tensor([[[c * 1024 / (d["rgb"].shape[1] if j % 2 == 0 else d["rgb"].shape[0]) for j, c in enumerate(d["box"])]] for d in g], device="cuda", dtype=torch.float32)
                r = SM(pixel_values=x.to(torch.bfloat16), input_boxes=bx.to(torch.bfloat16), multimask_output=True); ms = r.pred_masks[:, 0].float(); sc = r.iou_scores[:, 0].float(); S_ = ms.shape[-1]
                for n, d in enumerate(g):
                    h, w = d["rgb"].shape[:2]; x0, y0, x1, y1 = [int(max(0, min(S_, round(float(v) * S_ / 1024)))) for v in bx[n, 0]]; cov = (ms[n][:, y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] > 0).float().mean((1, 2)); j = int((sc[n] + .8 * cov).argmax())
                    d["A"] = (TF.interpolate(o[n][None], (h, w), mode="bilinear")[0, 0].clamp(0, 1) * 255).byte().cpu().numpy(); d["B"] = (TF.interpolate(ms[n, j][None, None], (h, w), mode="bicubic")[0, 0].sigmoid() * 255).byte().cpu().numpy()
    else:
        def cutall(L):
            for d in L:
                h, w = d["rgb"].shape[:2]; d["A"] = np.zeros((h, w), np.uint8); cv2.ellipse(d["A"], (w // 2, h // 2), (int(w * .4), int(h * .42)), 5, 0, 360, 255, -1); d["B"] = d["A"].copy()
    waiting = []
    def finish(name, cs, PK, REF, L, res, g_, c_, u_):
        t3 = time.time(); R = list(zip(L, res)); t4 = time.time(); say(f"{name}: waited {t4 - t3:.0f}s for the pictures"); Q = []
        for d, (s, out) in R:
            for v, o, b, n in out: Q.append((d, v, o, b, n, Image.fromarray(s)))
        ims = [Image.fromarray(x[2]) for x in Q]; a1 = quick([(im, q) for im in ims for q in PROBE1.values()], set(range(1, 2 * len(ims), 2))); best = {}
        for z_, x in enumerate(Q):
            d, n = x[0], x[4]; p = dict(cut=a1[2 * z_], score=a1[2 * z_ + 1]); w = weigh1(p, n); key = (d["c"], d["i"])
            if key not in best or w > best[key][0]: best[key] = (w, z_, p)
        t5 = time.time(); say(f"first look {len(Q)} in {t5 - t4:.0f}s"); B_ = list(best.values()); pr = []; own = []
        for w, z_, p in B_:
            c = Q[z_][0]["c"]
            for k_, q_ in PROBE2(title(dict(prod[c], q=""))).items(): pr.append((ims[z_], q_)); own.append((p, k_))
            if REF.get(c): pr.append(((REF[c], ims[z_]), SAMEQ)); own.append((p, "same"))
        for (p, k_), v in zip(own, quick(pr)): p[k_] = v
        say(f"second look {len(pr)} in {time.time() - t5:.0f}s"); t5 = time.time(); log = {c: dict(picks=PK[c], res=[]) for c in cs}
        zb = io.BytesIO(); z = zipfile.ZipFile(zb, "w", zipfile.ZIP_STORED); by = {}
        for w, z_, p in B_:
            d, v, o, b, n, s = Q[z_]; n["pu"] = d["pu"]; n["up"] = d["up"]; fn = f"{d['c']}_{d['i']}_{v}"; w = weigh(p, n); log[d["c"]]["res"].append(dict(f=fn, id=d["i"], n=n, p=p, w=w, ok=w >= 3.0)); by[fn] = b
        for c in cs: log[c]["res"].sort(key=lambda r: -r["w"])
        for c in cs:
            for r in (log[c]["res"] if A.masks else log[c]["res"][:OPT.get(c, (0, A.keep))[1]]): z.writestr(f"out/{r['f']}.webp", by[r["f"]])
        if A.masks:
            for d, _ in R:
                z.writestr(f"src/{d['c']}_{d['i']}.webp", enc(d["rgb"], 92))
                for kk in "AB": z.writestr(f"src/{d['c']}_{d['i']}_{kk}.png", cv2.imencode(".png", d[kk])[1].tobytes())
        z.writestr("log.json", json.dumps(log)); z.close(); BG.append(bgp.submit(up, name, zb.getvalue()))
        say(name, len(cs), "products", len(L), "cutouts", len(Q), "pictures, ok for", sum(any(r["ok"] for r in log[c]["res"]) for c in cs), f"| get {g_:.0f}s cut {c_:.0f}s turns {u_:.0f}s wait {t4 - t3:.0f}s judge {t5 - t4:.0f}s zip {time.time() - t5:.0f}s")
        if not A.fake:
            BG[-1].result()
            r = requests.head(hf_hub_url(A.repo, name, repo_type="dataset"), headers={"Authorization": f"Bearer {get_token()}"}, allow_redirects=False); print("SIGNED", r.headers.get("Location"), flush=True)
    k = -A.chunk
    while True:
        k += A.chunk
        if k >= len(codes) and not (time.time() - T0 < A.minutes * 60 and (finish(*waiting.pop(0)) if waiting else None, more())[1]): break
        name = f"d29/{A.tag}_{(A.start + k) // A.chunk:03d}.zip"
        if name in done: continue
        if time.time() - T0 > A.minutes * 60: say("time up, run again"); break
        kk_ = k // A.chunk; look(A.tag, sum(parts[kk_:kk_ + 2], []), SC, T, th, want)   # this part and the next one, so that its full pictures come down meanwhile
        want([c for p_ in parts[kk_:kk_ + 3] for c, _ in p_ if c in SC and c not in full])
        cs = [c for c in codes[k:k + A.chunk] if c]; t = time.time(); want([c for c in cs if c not in full]); G = {c: full.pop(c).result() for c in cs}; ta = time.time(); REF = {}
        for c in cs:
            G[c], r_ = G[c]
            try: REF[c] = pic(r_) if r_ else None
            except Exception: REF[c] = None
        jobs = [(c, i, b, SC[c][i]["box"]) for c in cs for _, i, b in G[c]]
        PK = {c: [(v, i) for v, i, _ in G[c]] for c in cs}; L = [d for d in (procs.map(crop, *zip(*jobs), chunksize=4) if jobs else []) if d]; t2 = time.time(); say("downloaded", f"{ta - t:.0f}s, cropped {len(L)} {t2 - ta:.0f}s")
        cutall(L); t3 = time.time(); say(f"cut {t3 - t2:.0f}s")
        # which way up: each crop is shown at four turns; the most readable one wins
        UPS = ["up", "right", "down", "left"]; Z = []
        for d in L:
            h, w = d["rgb"].shape[:2]; f_ = 384 / max(h, w); sm = cv2.resize(d["rgb"], (max(28, int(w * f_)), max(28, int(h * f_))), interpolation=cv2.INTER_AREA); Z += [(Image.fromarray(np.ascontiguousarray(np.rot90(sm, k))), UPQ) for k in range(4)]
        pu = quick(Z)
        for n, d in enumerate(L):
            p = pu[4 * n:4 * n + 4]; g = UPS.index(SC[d["c"]][d["i"]]["up"]); b = int(np.argmax(p)); d["up"] = UPS[b if p[b] - p[g] > .12 else g]; d["pu"] = p
            e = EYE["pref"].get(d["c"])
            if e and e[0] == d["i"] and e[1]: d["up"] = e[1]
        say(f"turns {time.time() - t3:.0f}s, changed", sum(d["up"] != SC[d["c"]][d["i"]]["up"] for d in L)); t3b = time.time()
        for d in L: d["hand"] = SC[d["c"]][d["i"]]["hand"] != "none"
        # the pictures are put together by the other processors while this one goes on: the next part is cut, then this one is judged
        waiting.append((name, cs, PK, REF, L, procs.map(build, L, [d["up"] for d in L], chunksize=4), t2 - t, t3 - t2, time.time() - t3b + t3b - t3))
        if len(waiting) > 1: finish(*waiting.pop(0))
    while waiting: finish(*waiting.pop(0))
    if A.next:
        it = list(requests.get(A.next, timeout=90).json().items()); tg = A.next.split("/")[-1][:-5]; S2 = read_scores(tg); T2 = {}; t2 = threading.Thread(target=load_thumbs, args=(tg, it, S2, T2)); t2.start(); look(tg, it, S2, T2, t2, lambda cs: None)
    for f in BG: f.result()
    say("ALL DONE"); os._exit(0)
if __name__ == "__main__": main()
