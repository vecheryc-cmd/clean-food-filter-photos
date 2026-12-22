# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch==2.6.0", "torchvision==0.21.0", "transformers==4.47.1", "timm", "kornia", "einops", "sam2==1.1.0",
#   "numpy", "opencv-contrib-python-headless", "pillow", "huggingface_hub<1", "requests", "onnxruntime",
# ]
# ///
"""Clean Food Filter: photo redo (hands and clutter), GPU job, 2026-12-22. Plan: docs/photos/2026-12-16-photo-redo-plan.md.
Two cutouts per photo, both made only of the photo's own pixels on white:
  A = BiRefNet (MIT) outline with every hand (Grounding DINO base + SAM 2.1 large, Apache-2.0) cut away;
  B = SAM 2.1 outline prompted with the "food package" box, hand cut away (helps where BiRefNet keeps only the label).
A small gap a hand leaves at the package's edge (3% or less) is filled by LaMa (Apache-2.0); a hand over the printed front
is never painted. No sharpening, no redraw. Output: PRIVATE dataset, redo/<tag>.zip and redo_sheets/<tag>/ (original | A | B).
Re-running skips finished shards."""
import argparse, concurrent.futures as cf, csv, io, json, time, zipfile
import numpy as np, cv2, requests, torch, onnxruntime as ort
from PIL import Image, ImageOps, ImageDraw
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
P = argparse.ArgumentParser()
P.add_argument("--list", required=True); P.add_argument("--tag", required=True)
P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--shard", type=int, default=300)
P.add_argument("--limit", type=int, default=0); P.add_argument("--only-shards", default=""); P.add_argument("--max-shards", type=int, default=0)
A = P.parse_args(); DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", flush=True)
api = HfApi(); have = set(api.list_repo_files(A.repo, repo_type="dataset"))
from transformers import AutoModelForImageSegmentation, AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.sam2_image_predictor import SAM2ImagePredictor
BR = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(DEV).eval()
if DEV == "cuda": BR = BR.half()
DT = torch.float16 if DEV == "cuda" else torch.float32
GP = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
GD = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(DEV).eval()
SAM = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large", device=DEV)
LAMA = ort.InferenceSession(hf_hub_download("Carve/LaMa-ONNX", "lama_fp32.onnx"), providers=["CPUExecutionProvider"])
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

@torch.no_grad()
def prob(rgb):
    x = torch.from_numpy(cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA)).to(DEV).permute(2, 0, 1)[None].float() / 255
    o = BR(((x - MEAN) / STD).to(DT))[-1].sigmoid().float()[0, 0].cpu().numpy()
    return cv2.resize(o, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
@torch.no_grad()
def detect(im, text, thr):
    i = GP(images=im, text=text, return_tensors="pt").to(DEV); o = GD(**i)
    r = GP.post_process_grounded_object_detection(o, i.input_ids, box_threshold=thr, text_threshold=0.2, target_sizes=[im.size[::-1]])[0]
    return sorted(zip(r["scores"].tolist(), r["boxes"].tolist()), key=lambda t: -t[0])
def sam(box=None, pos=(), neg=()):
    kw = {}
    if len(pos) + len(neg): kw = dict(point_coords=np.array(list(pos) + list(neg), np.float32), point_labels=np.array([1] * len(pos) + [0] * len(neg)))
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        m, s, _ = SAM.predict(box=None if box is None else np.array(box, np.float32), multimask_output=True, **kw)
    return m > 0, s
def skinmap(rgb):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); return (y[..., 1] >= 133) & (y[..., 1] <= 180) & (y[..., 2] >= 77) & (y[..., 2] <= 130)
def biggest(m, keep=1.0):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1: return m.astype(bool)
    big = st[1:, 4].max(); return np.isin(lab, [i for i in range(1, n) if st[i, 4] >= keep * big])
def fill(m):
    h, w = m.shape; ff = np.pad(m.astype(np.uint8), 1).copy(); mk = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 2); return ff[1:-1, 1:-1] != 2
def hull(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); o = np.zeros(m.shape, np.uint8)
    if cs: cv2.fillPoly(o, [cv2.convexHull(np.concatenate(cs))], 1)
    return o > 0
def grow(m, r): return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
def shrink(m, r): return cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
def pts_in(m, k):
    if not m.any(): return []
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); ys, xs = np.where(d >= max(2.0, 0.35 * d.max()))
    if len(ys) == 0: return []
    i0 = int(np.argmax(d[ys, xs])); out = [(int(xs[i0]), int(ys[i0]))]; dist = np.hypot(xs - xs[i0], ys - ys[i0])
    while len(out) < k:
        j = int(np.argmax(dist))
        if dist[j] < 5: break
        out.append((int(xs[j]), int(ys[j]))); dist = np.minimum(dist, np.hypot(xs - xs[j], ys - ys[j]))
    return out
def bbox(m):
    ys, xs = np.where(m); return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
def inpaint(rgb, I):
    h, w = I.shape; x0, y0, x1, y1 = bbox(I); s = int(max(96, max(y1 - y0, x1 - x0) * 1.6)); cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    Y0, X0 = max(0, cy - s // 2), max(0, cx - s // 2); Y1, X1 = min(h, Y0 + s), min(w, X0 + s)
    crop = rgb[Y0:Y1, X0:X1].astype(np.float32) / 255; mk = I[Y0:Y1, X0:X1].astype(np.float32); ch, cw = crop.shape[:2]; side = max(ch, cw)
    pad = np.zeros((side, side, 3), np.float32); pad[:ch, :cw] = crop; pm = np.ones((side, side), np.float32); pm[:ch, :cw] = mk
    x = cv2.resize(pad, (512, 512), interpolation=cv2.INTER_AREA); m = (cv2.resize(pm, (512, 512), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
    y = LAMA.run(None, {"image": (x * (1 - m[..., None])).transpose(2, 0, 1)[None], "mask": m[None, None]})[0][0].transpose(1, 2, 0)
    if y.max() <= 1.5: y = y * 255
    y = cv2.resize(np.clip(y, 0, 255), (side, side), interpolation=cv2.INTER_CUBIC)[:ch, :cw]
    res = rgb.astype(np.float32).copy(); sf = np.maximum(cv2.GaussianBlur(mk, (0, 0), 1.2), mk)[..., None]
    res[Y0:Y1, X0:X1] = res[Y0:Y1, X0:X1] * (1 - sf) + y * sf; return np.clip(res, 0, 255).astype(np.uint8)
def edge(mask, img, p=None):
    """soft edge: BiRefNet's own where it agrees, else a guided filter that follows the photo"""
    gr = max(2, int(0.004 * max(mask.shape))); g = cv2.ximgproc.guidedFilter(img, mask.astype(np.float32), gr, 1e-4); g = np.clip((g - 0.15) / 0.7, 0, 1)
    if p is not None: g = np.where(np.abs(p - mask) < 0.7, np.clip((p - 0.25) / 0.6, 0, 1), g)
    g[shrink(mask, gr)] = 1; g[~grow(mask, gr)] = 0; return g.astype(np.float32)
def compose(rgb, a):
    x0, y0, x1, y1 = bbox(a > 0.5); c = rgb[y0:y1 + 1, x0:x1 + 1].astype(np.float32); ca = a[y0:y1 + 1, x0:x1 + 1, None]; c = c * ca + 255 * (1 - ca)
    hh, ww = c.shape[:2]; k = 768 / max(hh, ww); nw, nh = max(1, round(ww * k)), max(1, round(hh * k))
    c = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    o = Image.new("RGB", (800, 800), (255, 255, 255)); o.paste(c, ((800 - nw) // 2, (800 - nh) // 2)); return np.asarray(o)

def hands(rgb, im, sk, P0):
    h, w = sk.shape; N = h * w; out = np.zeros((h, w), bool); info = []
    boxes = []
    for sc, b in detect(im, "hand. finger.", 0.22)[:8]:
        b = [max(0, b[0]), max(0, b[1]), min(w - 1, b[2]), min(h - 1, b[3])]; got = None
        if (b[2] - b[0]) * (b[3] - b[1]) <= 0.6 * N:
            m, s = sam(box=b)
            for i in np.argsort(-s):
                if 0.002 * N < m[i].sum() < 0.4 * N and sk[m[i]].mean() >= (0.55 if sc >= 0.3 else 0.7): got = m[i]; break
        info.append(f"{sc:.2f}{'+' if got is not None else '-'}")
        if got is not None: out |= got
        if (b[2] - b[0]) * (b[3] - b[1]) <= 0.6 * N: boxes.append(b)
    # a hand comes in from outside the photo, or lies mostly outside the package; else it is the food's own colour
    if out.any():
        Hu = hull(P0) if P0.any() else np.zeros_like(out); n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8); keep = np.zeros_like(out)
        for k in range(1, n):
            x0, y0, ww, hh, a = st[k]; c = lab == k
            if x0 <= 3 or y0 <= 3 or x0 + ww >= w - 4 or y0 + hh >= h - 4 or (c & Hu).sum() / max(1, a) < 0.8: keep |= c
        out = keep
    # slivers of finger the outline missed: spots of this hand's own colour, near the hand, at the package's edge
    if out.any():
        lab_ = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32); core = shrink(out, 3); core = core if core.any() else out
        v = lab_[core]; md = np.median(v, 0); sd = np.maximum(v.std(0), [12, 4, 4]); dist = np.sqrt((((lab_ - md) / sd) ** 2 * [0.5, 1, 1]).sum(2))
        zone = grow(out, max(8, int(0.05 * min(h, w)))); g = int(0.02 * max(h, w))
        for b in boxes: zone[max(0, int(b[1]) - g):int(b[3]) + g, max(0, int(b[0]) - g):int(b[2]) + g] = 1
        c = (dist < 1.8) & sk & zone & ~out; c = cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        near = grow(out, 6) | ~shrink(P0, 6); n, lab, st, _ = cv2.connectedComponentsWithStats(c, 8); add = 0
        for k in range(1, n):
            if 12 < st[k, 4] < 0.02 * N and (lab == k)[near].any(): out |= lab == k; add += int(st[k, 4])
        info.append(f"slivers {add / N:.4f}")
    return out, info
def finish(rgb, M, Hd, Hm, p):
    """M package mask (may include hand) -> image, note"""
    r = max(3, int(0.015 * min(M.shape))); P = fill(biggest(M & ~Hd))
    P &= ~Hd; P = biggest(P)
    if P.mean() < 0.02: return None, "too small"
    sides = sum(float(e.mean()) > 0.25 for e in (P[:3].any(0), P[-3:].any(0), P[:, :3].any(1), P[:, -3:].any(1)))
    if sides >= 3: return None, f"fills frame {sides}"
    if not Hm.any(): return compose(rgb, edge(P, rgb, p)), f"touch {sides}"
    Hu = hull(P); I = Hd & Hu; frac = float(I.sum() / max(1, (P | I).sum())); note = f"touch {sides} hand-in-pack {frac:.3f}"
    if I.any() and frac <= 0.03 and (I & Hu & ~shrink(Hu, r)).any():
        rgb2 = inpaint(rgb, I); return compose(rgb2, edge(biggest((P | I) & Hu), rgb2)), note + " filled"
    return compose(rgb, edge(P, rgb)), note + (" OVER-FRONT" if frac > 0.03 else "")
def work(rgb):
    im = Image.fromarray(rgb); h, w = rgb.shape[:2]; sk = skinmap(rgb); p = prob(rgb); P0 = fill(biggest(p > 0.5, 0.25))
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): SAM.set_image(rgb)
    Hm, hi = hands(rgb, im, sk, P0); r = max(3, int(0.012 * min(h, w))); Hd = grow(Hm, r) if Hm.any() else Hm
    a = b = None; na = "no object"; nb = "no box"
    if P0.any(): a, na = finish(rgb, P0, Hd, Hm, p)
    best = None
    for sc, q in detect(im, "food package. bottle. jar. can. box. bag.", 0.25)[:8]:
        area = (q[2] - q[0]) * (q[3] - q[1]) / (h * w); cx = abs((q[0] + q[2]) / 2 / w - .5) + abs((q[1] + q[3]) / 2 / h - .5)
        if area < 0.05: continue
        s = sc + 0.5 * min(area, 0.8) - 0.4 * cx
        if best is None or s > best[0]: best = (s, q, sc)
    if best:
        q = [max(0, best[1][0]), max(0, best[1][1]), min(w - 1, best[1][2]), min(h - 1, best[1][3])]
        neg = pts_in(Hm, 2); m, s = sam(box=q, neg=neg); bx = np.zeros((h, w), bool); bx[int(q[1]):int(q[3]) + 1, int(q[0]):int(q[2]) + 1] = 1
        # prefer the mask that fills the package's box (a label alone does not)
        sco = [float(s[i]) + 0.8 * float((m[i] & bx).sum() / bx.sum()) - 0.5 * float((m[i] & Hm).sum() / max(1, m[i].sum())) for i in range(len(s))]
        b, nb = finish(rgb, fill(biggest(m[int(np.argmax(sco))])), Hd, Hm, None); nb += f" box {best[2]:.2f}"
    return a, b, dict(a=na, b=nb, hands=hi, hand_area=round(float(Hm.mean()), 4))

S = requests.Session(); S.headers["User-Agent"] = "CleanFoodFilter/0.1 (photo clean-up; contact via openfoodfacts app account)"
def fetch(bc, u):
    err = "download failed"
    for v in (u.replace(".400.jpg", ".full.jpg"), u):
        for k in range(3):
            try:
                r = S.get(v, timeout=60)
                if r.status_code == 200 and len(r.content) > 500:
                    im = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB"); im.thumbnail((1400, 1400)); return bc, np.ascontiguousarray(np.asarray(im)), None
                if r.status_code == 404: break
            except Exception as e: err = repr(e)[:120]
            time.sleep(1 + 2 * k)
    return bc, None, err
def sheets(items, tag, T=300, per=12):
    out = []
    for s in range(0, len(items), per):
        ch = items[s:s + per]; W = 2 * (3 * T + 40); H = 6 * (T + 24) + 8; sh = Image.new("RGB", (W, H), (190, 190, 190)); d = ImageDraw.Draw(sh)
        for i, (bc, o, a, b) in enumerate(ch):
            x = (i % 2) * (3 * T + 40) + 10; y = (i // 2) * (T + 24) + 6; d.text((x, y), f"{s + i + 1}  {bc}   original | A | B", fill=(0, 0, 0))
            for j, arr in enumerate((o, a, b)):
                t = Image.new("RGB", (T, T), (120, 120, 120))
                if arr is not None: q = Image.fromarray(arr); q.thumbnail((T, T)); t.paste(q, ((T - q.width) // 2, (T - q.height) // 2))
                sh.paste(t, (x + j * (T + 4), y + 14))
        f = io.BytesIO(); sh.save(f, "JPEG", quality=88); out.append((f"{tag}_p{s // per + 1:02d}.jpg", f.getvalue(), [c[0] for c in ch]))
    return out
def webp(a): f = io.BytesIO(); Image.fromarray(a).save(f, "WEBP", quality=90, method=5); return f.getvalue()
def run(si, items):
    tag = f"{A.tag}_s{si:03d}"; t0 = time.time(); rows = []; rev = []; zb = io.BytesIO(); z = zipfile.ZipFile(zb, "w", zipfile.ZIP_STORED)
    with cf.ThreadPoolExecutor(6) as ex:
        for bc, rgb, err in ex.map(lambda kv: fetch(*kv), items):
            try:
                if err: raise RuntimeError(err)
                a, b, st = work(rgb)
                for k, arr in (("a", a), ("b", b)):
                    if arr is not None: z.writestr(f"{k}/{bc}.webp", webp(arr))
                rows.append([bc, "ok", json.dumps(st)]); f = 600 / max(rgb.shape[:2])
                rev.append((bc, cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else rgb, a, b))
            except Exception as e:
                rows.append([bc, "error", repr(e)[:200]]); print(bc, repr(e)[:200], flush=True)
    lb = io.StringIO(); csv.writer(lb).writerows(rows); z.writestr("log.csv", lb.getvalue()); z.close(); ss = sheets(rev, tag)
    ops = [CommitOperationAdd(f"redo/{tag}.zip", zb.getvalue()), CommitOperationAdd(f"redo_sheets/{tag}/log.csv", lb.getvalue().encode()),
           CommitOperationAdd(f"redo_sheets/{tag}/manifest.json", json.dumps({f: m for f, _, m in ss}).encode())] + [CommitOperationAdd(f"redo_sheets/{tag}/{f}", d) for f, d, _ in ss]
    api.create_commit(A.repo, repo_type="dataset", operations=ops, commit_message=f"redo {tag}")
    dt = time.time() - t0; print(f"{tag}: {sum(r[1] == 'ok' for r in rows)}/{len(rows)} ok, {dt:.0f}s ({dt / max(1, len(rows)):.2f}s/photo)", flush=True)
items = list(requests.get(A.list, timeout=60).json().items()); items = items[:A.limit] if A.limit else items
only = {int(x) for x in A.only_shards.split(",") if x}; new = 0; T0 = time.time()
for si in range(0, len(items), A.shard):
    k = si // A.shard
    if (only and k not in only) or f"redo/{A.tag}_s{k:03d}.zip" in have or (A.max_shards and new >= A.max_shards): continue
    new += 1; run(k, items[si:si + A.shard])
print(f"ALL DONE {time.time() - T0:.0f}s", flush=True)
