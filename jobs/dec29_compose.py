"""Clean Food Filter, Dec 29 photo pass: turn one cut-out (photo crop + soft mask) into an 800 x 800 product picture on white.
Only the photo's own pixels: rotate, straighten, square up a flat front, crop close, mild exposure and white balance. No drawing."""
import numpy as np, cv2
SIZE, FILL = 800, 0.96

def main_part(m, keep=0.12):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1: return m.astype(bool)
    big = st[1:, 4].max(); return np.isin(lab, [i for i in range(1, n) if st[i, 4] >= keep * big])
def fill(m):
    h, w = m.shape; ff = np.pad(m.astype(np.uint8), 1).copy(); mk = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 2); return ff[1:-1, 1:-1] != 2
def clean_mask(a, keep=0.12):
    """soft mask 0..1 -> one solid object with a smooth outline and a soft edge about 2 px wide at output size"""
    h, w = a.shape; L = max(h, w); b = fill(main_part(a > 0.5, keep))
    k = max(1, int(L * 0.004)); e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, e); b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, e); b = main_part(b, keep)
    s = L * 0.003; g = cv2.GaussianBlur(b.astype(np.float32), (0, 0), max(0.8, s))
    # 0.62: the outline sits a touch inside, so no line of background is left around the product
    return np.clip((g - 0.42) / 0.40, 0, 1) if s > 0.8 else np.clip((g - 0.35) / 0.5, 0, 1)
def bbox(m):
    ys, xs = np.where(m); return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
def warp(rgb, a, M, size, persp=False):
    f = cv2.warpPerspective if persp else cv2.warpAffine
    return (f(rgb, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
            np.clip(f(a, M, size, flags=cv2.INTER_LINEAR, borderValue=0), 0, 1))
def rotate(rgb, a, deg):
    h, w = a.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1); c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h * s + w * c) + 2, int(h * c + w * s) + 2
    M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2; return warp(rgb, a, M, (W, H))
def hull_of(a):
    cs, _ = cv2.findContours((a > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.convexHull(np.concatenate(cs))[:, 0].astype(np.float32)
def quad_of(H, area):
    """four-corner outline of the hull, if the object really is four-cornered"""
    per = cv2.arcLength(H[:, None], True)
    for e in np.linspace(0.02, 0.09, 15):
        q = cv2.approxPolyDP(H[:, None], e * per, True)[:, 0]
        if len(q) == 4: break
        if len(q) < 4: return None
    else: return None
    # sides from the hull points near each side (rounded corners pull approxPolyDP's corners inwards)
    P = []
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]; d = (r - p) / (np.linalg.norm(r - p) + 1e-6); L = np.linalg.norm(r - p); D = []
        for t in range(len(H)):
            u, v = H[t], H[(t + 1) % len(H)]
            for s in np.linspace(0, 1, max(2, int(np.linalg.norm(v - u) / 6))): D.append(u + (v - u) * s)
        D = np.array(D); al = (D - p) @ d; off = np.abs((D - p) @ np.array([-d[1], d[0]])); near = D[(al > .12 * L) & (al < .88 * L) & (off < .05 * L + 3)]
        if len(near) < 4: return None
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel(); P.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p, d), (r, e) = P[i - 1], P[i]; A = np.array([d, -e]).T
        if abs(np.linalg.det(A)) < 0.2: return None
        out.append(p + d * np.linalg.solve(A, r - p)[0])
    out = np.array(out, np.float32); s = out.sum(1); o = out[np.argsort(np.arctan2(*(out - out.mean(0)).T[::-1]))]; i = int(np.argmin(o.sum(1))); o = np.roll(o, -i, 0)
    return o   # top-left, top-right, bottom-right, bottom-left
def tone(rgb, a):
    """mild exposure and white balance, measured on the product only"""
    m = a > 0.9
    if m.sum() < 500: return rgb
    x = rgb.astype(np.float32); px = x[m][:: max(1, m.sum() // 60000)]; lum = px @ np.array([.299, .587, .114], np.float32)
    hi = np.percentile(lum, 98.5); lo = np.percentile(lum, 1.0); top = px[lum >= np.percentile(lum, 92)]; sat = (top.max(1) - top.min(1)) / (top.max(1) + 1)
    neu = top[sat < 0.22]
    if len(neu) > 0.25 * len(top):   # there is something white or gray on the pack: take most of its colour cast out
        c = neu.mean(0); g = c.mean() / np.maximum(c, 1); x = x * np.clip(1 + 0.9 * (g - 1), 0.85, 1.18)
    lo = min(lo, 28.0) * 0.8; gain = np.clip(248 / max(hi, 1), 1.0, 1.45); x = (x - lo) * (gain * 255 / (255 - lo) if gain > 1 else 255 / (255 - lo))
    md = np.median(np.clip(lum - lo, 0, None) * gain) / 255
    if md < 0.42: gm = np.clip(np.log(0.42) / np.log(max(md, 0.05)), 0.78, 1.0); x = 255 * np.power(np.clip(x, 0, 255) / 255, gm)
    # soft shoulder instead of clipping
    return np.clip(np.where(x > 235, 235 + 20 * np.tanh((x - 235) / 20), x), 0, 255).astype(np.uint8)
def defringe(rgb, a):
    """colour of the edge pixels from just inside the product, so no background colour shows in the soft edge"""
    s = max(rgb.shape[:2]) * 0.004; w = (a > 0.97).astype(np.float32); n = cv2.GaussianBlur(w, (0, 0), s); c = cv2.GaussianBlur(rgb.astype(np.float32) * w[..., None], (0, 0), s) / np.maximum(n, 1e-3)[..., None]
    k = ((a < 0.97) & (n > 0.02))[..., None]; return np.where(k, np.clip(c, 0, 255), rgb).astype(np.uint8)
def text_angle(rgb, a, lim=16):
    """lean of the printed lines: the turn at which rows of edges line up best (from Worker P2's fixpic.py)"""
    h, w = a.shape; k = 400 / max(h, w); g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA)
    m = cv2.erode((cv2.resize(a, g.shape[::-1]) > .5).astype(np.uint8), np.ones((13, 13))); s = 440; pad = lambda x: cv2.copyMakeBorder(x, (s - x.shape[0]) // 2, s - x.shape[0] - (s - x.shape[0]) // 2, (s - x.shape[1]) // 2, s - x.shape[1] - (s - x.shape[1]) // 2, cv2.BORDER_CONSTANT)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)) * m
    if not m.any(): return 0.0, 0.0
    e = pad(np.minimum(e, np.percentile(e[m > 0], 98)))
    def sc(t): p = cv2.warpAffine(e, cv2.getRotationMatrix2D((s / 2, s / 2), t, 1), (s, s)).sum(1); return float(((p[1:] - p[:-1]) ** 2).sum())
    A = np.arange(-lim, lim + .1, 1.); v = np.array([sc(t) for t in A]); b = A[v.argmax()]; B = np.arange(b - 1, b + 1.01, .25); u = np.array([sc(t) for t in B]); return float(B[u.argmax()]), float(u.max() / max(1e-6, np.median(v)))
def compose(rgb, alpha, up="up", straighten=True, note=None):
    """rgb: crop of the photo (uint8), alpha: soft mask 0..1, up: where the top of the printed letters points"""
    note = {} if note is None else note
    a = clean_mask(alpha)
    if (a > 0.5).mean() < 0.01: return None
    if up in ("left", "right", "down"):
        k = {"left": 3, "right": 1, "down": 2}[up]; rgb = np.ascontiguousarray(np.rot90(rgb, k)); a = np.ascontiguousarray(np.rot90(a, k))
    rgb = defringe(rgb, a); m = a > 0.5; H = hull_of(a); area = float(m.sum()); solid = area / max(1, cv2.contourArea(H[:, None])); note["solid"] = round(solid, 3)
    done = False
    if straighten:
        q = quad_of(H, area); note["quad"] = None
        if q is not None:
            qa = cv2.contourArea(q[:, None]); hm = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(hm, q.astype(np.int32), 1); iou = (hm.astype(bool) & m).sum() / max(1, (hm.astype(bool) | m).sum()); note["quad"] = round(float(iou), 3)
            t, r, b, l = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]; tilt = np.degrees(np.arctan2(*(q[1] - q[0])[::-1])); skew = max(t / b, b / t, l / r, r / l)
            note.update(tilt=round(float(tilt), 1), skew=round(float(skew), 2))
            if iou > 0.955 and skew < 1.45 and abs(tilt) < 25:
                W, Hh = (t + b) / 2, (l + r) / 2; pad = 0.03 * max(W, Hh); D = np.array([[pad, pad], [pad + W, pad], [pad + W, pad + Hh], [pad, pad + Hh]], np.float32)
                rgb, a = warp(rgb, a, cv2.getPerspectiveTransform(q, D), (int(W + 2 * pad), int(Hh + 2 * pad)), True); done = True; note["squared"] = 1
        if not done:
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(H); ang = (ang + 45) % 90 - 45; rect = area / max(1, rw * rh); o = None   # o: lean of the outline
            if rect > 0.80: o = ang
            else:
                ys, xs = np.where(m); C = np.cov(np.stack([xs, ys]).astype(np.float64)[:, ::max(1, len(xs) // 40000)]); ev, V = np.linalg.eigh(C); v = V[:, 1]
                if ev[1] / ev[0] > 2.2: o = (np.degrees(np.arctan2(v[1], v[0])) + 45) % 90 - 45
            t, q = text_angle(rgb, a); note.update(outline=None if o is None else round(float(o), 1), text=round(t, 1), sure=round(q, 1)); d = 0
            if o is not None and abs(o - t) <= 3.5 and q > 1.3: d = (o + t) / 2
            elif o is not None and rect > 0.92 and abs(o) <= 20: d = o
            elif o is None and q > 2.5 and abs(t) < 15: d = t
            elif o is not None and q > 3.5 and abs(t) < 15 and abs(o) < 25: d = t
            if abs(d) < 1.0: d = 0
            note["turn"] = round(float(d), 1)
            if d: rgb, a = rotate(rgb, a, d)
    x0, y0, x1, y1 = bbox(a > 0.5); p = 2; x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(a.shape[1], x1 + p), min(a.shape[0], y1 + p)
    c = tone(rgb[y0:y1, x0:x1], a[y0:y1, x0:x1]).astype(np.float32); al = a[y0:y1, x0:x1]; hh, ww = al.shape; k = SIZE * FILL / max(hh, ww); note["scale"] = round(k, 2)
    nw, nh = max(1, round(ww * k)), max(1, round(hh * k)); it = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    pm = cv2.resize(c * al[..., None], (nw, nh), interpolation=it); al = np.clip(cv2.resize(al, (nw, nh), interpolation=it), 0, 1)[..., None]
    if k < 1: bl = cv2.GaussianBlur(pm, (0, 0), 1.0); pm = pm + 0.35 * (pm - bl) * (al > .98)
    o = np.full((SIZE, SIZE, 3), 255, np.float32); X, Y = (SIZE - nw) // 2, (SIZE - nh) // 2; o[Y:Y + nh, X:X + nw] = pm + 255 * (1 - al); return np.clip(o, 0, 255).astype(np.uint8)
def variants(a, b, hand=False):
    """two soft outlines -> the outlines worth trying: where they agree one, else each, both together, and the hull
    (which gives back a bite the cutters took out of a flat pack; only the photo's own pixels, and judged like the others)"""
    ma, mb = a > .5, b > .5; both = (ma & mb).sum(); iou = both / max(1, (ma | mb).sum())
    if iou > .965: return [("AB", (a + b) / 2)], float(iou)
    V = [("A", a), ("B", b)]
    if both > .25 * min(ma.sum(), mb.sum()): V.append(("U", np.maximum(a, b)))
    m = V[-1][1] > .5
    if m.any() and not hand:
        m = fill(main_part(m)); H = hull_of(m.astype(np.float32)); hm = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(hm, H.astype(np.int32), 1)
        if .8 < m.sum() / max(1, hm.sum()) < .975: V.append(("H", hm.astype(np.float32)))
    return V, float(iou)
