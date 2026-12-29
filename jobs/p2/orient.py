# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.6.0", "torchvision==0.21.0", "transformers==4.51.3", "numpy", "opencv-python-headless", "huggingface_hub<1", "pillow", "sentencepiece", "protobuf"]
# ///
"""Dec 29 (Worker P2): which published photos are sideways or upside down? SigLIP2 (Apache-2.0) reads every photo at four turns; a
small head learns 'how far is this turned' from the photos themselves (nearly all are upright) and judges only photos it was not
trained on (5 folds, 2 rounds: the ones it calls turned are left out of round 2). Prints its accuracy on known turns. -> p2/orient_<tag>.csv, p2/feat_<tag>.npz"""
import argparse, concurrent.futures as cf, csv, io, os, tarfile, time, numpy as np, cv2, torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel
P = argparse.ArgumentParser(); P.add_argument("--files", required=True); P.add_argument("--tag", required=True); P.add_argument("--repo", default="DrNimbus/cff-photo-ai"); P.add_argument("--model", default="google/siglip2-base-patch16-384"); A = P.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"]); D = "cuda"; T0 = time.time(); M = AutoModel.from_pretrained(A.model, torch_dtype=torch.float16).vision_model.to(D).eval(); S = 384
def dec(b): return cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 1), (S, S), interpolation=cv2.INTER_AREA)[..., ::-1]
names, X, Pl = [], [], []
@torch.no_grad()
def feats(B):
    x = torch.from_numpy(np.stack(B)).to(D).permute(0, 3, 1, 2).half() / 127.5 - 1; F, Q = [], []
    for k in range(4):
        o = M(torch.rot90(x, k, (2, 3))); h = o.last_hidden_state; n = int(h.shape[1] ** .5); g = torch.nn.functional.adaptive_avg_pool2d(h.permute(0, 2, 1).reshape(len(B), -1, n, n).float(), 3).flatten(1)
        F.append(torch.cat([o.pooler_output.float(), g], 1).half()); Q.append(o.pooler_output.half() if k == 0 else None)
    return torch.stack(F, 1).cpu(), Q[0].cpu()
with cf.ThreadPoolExecutor(8) as ex:
    for f in A.files.split(","):
        T = tarfile.open(hf_hub_download(A.repo, f"p2/{f}.tar", repo_type="dataset", token=os.environ["HF_TOKEN"])); N = T.getnames()
        for j in range(0, len(N), 64):
            B = list(ex.map(dec, [T.extractfile(n).read() for n in N[j:j + 64]])); a, b = feats(B); X.append(a); Pl.append(b); names += [n[:-5] for n in N[j:j + 64]]
        print(f, len(names), f"{time.time() - T0:.0f}s", flush=True)
X = torch.cat(X); Pl = torch.cat(Pl); n = len(names); fold = torch.arange(n)[torch.randperm(n, generator=torch.Generator().manual_seed(1))] % 5; keep = torch.ones(n, dtype=torch.bool); mu = X[:, 0].float().mean(0).to(D); sd = X[:, 0].float().std(0).to(D) + 1e-3
for rnd in range(2):
    out = torch.zeros(n, 4, 4)
    for v in range(5):
        tr = torch.where((fold != v) & keep)[0]; te = torch.where(fold == v)[0]; torch.manual_seed(v); H = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(X.shape[2], 384), torch.nn.GELU(), torch.nn.Dropout(.3), torch.nn.Linear(384, 4)).to(D); opt = torch.optim.AdamW(H.parameters(), 1e-3, weight_decay=.05); E = 8; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=E * (len(tr) * 4 // 512 + 1))
        for e in range(E):
            p = torch.randperm(len(tr) * 4)
            for j in range(0, len(p), 512):
                q = p[j:j + 512]; i, k = tr[q // 4], q % 4; loss = torch.nn.functional.cross_entropy(H((X[i, k].to(D).float() - mu) / sd), k.to(D), label_smoothing=.05); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        H.eval()
        with torch.no_grad():
            for j in range(0, len(te), 512): out[te[j:j + 512]] = torch.stack([H((X[te[j:j + 512], k].to(D).float() - mu) / sd).float() for k in range(4)], 1).cpu()
    lp = out.log_softmax(2); joint = torch.stack([sum(lp[:, k, (k + t) % 4] for k in range(4)) for t in range(4)], 1); pr = joint.softmax(1)   # t = quarter turns (counter-clockwise) the photo already has
    acc = [(lp[keep][:, k].argmax(1) == k).float().mean().item() for k in range(4)]; t = joint.argmax(1); print("round", rnd, "single-view accuracy on known turns", [round(a, 4) for a in acc], "called turned", (t > 0).sum().item(), torch.bincount(t, minlength=4).tolist(), f"{time.time() - T0:.0f}s", flush=True); keep = (t == 0) & (joint[:, 0] - joint[:, 1:].max(1)[0] > 2)
b = io.StringIO(); w = csv.writer(b); w.writerow(["c", "turned_ccw", "margin"]); s = joint.sort(1, descending=True)[0]
for i in range(n): w.writerow([names[i], int(t[i]) * 90, round(float(s[i, 0] - s[i, 1]) if t[i] == 0 else -float(joint[i, t[i]] - joint[i, 0]), 2)])
api.upload_file(path_or_fileobj=b.getvalue().encode(), path_in_repo=f"p2/orient_{A.tag}.csv", repo_id=A.repo, repo_type="dataset"); np.savez("/tmp/f.npz", c=np.array(names), f=Pl.numpy()); api.upload_file(path_or_fileobj="/tmp/f.npz", path_in_repo=f"p2/feat_{A.tag}.npz", repo_id=A.repo, repo_type="dataset")
for i in torch.where(t > 0)[0].tolist()[:400]: print("T", names[i], int(t[i]) * 90, round(float(joint[i, t[i]] - joint[i, 0]), 1))
print("ALL DONE", f"{(time.time() - T0) / 60:.1f} min", flush=True)
