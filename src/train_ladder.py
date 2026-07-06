"""Ladder rung M2: embedding + not-same-compound (NSC) nearest-neighbor.

Trains the same compound-grouped ResNet-50 per fold, but instead of only using the softmax head,
extracts the penultimate 2048-d embedding for each held-out (never-trained-on) treatment, then
classifies each treatment by its nearest OTHER-compound neighbor in embedding space (cosine).
Also saves all test embeddings to results/embeddings_baseline.npz so later rungs (metric learning,
plate normalization) don't need to retrain.

Run: .venv/Scripts/python.exe src/train_ladder.py --epochs 12 --splits 5
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
RES  = REPO/"results"; RES.mkdir(exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")[:, None, None]
STD  = np.array([0.229, 0.224, 0.225], dtype="float32")[:, None, None]

class DS(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = (self.X[i].astype("float32") - MEAN) / STD
        return torch.from_numpy(x), int(self.y[i])

def build_model(n, dev):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m.to(dev)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--batch",  type=int, default=16)
    ap.add_argument("--lr",     type=float, default=1e-4)
    ap.add_argument("--cache",  type=str, default=str(REPO/"data"/"cache_224.npz"))
    a = ap.parse_args()
    torch.manual_seed(42); np.random.seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.cache, allow_pickle=True)
    X, y = d["X"], d["y"].astype(int)
    comp, conc, classes = d["compound"], d["concentration"], list(d["classes"])
    n = len(classes)
    print(f"data X={X.shape} classes={n} compounds={len(set(comp))} device={dev}", flush=True)

    emb_all, cmp_all, cnc_all, lbl_all = [], [], [], []
    gkf = GroupKFold(n_splits=a.splits)
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=comp)):
        model = build_model(n, dev)
        opt, crit = optim.Adam(model.parameters(), lr=a.lr), nn.CrossEntropyLoss()
        dltr = DataLoader(DS(X[tr], y[tr]), batch_size=a.batch, shuffle=True, num_workers=0)
        t0 = time.time()
        for ep in range(a.epochs):
            model.train()
            for xb, yb in dltr:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        # extract penultimate embeddings for the held-out fold (fc -> Identity)
        head = model.fc; model.fc = nn.Identity(); model.eval()
        feats = []
        dlte = DataLoader(DS(X[te], y[te]), batch_size=a.batch, shuffle=False, num_workers=0)
        with torch.no_grad():
            for xb, _ in dlte:
                f = model(xb.to(dev)).cpu().numpy()
                feats.append(f)
        model.fc = head
        feats = np.concatenate(feats)
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        emb_all.append(feats); cmp_all.append(comp[te]); cnc_all.append(conc[te]); lbl_all.append(y[te])
        print(f"  fold{fold}: {len(te)} test imgs embedded ({time.time()-t0:.0f}s)", flush=True)

    E = np.concatenate(emb_all); C = np.concatenate(cmp_all)
    Cn = np.concatenate(cnc_all); L = np.concatenate(lbl_all)
    np.savez(RES/"embeddings_baseline.npz", E=E, compound=C, concentration=Cn, label=L,
             classes=np.array(classes))

    # aggregate to treatment-level profiles (mean embedding per compound x concentration)
    df = pd.DataFrame({"compound": C, "conc": Cn, "label": L})
    prof, pcomp, plabel = [], [], []
    for (cp, cc), g in df.groupby(["compound", "conc"]):
        idx = g.index.values
        v = E[idx].mean(0); v = v / (np.linalg.norm(v) + 1e-8)
        prof.append(v); pcomp.append(cp); plabel.append(int(g.label.iloc[0]))
    prof = np.stack(prof); pcomp = np.array(pcomp); plabel = np.array(plabel)

    # NSC nearest neighbor: classify each treatment by nearest OTHER-compound treatment
    sim = prof @ prof.T
    correct = 0
    for i in range(len(prof)):
        mask = pcomp != pcomp[i]
        j = np.where(mask)[0][np.argmax(sim[i, mask])]
        correct += int(plabel[j] == plabel[i])
    nsc = correct / len(prof)

    conf = np.zeros((n, n), int)
    for i in range(len(prof)):
        mask = pcomp != pcomp[i]
        j = np.where(mask)[0][np.argmax(sim[i, mask])]
        conf[plabel[i], plabel[j]] += 1
    np.save(RES/"confusion_m2.npy", conf)
    out = {"rung": "M2_embedding_NSC_NN", "classes": classes,
           "n_treatments": int(len(prof)), "NSC_treatment_accuracy": float(nsc),
           "config": vars(a)}
    (RES/"results_m2.json").write_text(json.dumps(out, indent=2))
    print(f"\nM2 NSC treatment accuracy: {nsc:.3f}  (baseline E2 softmax = 0.903)")
    print("saved results/results_m2.json + embeddings_baseline.npz")

if __name__ == "__main__":
    main()
