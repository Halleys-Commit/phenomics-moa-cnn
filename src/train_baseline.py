"""E2 baseline (PROTOCOL.md): pretrained ResNet-50, 12-way softmax, compound-grouped
cross-validation, evaluated the honest not-same-compound (NSC) way at treatment level.

Run (full):   .venv/Scripts/python.exe src/train_baseline.py --epochs 12 --splits 5
Run (smoke):  .venv/Scripts/python.exe src/train_baseline.py --epochs 1 --splits 2 --cache <path>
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
        x = (self.X[i].astype("float32") - MEAN) / STD    # ImageNet-normalize for the pretrained net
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
    ap.add_argument("--tag",    type=str, default="baseline")
    a = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.cache, allow_pickle=True)
    X, y = d["X"], d["y"].astype(int)
    comp, conc, classes = d["compound"], d["concentration"], list(d["classes"])
    n = len(classes)
    print(f"data X={X.shape} classes={n} compounds={len(set(comp))} device={dev}", flush=True)

    treat_rows, img_c, img_t, folds = [], 0, 0, []
    gkf = GroupKFold(n_splits=a.splits)
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=comp)):
        model = build_model(n, dev)
        opt, crit = optim.Adam(model.parameters(), lr=a.lr), nn.CrossEntropyLoss()
        dltr = DataLoader(DS(X[tr], y[tr]), batch_size=a.batch, shuffle=True, num_workers=0)
        t0 = time.time()
        for ep in range(a.epochs):
            model.train(); losses = []
            for xb, yb in dltr:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
                losses.append(loss.item())
            print(f"  fold{fold} ep{ep} loss {np.mean(losses):.3f}", flush=True)

        model.eval(); probs = []
        dlte = DataLoader(DS(X[te], y[te]), batch_size=a.batch, shuffle=False, num_workers=0)
        with torch.no_grad():
            for xb, _ in dlte:
                probs.append(torch.softmax(model(xb.to(dev)), 1).cpu().numpy())
        probs = np.concatenate(probs); preds = probs.argmax(1)
        img_c += int((preds == y[te]).sum()); img_t += len(te)

        # aggregate image predictions -> treatment (compound, concentration) profile
        df = pd.DataFrame({"compound": comp[te], "conc": conc[te], "true": y[te]})
        for k in range(n): df[f"p{k}"] = probs[:, k]
        agg = df.groupby(["compound", "conc"]).agg(
            {**{f"p{k}": "mean" for k in range(n)}, "true": "first"}).reset_index()
        pa = agg[[f"p{k}" for k in range(n)]].values.argmax(1)
        for j in range(len(agg)):
            treat_rows.append((agg.compound[j], float(agg.conc[j]), int(agg.true[j]), int(pa[j])))
        tacc = float((pa == agg["true"].values).mean())
        iacc = float((preds == y[te]).mean())
        folds.append({"fold": fold, "img_acc": iacc, "treat_acc": tacc, "n_test_treat": int(len(agg))})
        print(f"== fold{fold}: img_acc {iacc:.3f}  treat_acc {tacc:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    t_true = np.array([r[2] for r in treat_rows]); t_pred = np.array([r[3] for r in treat_rows])
    nsc = float((t_true == t_pred).mean())
    conf = np.zeros((n, n), int)
    for t, p in zip(t_true, t_pred): conf[t, p] += 1
    np.save(RES/f"confusion_{a.tag}.npy", conf)
    out = {"classes": classes, "n_treatments": len(treat_rows),
           "NSC_treatment_accuracy": nsc, "image_accuracy": img_c/img_t,
           "folds": folds, "config": vars(a)}
    (RES/f"results_{a.tag}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(treat_rows, columns=["compound", "concentration", "true_idx", "pred_idx"]) \
        .to_csv(RES/f"predictions_{a.tag}.csv", index=False)
    print(f"\nNSC treatment accuracy: {nsc:.3f} | image accuracy: {img_c/img_t:.3f}")
    print(f"saved results/results_{a.tag}.json")

if __name__ == "__main__":
    main()
