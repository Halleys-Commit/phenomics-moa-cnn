"""Corrected M2: one FIXED network embeds every treatment into a common, leakage-free space,
then not-same-compound (NSC) nearest-neighbor. Uses a frozen ImageNet-pretrained ResNet-50
(never saw BBBC021 labels), so all embeddings are comparable and the evaluation is honest.

Run: .venv/Scripts/python.exe src/embed_features.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision

REPO = Path(__file__).resolve().parents[1]
RES  = REPO/"results"; RES.mkdir(exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")[:, None, None]
STD  = np.array([0.229, 0.224, 0.225], dtype="float32")[:, None, None]

class DS(Dataset):
    def __init__(self, X): self.X = X
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return torch.from_numpy((self.X[i].astype("float32") - MEAN) / STD)

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(REPO/"data"/"cache_224.npz", allow_pickle=True)
    X, y = d["X"], d["y"].astype(int)
    comp, conc, classes = d["compound"], d["concentration"], list(d["classes"])
    n = len(classes)

    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Identity(); model.eval().to(dev)          # frozen feature extractor
    feats = []
    with torch.no_grad():
        for xb in DataLoader(DS(X), batch_size=32, shuffle=False, num_workers=0):
            feats.append(model(xb.to(dev)).cpu().numpy())
    E = np.concatenate(feats); E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    print("embedded", E.shape, flush=True)

    df = pd.DataFrame({"compound": comp, "conc": conc, "label": y})
    prof, pcomp, plabel = [], [], []
    for (cp, cc), g in df.groupby(["compound", "conc"]):
        v = E[g.index.values].mean(0); v = v / (np.linalg.norm(v) + 1e-8)
        prof.append(v); pcomp.append(cp); plabel.append(int(g.label.iloc[0]))
    prof, pcomp, plabel = np.stack(prof), np.array(pcomp), np.array(plabel)

    sim = prof @ prof.T
    conf = np.zeros((n, n), int); correct = 0
    for i in range(len(prof)):
        m = pcomp != pcomp[i]
        j = np.where(m)[0][np.argmax(sim[i, m])]
        correct += int(plabel[j] == plabel[i]); conf[plabel[i], plabel[j]] += 1
    nsc = correct / len(prof)
    np.save(RES/"confusion_m2frozen.npy", conf)
    (RES/"results_m2frozen.json").write_text(json.dumps(
        {"rung": "M2_frozen_imagenet_NSC_NN", "NSC_treatment_accuracy": float(nsc),
         "n_treatments": int(len(prof)), "classes": classes}, indent=2))
    print(f"\nM2 (frozen ImageNet features) NSC: {nsc:.3f}   (E2 softmax = 0.903)")

if __name__ == "__main__":
    main()
