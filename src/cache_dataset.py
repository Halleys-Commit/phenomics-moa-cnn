"""Preprocess every labeled (non-DMSO) field to a 224x224x3 float16 tensor once, cached to
data/cache_224.npz, so training doesn't re-decode full TIFFs each epoch.
Run after the plates are downloaded:  .venv/Scripts/python.exe src/cache_dataset.py
"""
import numpy as np, pandas as pd, tifffile, torch
import torch.nn.functional as F
from pathlib import Path

REPO   = Path(__file__).resolve().parents[1]
META, IMAGES = REPO/"data"/"metadata", REPO/"data"/"images"
OUT    = REPO/"data"/"cache_224.npz"
SIZE   = 224

def preprocess(field):
    x = field.astype("float32")
    for c in range(3):
        lo, hi = np.percentile(x[..., c], (1, 99))
        x[..., c] = np.clip((x[..., c]-lo)/(hi-lo+1e-6), 0, 1)
    t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return t.squeeze(0).numpy().astype("float16")

def main():
    img = pd.read_csv(META/"BBBC021_v1_image.csv")
    moa = pd.read_csv(META/"BBBC021_v1_moa.csv")
    lab = img.merge(moa, left_on=["Image_Metadata_Compound", "Image_Metadata_Concentration"],
                    right_on=["compound", "concentration"], how="inner")
    lab = lab[lab.moa != "DMSO"].reset_index(drop=True)
    classes = sorted(lab.moa.unique()); l2i = {c: i for i, c in enumerate(classes)}

    print("indexing TIFFs on disk ...", flush=True)
    index = {p.name: p for p in IMAGES.rglob("*.tif")}
    print("  indexed", len(index), "tif files", flush=True)

    X, y, comp, conc, moas = [], [], [], [], []
    kept = skipped = 0
    for _, r in lab.iterrows():
        try:
            fs = [index[r[f"Image_FileName_{c}"]] for c in ["DAPI", "Tubulin", "Actin"]]
        except KeyError:
            skipped += 1; continue
        field = np.stack([tifffile.imread(f) for f in fs], -1)
        X.append(preprocess(field)); y.append(l2i[r.moa])
        comp.append(r.compound); conc.append(r.concentration); moas.append(r.moa)
        kept += 1
        if kept % 200 == 0:
            print("  cached", kept, flush=True)

    X = np.stack(X)
    np.savez(OUT, X=X, y=np.array(y), compound=np.array(comp),
             concentration=np.array(conc, dtype="float32"), moa=np.array(moas),
             classes=np.array(classes))
    print(f"saved {OUT}  X={X.shape}  kept={kept}  skipped(missing files)={skipped}")

if __name__ == "__main__":
    main()
