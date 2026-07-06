"""P3 single-cell: segment nuclei (DAPI, Otsu + watershed), crop up to K cells per field at
96x96 across the 3 channels, per-channel normalize, and cache to data/cells_96.npz.
Preallocates the output array to avoid a memory spike.

Run: .venv/Scripts/python.exe src/segment_cells.py            (all fields)
     .venv/Scripts/python.exe src/segment_cells.py --max-fields 8   (smoke)
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, tifffile
from skimage.filters import threshold_otsu, gaussian
from skimage.morphology import remove_small_objects
from skimage.measure import regionprops
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
META, IMAGES = REPO/"data"/"metadata", REPO/"data"/"images"
CROP, HALF = 96, 48

def nuclei_centroids(dapi):
    sm = gaussian(dapi.astype("float32"), sigma=2)
    th = sm > threshold_otsu(sm)
    th = remove_small_objects(th, 64)
    if th.sum() == 0:
        return []
    dist = ndi.distance_transform_edt(th)
    coords = peak_local_max(dist, min_distance=12, labels=th)
    markers = np.zeros(dist.shape, int)
    for i, (r, c) in enumerate(coords, 1):
        markers[r, c] = i
    lbl = watershed(-dist, markers, mask=th)
    return [p.centroid for p in regionprops(lbl) if p.area > 60]

def norm_crop(crop):
    x = crop.astype("float32")
    for c in range(3):
        lo, hi = np.percentile(x[..., c], (1, 99))
        x[..., c] = np.clip((x[..., c]-lo)/(hi-lo+1e-6), 0, 1)
    return np.transpose(x, (2, 0, 1)).astype("float16")   # 3 x 96 x 96

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-per-field", type=int, default=20)
    ap.add_argument("--max-fields", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(REPO/"data"/"cells_96.npz"))
    a = ap.parse_args()
    rng = np.random.default_rng(42)

    img = pd.read_csv(META/"BBBC021_v1_image.csv")
    moa = pd.read_csv(META/"BBBC021_v1_moa.csv")
    lab = img.merge(moa, left_on=["Image_Metadata_Compound", "Image_Metadata_Concentration"],
                    right_on=["compound", "concentration"], how="inner")
    lab = lab[lab.moa != "DMSO"].reset_index(drop=True)
    if a.max_fields:
        lab = lab.iloc[:a.max_fields]
    classes = sorted(lab.moa.unique()); l2i = {c: i for i, c in enumerate(classes)}
    index = {p.name: p for p in IMAGES.rglob("*.tif")}

    K, nf = a.cells_per_field, len(lab)
    X = np.zeros((nf*K, 3, CROP, CROP), dtype="float16")
    y = np.zeros(nf*K, dtype="int64")
    comp = np.empty(nf*K, dtype=object); conc = np.zeros(nf*K, dtype="float32")
    m = 0
    for fi, (_, r) in enumerate(lab.iterrows()):
        try:
            fs = [index[r[f"Image_FileName_{c}"]] for c in ["DAPI", "Tubulin", "Actin"]]
        except KeyError:
            continue
        field = np.stack([tifffile.imread(f) for f in fs], -1)          # H x W x 3
        cents = nuclei_centroids(field[..., 0])
        if len(cents) > K:
            cents = [cents[i] for i in rng.choice(len(cents), K, replace=False)]
        padded = np.pad(field, ((HALF, HALF), (HALF, HALF), (0, 0)), mode="reflect")
        for (cy, cx) in cents:
            cy, cx = int(cy)+HALF, int(cx)+HALF
            crop = padded[cy-HALF:cy+HALF, cx-HALF:cx+HALF]
            if crop.shape[:2] != (CROP, CROP):
                continue
            X[m] = norm_crop(crop); y[m] = l2i[r.moa]
            comp[m] = r.compound; conc[m] = r.concentration; m += 1
        if (fi+1) % 200 == 0:
            print(f"  {fi+1}/{nf} fields, {m} cells", flush=True)

    X, y, comp, conc = X[:m], y[:m], comp[:m], conc[:m]
    np.savez(a.out, X=X, y=y, compound=comp.astype(str), concentration=conc,
             classes=np.array(classes))
    print(f"saved {a.out}  cells={m}  from {nf} fields  ({m/max(nf,1):.0f}/field)")

if __name__ == "__main__":
    main()
