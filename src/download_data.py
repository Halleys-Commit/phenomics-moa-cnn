"""Download all 55 BBBC021 plate ZIPs, extract each, then delete the ZIP to cap disk use.
Resumable: skips any plate whose extracted folder already exists.
Run:  .venv/Scripts/python.exe src/download_data.py
"""
import time, zipfile, urllib.request
from pathlib import Path

REPO   = Path(__file__).resolve().parents[1]
IMAGES = REPO / "data" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)
BASE   = "https://data.broadinstitute.org/bbbc/BBBC021"

WEEKS = {
    "Week1":  [22123, 22141, 22161, 22361, 22381, 22401],
    "Week2":  [24121, 24141, 24161, 24361, 24381, 24401],
    "Week3":  [25421, 25441, 25461, 25681, 25701, 25721],
    "Week4":  [27481, 27521, 27542, 27801, 27821, 27861],
    "Week5":  [28901, 28921, 28961, 29301, 29321, 29341],
    "Week6":  [31641, 31661, 31681, 32061, 32121, 32161],
    "Week7":  [34341, 34381, 34641, 34661, 34681],
    "Week8":  [38203, 38221, 38241, 38341, 38342],
    "Week9":  [39206, 39221, 39222, 39282, 39283, 39301],
    "Week10": [40111, 40115, 40119],
}
PLATES = [f"{w}_{pid}" for w, ids in WEEKS.items() for pid in ids]
print(f"{len(PLATES)} plates to ensure")

def download(url, dest):
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)

done = 0
for i, plate in enumerate(PLATES, 1):
    outdir = IMAGES / plate
    zpath  = IMAGES / f"{plate}.zip"
    if outdir.exists() and any(outdir.rglob("*.tif")):
        if zpath.exists():
            zpath.unlink()           # clean leftover zip
        print(f"[{i}/{len(PLATES)}] have {plate}")
        done += 1
        continue
    url = f"{BASE}/BBBC021_v1_images_{plate}.zip"
    t0 = time.time()
    print(f"[{i}/{len(PLATES)}] downloading {plate} ...", flush=True)
    try:
        download(url, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(outdir)
        zpath.unlink()               # delete zip after successful extract
        done += 1
        print(f"    ok ({time.time()-t0:.0f}s), zip removed", flush=True)
    except Exception as e:
        print(f"    FAILED {plate}: {e}", flush=True)
        if zpath.exists():
            zpath.unlink()

print(f"DONE: {done}/{len(PLATES)} plates present")
