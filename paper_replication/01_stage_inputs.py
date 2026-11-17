"""Step 1 - stage the paper's input data for the current VISIR-2 code.

  * CRC-tests the three forcing zips (current, wave, wind) and extracts them to
    __data/envFields/<field>/<YYYYMM01>/<daily file>.nc  (~41 GB, ~13 min).
    Files that already exist are left alone; nothing is overwritten.
  * Symlinks the EMODnet bathymetry from data/ into __data/bathymetry/.
  * Does NOT copy the shipped graph products: they are incompatible with the
    current code (projection origin lon_0 = 0 vs lon_0 = lonMin) and are
    rebuilt in step 3 instead.

data/ is only read.
Run:  python paper_replication/01_stage_inputs.py [--skip-crc]
"""
import os, sys, time, zipfile
from common import REPO, INDATA

skip_crc = "--skip-crc" in sys.argv
env_dir = REPO + "__data/envFields/"
for field in ["current", "wave", "wind"]:
    z = zipfile.ZipFile(INDATA + f"__data/envFields/{field}.zip")
    members = [m for m in z.infolist()
               if "__MACOSX" not in m.filename and not os.path.basename(m.filename).startswith("._")]
    if not skip_crc:
        t = time.time(); bad = z.testzip()
        print(f"{field}: CRC test {'OK' if bad is None else 'FAILED at ' + bad} ({time.time()-t:.0f} s)", flush=True)
        if bad is not None:
            sys.exit(1)
    todo = [m for m in members if not m.is_dir() and not os.path.exists(env_dir + m.filename)]
    t = time.time()
    for m in todo:
        z.extract(m, env_dir)
    n_nc = sum(m.filename.endswith(".nc") for m in members)
    print(f"{field}: {n_nc} netCDF files in archive, {len(todo)} extracted now ({time.time()-t:.0f} s)", flush=True)

bathy = "MED_BS_EMODNET2020_s27.4n48.5w-9.e45.nc"
src, dst = INDATA + "__data/bathymetry/" + bathy, REPO + "__data/bathymetry/" + bathy
if not os.path.exists(dst):
    os.symlink(src, dst)
print("bathymetry:", dst, "->", os.path.realpath(dst))
