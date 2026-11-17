"""Shared paths and settings for replicating the VISIR-2 (GMD 2024) paper checks.

Every script in this folder imports this module. Paths are derived from the
location of this file, so the folder must sit directly inside the VISIR-2 repo:
    <repo>/paper_replication/common.py
Override with the environment variable VISIR_REPO if needed.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.environ.get("VISIR_REPO", os.path.join(HERE, os.pardir))) + "/"

# Paper data as unpacked from Zenodo 10674079 (inputs) and 10674082 (route products)
INDATA = REPO + "data/indata/VISIR2_indata/VISIR2_indata/"
INTERMEDIATE = REPO + "data/intermediate/VISIR2_intermediate/VISIR2_intermediate/_d_Tracce/"

NAMELIST = REPO + "__namelist/"
PRODUCT = REPO + "__product/"

# Where analysis outputs (tables, parquet, figures) and run logs are written
WORK = os.path.join(HERE, "work") + "/"
OUT = os.environ.get("REPLICATION_OUT", os.path.join(HERE, "outputs")) + "/"

GRAPH = {"ferry": "Tyrrhenian_nu04_inv012_T06", "sailboat": "Aegean_nu05_inv015_T06"}

# Re-run sample (all departures at 03:00 UTC)
MONTHLY = [f"2022-{m:02d}-15" for m in range(1, 13)]
FIG11A = "2022-01-09"
FIG13A = "2022-08-24"
NON_FIFO = ["2022-02-09", "2022-06-04", "2022-07-18", "2022-07-21", "2022-10-07"]
SAMPLE = {
    "ferry": sorted(MONTHLY + [FIG11A]),
    "sailboat": sorted(MONTHLY + [FIG13A] + NON_FIFO),
}
# Campi windows are prepared for the union of both lists, in both domains
CAMPI_DATES = sorted(set(SAMPLE["ferry"]) | set(SAMPLE["sailboat"]))
CAMPI_NDAYS = {"ferry": 2, "sailboat": 4}

# Sailboat jobs actually run (runtime trim): every second month for all 8
# configurations, plus each special case in its own configuration only.
SAILBOAT_MONTHS_RUN = ["2022-01-15", "2022-03-15", "2022-05-15", "2022-07-15", "2022-09-15", "2022-11-15"]
SAILBOAT_SPECIAL = {("aegean_cuwi", "2022-08-24"), ("aegean_wi", "2022-02-09"), ("aegean_wi", "2022-07-21"),
                    ("aegean_wile", "2022-06-04"), ("aegean_wile", "2022-07-18"), ("aegean_wile", "2022-10-07")}

for d in (WORK, OUT):
    os.makedirs(d, exist_ok=True)
