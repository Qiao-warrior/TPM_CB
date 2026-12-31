import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERRORS = ROOT / "validation/reference_errors.csv"

def test_reference_validation_errors():
    rows = list(csv.DictReader(open(ERRORS)))
    assert len(rows) == 14
    assert max(float(r["surface_max_K"]) for r in rows) < 1e-9
    assert max(float(r["subsurface_max_K"]) for r in rows) < 1e-4
    assert max(float(r["time_max_s"]) for r in rows) < 1e-8
