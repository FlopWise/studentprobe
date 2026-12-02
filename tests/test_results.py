"""results/main_table.json must match the D19 summary and the values printed in paper Table 4."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_results import SRC, parse  # noqa: E402

# paper Table 4 as printed: key -> (speedup, predicted, LPIPS)
PAPER = {
    "wan22_4s": (2.69, 2.67, 0.414),
    "anyflow": (3.45, 3.46, 0.256),
    "rcm": (3.36, 3.33, 0.288),
    "rcm14": (2.52, 2.50, 0.260),
}


def load():
    return json.loads((ROOT / "results" / "main_table.json").read_text(encoding="utf-8"))


def test_json_matches_summary():
    summary = parse(SRC.read_text(encoding="utf-8"))
    assert load()["rows"] == summary


def test_json_matches_paper_table4():
    rows = {r["key"]: r for r in load()["rows"]}
    assert set(rows) == set(PAPER)
    for key, (speed, pred, lp) in PAPER.items():
        r = rows[key]
        assert abs(round(r["speedup"], 2) - speed) < 0.011, key
        assert abs(r["predicted"] - pred) <= 0.0051, key   # 3.325 is printed as 3.33
        assert abs(r["lpips"] - lp) < 0.0005, key


def test_probe_predicts_within_one_percent():
    assert max(r["prediction_error_pct"] for r in load()["rows"]) <= 1.0
