#!/usr/bin/env python3
"""Write results/main_table.json (paper Table 4) from the D19 summary.

Source: results/summaries/d19_recipe.md. Each student section has a `recipe` row (speed, LPIPS with 95% CI) and a
`D19a` line (predicted and measured speedup). Nothing is typed in by hand; tests/test_results.py checks the output
against the summary and the paper's printed values.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "summaries" / "d19_recipe.md"
OUT = ROOT / "results" / "main_table.json"
NAMES = {"wan22_4s": "Wan2.2 A14B", "anyflow": "AnyFlow", "rcm": "rCM", "rcm14": "rCM-14B (held out)"}


def parse(text: str) -> list[dict]:
    rows, section = [], None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^## (\S+)\s*$", line)
        if m:
            section = m.group(1)
            continue
        if section and line.startswith("| recipe |"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            lp = re.match(r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]", cells[4])
            pred_line = next(l for l in lines[i:i + 40] if l.startswith("- D19a"))
            pm = re.search(r"predicted ([\d.]+)×, measured ([\d.]+)×, error ([\d.]+)%", pred_line)
            rows.append({
                "student": NAMES[section], "key": section, "n": int(cells[1]),
                "speedup": float(cells[2]), "predicted": float(pm.group(1)), "prediction_error_pct": float(pm.group(3)),
                "lpips": float(lp.group(1)), "lpips_ci95": [float(lp.group(2)), float(lp.group(3))],
            })
    return rows


def main() -> None:
    rows = parse(SRC.read_text(encoding="utf-8"))
    assert len(rows) == 4, f"expected four students, found {len(rows)}"
    out = {
        "source": "results/summaries/d19_recipe.md",
        "table": "Paper Table 4: two calls + lightweight decoder + block-wise compilation, PRO6000 BW, 66 held-out videos",
        "speedup_unit": "x end-to-end over the released student",
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT.relative_to(ROOT), len(rows), "rows")


if __name__ == "__main__":
    main()
