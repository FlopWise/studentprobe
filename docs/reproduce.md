# Reproduction matrix (draft, not yet verified)

One row per table or figure in the paper. Empty cells are work still to do; nothing here has been run from a clean clone yet.

| Paper item | Row or curve | Summary file (results/summaries/) | Code that produces it | Config | Expected value | Hardware | Status |
|---|---|---|---|---|---|---|---|
| Table 3 (skip vs FBCache, TeaCache) | StudentProbe / FBCache / TeaCache per student | _to fill_ | _to fill_ | _to fill_ | LPIPS and Δ aesthetics from the paper | _to fill_ | gap |
| Table 4 (guided baseline) | per student speedup, predicted speedup, LPIPS | `d19_recipe.md` (recipe rows and D19a lines) | `scripts/make_results.py` → `results/main_table.json`; checked by `tests/test_results.py` | `configs/` not yet written | 2.69×, 3.45×, 3.36×, 2.52× (predicted 2.67, 3.46, 3.33, 2.50); LPIPS .414, .256, .288, .260 | PRO6000 BW | results and checks pass on CPU; rerun from the released weights not yet done |
| Fig. 4 (skip cost, FBCache signal) | per call cost | _to fill_ | `gmsa/analysis/quality_table.py` (check) | _to fill_ | values in the figure | _to fill_ | gap |
| D19 recipe (held-out runs, wan22_4s) | recipe, recipe_int8, fis3_stack, grid2 | `d19_recipe.md` | `gmsa/analysis/d19_recipe.py` | _to fill_ | table in `d19_recipe.md` | PRO6000 BW | summary present |

Levels (from the reproduction guide): L0 read the summaries and configs; L1 run the tests and a tiny smoke run on CPU; L2 download the released weights and rerun evaluation; L3 train from scratch (not offered).
