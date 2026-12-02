# D9: held-out scale, rCM Wan2.1-14B (rcm14)

## System (D9a-d)
- D9a, D9c: pending (latency probe)
- D9b: pending (compiled / compiled_int8dq timing)

| run | predicted e2e× | measured e2e× | error |
|---|---|---|---|
| pending | | | |
- D9d: pending

| timing run | e2e (s) | std | DiT (s) | VAE (s) | text (s) | peak GB | n |
|---|---|---|---|---|---|---|---|
| base | pending | | | | | | |
| compiled | pending | | | | | | |
| compiled_int8dq | pending | | | | | | |
| reuse_013 | pending | | | | | | |
| grid_drop2 | pending | | | | | | |
| sparse_d0.2_w1 | pending | | | | | | |

## Step axis (D9e-h)
- tuning skip cost (LPIPS→own, 8 prompts): k1 0.395, k2 0.212, k3 0.487 (rCM-1.3B: k1 0.404, k2 0.311, k3 0.586)
- D9e (cheapest call 2, costliest call 3): cheapest 2, costliest 3 → **holds**
- D9f, D9g: pending (held-out runs)
- FBCache (D7 rule): tau* 0.9984, simulated mean skips 1.00, skipped calls {3: 8}; mean indicator per call 1: 1.142, 2: 1.047, 3: 0.9433 (rCM-1.3B: 1.262, 1.198, 1.092)
- D9h (tuned FBCache skips call 3 in ≥ 5/8 tuning videos): 8/8 → **holds**

## Sparse attention vs one call fewer (D9i)
- D9i (sparse − grid_drop2 LPIPS→own CI > 0): LPIPS sparse 0.337, drop 0.161, paired +0.176 [+0.167, +0.185] (rCM-1.3B held-out +0.118 [0.109, 0.126]); speedups pending → **holds**
