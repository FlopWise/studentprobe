# D17 and D18: closing the gaps; compute allocation on students

One H100 NVL. fis = our reimplementation of FIS-DiT, residual reading.

## wan22_4s

- latency probe: text 0.2%, dit 83.0%, vae 15.4%, other 1.4%, attn_self 40.3%, attn_cross 0.7%, dit_rest 42.0%; e2e 22.40 s

| held-out run | n | speed× | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|
| p_3331 | 66 |  | +0.490 [+0.463, +0.517] | -0.061 [-0.143, +0.019] | +0.021 [+0.011, +0.032] | +0.069 [-0.229, +0.338] | -1.878 [-2.654, -1.179] | pending | pending | pending |
| p_1333 | 66 |  | +0.428 [+0.404, +0.451] | -0.143 [-0.254, -0.049] | -0.006 [-0.014, +0.002] | +0.336 [+0.123, +0.564] | -2.048 [-3.738, -0.718] | pending | pending | pending |
| p_1331 | 66 |  | +0.380 [+0.356, +0.403] | -0.034 [-0.113, +0.039] | +0.011 [+0.005, +0.018] | +0.158 [-0.040, +0.344] | -1.426 [-2.284, -0.727] | pending | pending | pending |
| tae | 66 |  | +0.036 [+0.030, +0.043] | -0.009 [-0.045, +0.026] | -0.004 [-0.006, -0.002] | -0.081 [-0.216, +0.050] | -0.062 [-0.131, -0.010] | pending | pending | pending |
| stack | 66 |  | +0.400 [+0.381, +0.421] | -0.041 [-0.138, +0.066] | -0.003 [-0.008, +0.001] | -0.148 [-0.464, +0.140] | +0.230 [-0.068, +0.516] | pending | pending | pending |
| plan20_stack | 66 |  | +0.507 [+0.482, +0.532] | -0.065 [-0.170, +0.044] | +0.019 [+0.009, +0.031] | -0.006 [-0.392, +0.350] | -2.318 [-3.314, -1.432] | pending | pending | pending |
| p_5551 | 66 |  | +0.526 [+0.501, +0.552] | -0.076 [-0.175, +0.018] | +0.028 [+0.016, +0.042] | +0.000 [-0.337, +0.311] | -2.938 [-4.167, -1.908] | pending | pending | pending |
| grid2_075 | 66 |  | +0.457 [+0.435, +0.481] | -0.132 [-0.238, -0.033] | -0.014 [-0.020, -0.009] | +1.087 [+0.644, +1.543] | -0.532 [-1.135, -0.030] | pending | pending | pending |
| grid2_05 | 66 |  | +0.403 [+0.382, +0.424] | +0.018 [-0.066, +0.104] | +0.000 [-0.003, +0.003] | +0.574 [+0.274, +0.920] | -0.579 [-1.055, -0.175] | pending | pending | pending |
| grid2_025 | 66 |  | +0.447 [+0.427, +0.469] | -0.175 [-0.262, -0.088] | -0.003 [-0.008, +0.003] | +0.602 [+0.278, +0.920] | -0.378 [-0.986, +0.153] | pending | pending | pending |
| p_1001 | 66 |  | +0.432 [+0.411, +0.453] | -0.187 [-0.280, -0.094] | +0.001 [-0.004, +0.006] | +0.383 [+0.061, +0.715] | -0.540 [-1.187, +0.020] | pending | pending | pending |
| p_3501 | 66 |  | +0.505 [+0.479, +0.530] | -0.070 [-0.162, +0.026] | +0.020 [+0.010, +0.032] | -0.017 [-0.397, +0.318] | -2.289 [-3.307, -1.373] | pending | pending | pending |
- grid2 sweep, tuning LPIPS→own: grid2_075 0.485, grid2_05 0.440, grid2_025 0.501; chosen grid2_05
- D17a (n=3): pending
- D17a (n=5): pending
- D17b (fis n=3 − grid2 LPIPS→own CI > 0): +0.087 [+0.070, +0.103]; speeds pending → **holds**
- D17c: pending VBench
- D17d (grid2 lowers aesthetic or DINO): +0.018 [-0.066, +0.104], +0.000 [-0.003, +0.003] → **fails**
- D17g: pending
- D18b (dense first − dense last, LPIPS→own CI < 0): -0.062 [-0.082, -0.042] → **holds**
  - aesthetic, dense first − dense last (reported): -0.082 [-0.182, +0.004]
  - dino_consistency, dense first − dense last (reported): -0.027 [-0.036, -0.019]
- D18c (quadrature: median error ≤ 20%, Spearman ≥ 0.8, better than sum): median 27.3%, Spearman 0.94, sum's median 124.9% → **fails**
  - predicted/measured: p_3331 0.643/0.494, p_1333 0.533/0.484, p_5331 0.660/0.513, p_5511 0.626/0.497, p_1351 0.464/0.410, p_3551 0.673/0.497, p_5005 0.780/0.604, p_5035 0.774/0.632, p_5355 0.758/0.580, p_3035 0.759/0.616
  - budget 1.3×: p_1331, predicted 1.382× and LPIPS 0.442, LPIPS 0.380
  - budget 1.6×: p_1001, predicted 1.710× and LPIPS 0.499, LPIPS 0.432
  - budget 2.0×: p_3501, predicted 2.014× and LPIPS 0.665, LPIPS 0.505
- D18d-2 (planner at 1.6× drifts less than both, CI < 0): fis n=3 -0.058 [-0.074, -0.040]; grid2 +0.029 [+0.021, +0.038] → **fails**
- D18e: pending

## anyflow

- latency probe: text 0.5%, dit 60.5%, vae 35.3%, other 3.7%, attn_self 27.1%, attn_cross 0.5%, dit_rest 32.9%; e2e 6.73 s

| held-out run | n | speed× | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|
| p_3331 | 66 |  | +0.523 [+0.496, +0.550] | -0.224 [-0.314, -0.126] | -0.004 [-0.010, +0.002] | -0.059 [-0.402, +0.288] | -2.016 [-3.334, -0.843] | pending | pending | pending |
| p_1333 | 66 |  | +0.283 [+0.255, +0.311] | -0.220 [-0.294, -0.147] | -0.010 [-0.016, -0.004] | +0.168 [-0.201, +0.500] | -1.349 [-2.569, -0.197] | pending | pending | pending |
| tae | 66 |  | +0.028 [+0.023, +0.032] | -0.038 [-0.077, +0.001] | -0.002 [-0.003, -0.001] | -0.126 [-0.229, -0.023] | -0.078 [-0.168, -0.009] | pending | pending | pending |
| stack | 66 |  | +0.097 [+0.086, +0.109] | -0.046 [-0.106, +0.017] | -0.002 [-0.004, +0.000] | -0.168 [-0.393, +0.063] | -0.308 [-0.785, -0.034] | pending | pending | pending |
| plan20_stack | 66 |  | +0.583 [+0.555, +0.611] | -0.544 [-0.728, -0.379] | -0.038 [-0.050, -0.027] | -0.511 [-1.139, +0.085] | -0.873 [-1.796, -0.001] | pending | pending | pending |
| grid2 | 66 |  | +0.250 [+0.231, +0.268] | -0.088 [-0.134, -0.045] | -0.006 [-0.013, -0.002] | +0.100 [-0.178, +0.362] | -0.534 [-1.156, -0.166] | pending | pending | pending |
| p_1001 | 66 |  | +0.323 [+0.298, +0.348] | -0.329 [-0.415, -0.250] | -0.014 [-0.020, -0.009] | -0.166 [-0.723, +0.343] | -0.362 [-1.197, +0.166] | pending | pending | pending |
| p_3001 | 66 |  | +0.579 [+0.550, +0.606] | -0.596 [-0.785, -0.422] | -0.038 [-0.050, -0.027] | -0.548 [-1.249, +0.102] | -0.730 [-1.636, +0.097] | pending | pending | pending |
- D17g: pending
- D18b (dense first − dense last, LPIPS→own CI < 0): -0.240 [-0.272, -0.211] → **holds**
  - aesthetic, dense first − dense last (reported): +0.004 [-0.096, +0.101]
  - dino_consistency, dense first − dense last (reported): -0.007 [-0.013, -0.001]
- D18c (quadrature: median error ≤ 20%, Spearman ≥ 0.8, better than sum): median 11.6%, Spearman 0.85, sum's median 78.8% → **holds**
  - predicted/measured: p_3331 0.581/0.516, p_1333 0.362/0.342, p_5331 0.594/0.528, p_5511 0.582/0.522, p_1351 0.348/0.331, p_3551 0.608/0.534, p_5005 0.601/0.608, p_5035 0.615/0.554, p_5355 0.647/0.543, p_3035 0.603/0.539
  - budget 1.3×: p_1001, predicted 1.434× and LPIPS 0.253, LPIPS 0.323
  - budget 1.6×: p_3001, predicted 1.664× and LPIPS 0.546, LPIPS 0.579
- D18d-2 (planner at 1.6× drifts less than both, CI < 0): fis n=3 +0.056 [+0.046, +0.066]; grid2 +0.329 [+0.303, +0.353] → **fails**
- D18e: pending

## rcm

- latency probe: text 0.6%, dit 55.4%, vae 40.7%, other 3.2%, attn_self 32.2%, attn_cross 0.6%, dit_rest 22.7%; e2e 5.86 s

| held-out run | n | speed× | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|
| p_3331 | 66 |  | +0.711 [+0.688, +0.732] | -0.107 [-0.276, +0.066] | +0.028 [+0.013, +0.044] | +0.331 [-0.138, +0.779] | -4.694 [-6.872, -2.937] | pending | pending | pending |
| p_1333 | 66 |  | +0.503 [+0.473, +0.531] | -0.194 [-0.302, -0.083] | +0.015 [+0.001, +0.028] | +0.271 [-0.147, +0.691] | -4.806 [-7.014, -2.970] | pending | pending | pending |
| tae | 66 |  | +0.037 [+0.032, +0.042] | -0.047 [-0.081, -0.015] | -0.007 [-0.011, -0.004] | -0.062 [-0.221, +0.078] | -0.012 [-0.126, +0.115] | pending | pending | pending |
| grid2 | 66 |  | +0.255 [+0.232, +0.278] | +0.042 [-0.033, +0.115] | -0.002 [-0.010, +0.004] | +0.224 [+0.006, +0.458] | -0.218 [-0.601, +0.206] | pending | pending | pending |
| p_1001 | 66 |  | +0.428 [+0.409, +0.445] | -0.125 [-0.232, -0.022] | -0.008 [-0.020, +0.002] | +0.449 [+0.073, +0.866] | -1.571 [-3.047, -0.556] | pending | pending | pending |
| p_5001 | 66 |  | +0.723 [+0.706, +0.738] | -0.153 [-0.361, +0.065] | -0.000 [-0.016, +0.016] | +0.402 [-0.266, +1.074] | -5.048 [-7.254, -3.224] | pending | pending | pending |
- D18b (dense first − dense last, LPIPS→own CI < 0): -0.208 [-0.229, -0.188] → **holds**
  - aesthetic, dense first − dense last (reported): -0.087 [-0.198, +0.024]
  - dino_consistency, dense first − dense last (reported): -0.014 [-0.033, +0.005]
- D18c (quadrature: median error ≤ 20%, Spearman ≥ 0.8, better than sum): median 24.7%, Spearman 0.70, sum's median 114.5% → **fails**
  - predicted/measured: p_3331 0.873/0.695, p_1333 0.600/0.522, p_5331 0.896/0.724, p_5511 0.874/0.716, p_1351 0.626/0.523, p_3551 0.950/0.696, p_5005 0.866/0.716, p_5035 0.893/0.711, p_5355 0.975/0.723, p_3035 0.870/0.686
  - budget 1.3×: p_1001, predicted 1.384× and LPIPS 0.438, LPIPS 0.428
  - budget 1.6×: p_5001, predicted 1.618× and LPIPS 0.822, LPIPS 0.723
- D18d-2 (planner at 1.6× drifts less than both, CI < 0): fis n=3 +0.012 [+0.002, +0.022]; grid2 +0.467 [+0.446, +0.489] → **fails**

## D18a: per-video adaptivity headroom

- Wan2.2, among three two-call grids: fixed best 0.403, per-video oracle 0.392, gain 2.6%; wins [12, 52, 2] → **holds** (≤ 10%)

