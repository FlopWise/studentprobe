# D19: two calls on the grid, the tiny decoder, compile

Generation and timing on one PRO6000 BW type. fis = our reimplementation of FIS-DiT, residual reading. rcm14 is the only model on which nothing of this kind was seen.

## wan22_4s

| held-out run | n | speed× | peak GB | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 66 | 2.686 | 81.6 | +0.414 [+0.392, +0.435] | -0.041 [-0.129, +0.039] | -0.002 [-0.005, +0.002] | +0.602 [+0.221, +1.055] | -0.679 [-1.198, -0.213] | -0.0045 [-0.0180, +0.0085] | +0.0015 [+0.0007, +0.0024] | +0.0070 [+0.0055, +0.0086] |
| recipe_int8 | 66 | 3.103 | 54.8 | +0.440 [+0.421, +0.459] | -0.068 [-0.141, +0.005] | -0.002 [-0.006, +0.002] | +0.445 [+0.103, +0.825] | -0.369 [-0.921, +0.117] | -0.0054 [-0.0188, +0.0088] | +0.0012 [+0.0004, +0.0020] | +0.0062 [+0.0047, +0.0078] |
| fis3_stack | 66 | 2.632 | 82.0 | +0.495 [+0.468, +0.522] | -0.097 [-0.177, -0.019] | +0.019 [+0.009, +0.030] | +0.130 [-0.201, +0.445] | -1.904 [-2.639, -1.243] | +0.0092 [-0.0038, +0.0229] | +0.0036 [+0.0026, +0.0046] | +0.0111 [+0.0086, +0.0135] |
| grid2 | 66 | 1.719 | 72.8 | +0.403 [+0.382, +0.425] | +0.007 [-0.067, +0.081] | +0.001 [-0.003, +0.004] | +0.636 [+0.298, +1.034] | -0.636 [-1.164, -0.182] | -0.0085 [-0.0215, +0.0044] | -0.0001 [-0.0008, +0.0007] | +0.0037 [+0.0025, +0.0049] |
| tae | 66 | 1.168 | 81.6 | +0.036 [+0.030, +0.043] | -0.018 [-0.057, +0.018] | -0.003 [-0.005, -0.002] | -0.014 [-0.158, +0.122] | -0.133 [-0.328, +0.009] | +0.0045 [+0.0019, +0.0068] | -0.0001 [-0.0007, +0.0005] | +0.0023 [+0.0017, +0.0030] |
- base: e2e 29.652 s, DiT 24.746 s, VAE 4.493 s, peak 72.8 GB
- base levels: aesthetic 6.616, dino_consistency 0.945, clip_t 25.179, motion 4.256, imaging_quality 0.689, motion_smoothness 0.989, temporal_flickering 0.977
- base re-timing: 29.639 s vs 29.652 s, 0.0% apart
- D19a (recipe within 15%): predicted 2.670×, measured 2.686×, error 0.6% → **holds**; within 5%: True
- D19b (recipe ≥ 2.5× e2e): 2.686× → **holds**
- D19c (recipe's LPIPS→own within 15% of the two-call grid's): 0.414 vs 0.403, 2.6% → **holds**
- D19d (recipe − two-call grid: at most one of five below 0): ['aesthetic', 'dino_consistency'] → **fails**
  - aesthetic: -0.049 [-0.089, -0.004]
  - dino_consistency: -0.002 [-0.004, -0.001]
  - imaging_quality: +0.0040 [+0.0003, +0.0074]
  - motion_smoothness: +0.0016 [+0.0010, +0.0023]
  - temporal_flickering: +0.0033 [+0.0024, +0.0042]
- D19e (fis3_stack − recipe, LPIPS→own CI > 0): +0.081 [+0.063, +0.098]; speeds fis3_stack 2.632×, recipe 2.686×, differ 2.1% → **holds**
- recipe − recipe_int8 (reported): LPIPS→own -0.026 [-0.035, -0.018]; aesthetic +0.026 [-0.024, +0.075]; DINO +0.000 [-0.003, +0.004]; motion -0.310 [-0.570, -0.063]

## anyflow

| held-out run | n | speed× | peak GB | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 66 | 3.451 | 30.5 | +0.256 [+0.237, +0.273] | -0.101 [-0.166, -0.039] | -0.007 [-0.012, -0.003] | -0.014 [-0.311, +0.261] | -0.616 [-1.319, -0.192] | +0.0034 [-0.0020, +0.0087] | +0.0003 [-0.0002, +0.0008] | +0.0030 [+0.0019, +0.0041] |
| grid2 | 66 | 1.468 | 17.9 | +0.250 [+0.231, +0.267] | -0.092 [-0.141, -0.043] | -0.006 [-0.013, -0.001] | +0.131 [-0.148, +0.411] | -0.544 [-1.200, -0.163] | +0.0013 [-0.0044, +0.0066] | -0.0001 [-0.0003, +0.0002] | +0.0010 [+0.0003, +0.0017] |
| tae | 66 | 1.446 | 30.5 | +0.028 [+0.023, +0.032] | -0.042 [-0.081, -0.002] | -0.002 [-0.003, -0.001] | -0.104 [-0.213, +0.008] | -0.082 [-0.185, -0.006] | +0.0030 [+0.0015, +0.0045] | -0.0001 [-0.0006, +0.0003] | +0.0016 [+0.0011, +0.0023] |
- base: e2e 8.895 s, DiT 5.624 s, VAE 2.899 s, peak 17.9 GB
- base levels: aesthetic 6.732, dino_consistency 0.968, clip_t 26.351, motion 2.864, imaging_quality 0.700, motion_smoothness 0.990, temporal_flickering 0.982
- base re-timing: 8.846 s vs 8.895 s, 0.6% apart
- D19a (recipe within 15%): predicted 3.462×, measured 3.451×, error 0.3% → **holds**; within 5%: True
- D19b (recipe ≥ 2.5× e2e): 3.451× → **holds**
- D19c (recipe's LPIPS→own within 15% of the two-call grid's): 0.256 vs 0.250, 2.4% → **holds**
- D19d (recipe − two-call grid: at most one of five below 0): [] → **holds**
  - aesthetic: -0.009 [-0.057, +0.038]
  - dino_consistency: -0.000 [-0.002, +0.001]
  - imaging_quality: +0.0021 [+0.0003, +0.0040]
  - motion_smoothness: +0.0003 [-0.0001, +0.0007]
  - temporal_flickering: +0.0020 [+0.0014, +0.0026]

## rcm

| held-out run | n | speed× | peak GB | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 66 | 3.360 | 30.6 | +0.288 [+0.268, +0.309] | +0.024 [-0.061, +0.114] | +0.000 [-0.005, +0.005] | +0.179 [-0.082, +0.433] | -0.373 [-0.622, -0.180] | +0.0091 [+0.0024, +0.0163] | +0.0023 [+0.0018, +0.0028] | +0.0062 [+0.0049, +0.0076] |
| grid2 | 66 | 1.415 | 17.9 | +0.266 [+0.245, +0.287] | +0.086 [+0.005, +0.163] | +0.005 [-0.000, +0.009] | +0.212 [-0.023, +0.442] | -0.321 [-0.492, -0.172] | +0.0072 [+0.0010, +0.0132] | +0.0009 [+0.0005, +0.0013] | +0.0037 [+0.0026, +0.0047] |
| tae | 66 | 1.566 | 30.6 | +0.033 [+0.029, +0.038] | -0.042 [-0.075, -0.010] | -0.004 [-0.007, -0.002] | -0.126 [-0.257, -0.001] | -0.010 [-0.039, +0.020] | +0.0019 [+0.0000, +0.0038] | +0.0004 [+0.0001, +0.0006] | +0.0018 [+0.0014, +0.0022] |
- base: e2e 7.656 s, DiT 4.469 s, VAE 2.897 s, peak 17.9 GB
- base levels: aesthetic 6.369, dino_consistency 0.938, clip_t 25.232, motion 4.267, imaging_quality 0.680, motion_smoothness 0.987, temporal_flickering 0.974
- base re-timing: 7.639 s vs 7.656 s, 0.2% apart
- D19a (recipe within 15%): predicted 3.325×, measured 3.360×, error 1.0% → **holds**; within 5%: True
- D19b (recipe ≥ 2.5× e2e): 3.360× → **holds**
- D19c (recipe's LPIPS→own within 15% of the two-call grid's): 0.288 vs 0.266, 8.2% → **holds**
- D19d (recipe − two-call grid: at most one of five below 0): ['aesthetic', 'dino_consistency'] → reported without a threshold
  - aesthetic: -0.061 [-0.114, -0.008]
  - dino_consistency: -0.004 [-0.006, -0.002]
  - imaging_quality: +0.0020 [-0.0009, +0.0049]
  - motion_smoothness: +0.0014 [+0.0011, +0.0016]
  - temporal_flickering: +0.0026 [+0.0022, +0.0030]

## rcm14

| held-out run | n | speed× | peak GB | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 66 | 2.525 | 54.6 | +0.260 [+0.232, +0.289] | -0.060 [-0.135, +0.002] | -0.004 [-0.008, -0.002] | +0.039 [-0.155, +0.224] | -0.264 [-0.476, -0.116] | -0.0042 [-0.0119, +0.0031] | +0.0020 [+0.0013, +0.0030] | +0.0069 [+0.0050, +0.0090] |
| grid2 | 66 | 1.798 | 42.0 | +0.228 [+0.199, +0.258] | +0.083 [+0.028, +0.138] | -0.001 [-0.004, +0.001] | +0.193 [+0.002, +0.377] | -0.174 [-0.464, +0.089] | -0.0056 [-0.0144, +0.0026] | -0.0002 [-0.0009, +0.0006] | +0.0032 [+0.0018, +0.0049] |
- base: e2e 27.503 s, DiT 24.308 s, VAE 2.903 s, peak 42.0 GB
- base levels: aesthetic 6.628, dino_consistency 0.952, clip_t 25.685, motion 3.274, imaging_quality 0.695, motion_smoothness 0.989, temporal_flickering 0.978
- D19a (recipe within 15%): predicted 2.503×, measured 2.525×, error 0.9% → **holds**; within 5%: True
- D19b (recipe ≥ 2.0× e2e): 2.525× → **holds**
- D19c (recipe's LPIPS→own within 15% of the two-call grid's): 0.260 vs 0.228, 14.0% → **holds**
- D19d (recipe − two-call grid: at most one of five below 0): ['aesthetic', 'dino_consistency'] → **fails**
  - aesthetic: -0.143 [-0.205, -0.089]
  - dino_consistency: -0.003 [-0.005, -0.001]
  - imaging_quality: +0.0014 [-0.0013, +0.0044]
  - motion_smoothness: +0.0022 [+0.0016, +0.0029]
  - temporal_flickering: +0.0037 [+0.0028, +0.0047]

