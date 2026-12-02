# D14: sparse attention at several densities against the step grid

## Fidelity on the B200 (LPIPS to the model's own base; paired difference to one call fewer)

| model | config | n | key-block frac | LPIPS→own | PSNR | aesthetic | CLIP-T | motion | − one call fewer |
|---|---|---|---|---|---|---|---|---|---|
| anyflow | grid_drop2 | 33 |  | 0.081 | 23.47 | 6.748 | 25.76 | 2.0 |  |
| anyflow | steps2 | 33 |  | 0.255 | 16.81 | 6.698 | 25.98 | 1.9 | +0.174 [+0.160,+0.188] |
| anyflow | sparse_d0.1_w1 | 33 | 0.326 | 0.214 | 17.98 | 6.645 | 26.11 | 2.6 | +0.133 [+0.122,+0.144] |
| anyflow | sparse_d0.2_w1 | 33 | 0.402 | 0.162 | 19.42 | 6.732 | 26.06 | 2.5 | +0.081 [+0.074,+0.089] |
| anyflow | sparse_d0.3_w1 | 33 | 0.476 | 0.132 | 20.56 | 6.739 | 26.05 | 2.3 | +0.051 [+0.045,+0.057] |
| anyflow | sparse_d0.5_w1 | 33 | 0.625 | 0.084 | 22.96 | 6.738 | 25.90 | 2.1 | +0.003 [-0.001,+0.007]° |
| anyflow | sparse_d0.1_w2 | 33 | 0.551 | 0.101 | 22.50 | 6.639 | 26.04 | 2.2 | +0.020 [+0.014,+0.027] |
| anyflow | sparse_d0.2_w2 | 33 | 0.602 | 0.065 | 24.76 | 6.713 | 25.90 | 2.2 | -0.016 [-0.019,-0.012] |
| anyflow | sparse_d0.3_w2 | 33 | 0.650 | 0.049 | 26.22 | 6.723 | 25.99 | 2.1 | -0.032 [-0.036,-0.028] |
| anyflow | sparse_d0.5_w2 | 33 | 0.750 | 0.026 | 29.58 | 6.727 | 25.93 | 2.1 | -0.056 [-0.062,-0.050] |
| anyflow | base | 33 | | 0 | | 6.746 | 25.84 | 2.1 | |
| rcm | grid_drop2 | 33 |  | 0.193 | 19.40 | 6.499 | 25.81 | 7.2 |  |
| rcm | steps2 | 33 |  | 0.256 | 18.21 | 6.518 | 26.29 | 7.1 | +0.063 [+0.057,+0.068] |
| rcm | sparse_d0.1_w1 | 33 | 0.326 | 0.394 | 14.72 | 6.469 | 25.89 | 7.6 | +0.201 [+0.189,+0.212] |
| rcm | sparse_d0.2_w1 | 33 | 0.402 | 0.324 | 15.90 | 6.401 | 25.78 | 7.4 | +0.131 [+0.118,+0.144] |
| rcm | sparse_d0.3_w1 | 33 | 0.476 | 0.286 | 16.55 | 6.418 | 25.80 | 7.5 | +0.093 [+0.081,+0.104] |
| rcm | sparse_d0.5_w1 | 33 | 0.625 | 0.194 | 19.01 | 6.455 | 25.83 | 7.0 | +0.001 [-0.013,+0.014]° |
| rcm | sparse_d0.1_w2 | 33 | 0.551 | 0.232 | 18.26 | 6.411 | 25.96 | 7.2 | +0.039 [+0.031,+0.048] |
| rcm | sparse_d0.2_w2 | 33 | 0.602 | 0.203 | 18.88 | 6.419 | 25.83 | 7.6 | +0.009 [-0.004,+0.023]° |
| rcm | sparse_d0.3_w2 | 33 | 0.650 | 0.154 | 20.53 | 6.436 | 25.76 | 7.3 | -0.040 [-0.052,-0.026] |
| rcm | sparse_d0.5_w2 | 33 | 0.750 | 0.085 | 24.05 | 6.452 | 25.86 | 7.2 | -0.109 [-0.119,-0.098] |
| rcm | base | 33 | | 0 | | 6.437 | 25.81 | 7.3 | |

## Validity: B200 against the A800 values in the paper (dev prompts)
- anyflow sparse_d0.2_w1: 0.162 (A800 0.163; diff -0.001)
- anyflow grid_drop2: 0.081 (A800 0.081; diff +0.000)
- rcm sparse_d0.2_w1: 0.324 (A800 0.352; diff -0.028)
- rcm grid_drop2: 0.193 (A800 0.221; diff -0.028)

## D14b: AnyFlow, sparse d = 0.2 with two dense calls drifts less than one call fewer
- sparse_d0.2_w2 − grid_drop2: -0.016 [-0.019,-0.012] (n = 33) → **holds** (95% CI below 0)
- rCM, no prediction: +0.009 [-0.004,+0.023]°

## Speed on the timing GPU (h100)
- anyflow: GPU NVIDIA H100, self-attn share 21.5%, VAE share 38.4%, kernel 0.1: 2.93×, 0.2: 2.08×, 0.3: 1.65×, 0.5: 1.15× → qualifies (kernel at 0.2 ≥ 1.5×)
- rcm: GPU NVIDIA H100, self-attn share 26.9%, VAE share 45.3%, kernel 0.1: 2.93×, 0.2: 2.09×, 0.3: 1.65×, 0.5: 1.15× → qualifies (kernel at 0.2 ≥ 1.5×)

| model | config | e2e (s) | speedup | Amdahl pred. | error | LPIPS→own | − one call fewer |
|---|---|---|---|---|---|---|---|
| anyflow | grid_drop2 | 4.91 | 1.174 |  |  | 0.081 |  |
| anyflow | steps2 | 4.04 | 1.429 |  |  | 0.255 | +0.174 [+0.160,+0.188] |
| anyflow | sparse_d0.1_w1 | 5.12 | 1.127 | 1.119 | 0.7% | 0.214 | +0.133 [+0.122,+0.144] |
| anyflow | sparse_d0.2_w1 | 5.30 | 1.089 | 1.091 | 0.3% | 0.162 | +0.081 [+0.074,+0.089] |
| anyflow | sparse_d0.3_w1 | 5.44 | 1.062 | 1.068 | 0.6% | 0.132 | +0.051 [+0.045,+0.057] |
| anyflow | sparse_d0.5_w1 | 5.69 | 1.014 | 1.022 | 0.7% | 0.084 | +0.003 [-0.001,+0.007]° |
| anyflow | sparse_d0.1_w2 | 5.37 | 1.074 | 1.076 | 0.2% | 0.101 | +0.020 [+0.014,+0.027] |
| anyflow | sparse_d0.2_w2 | 5.46 | 1.056 | 1.059 | 0.3% | 0.065 | -0.016 [-0.019,-0.012] |
| anyflow | sparse_d0.3_w2 | 5.54 | 1.041 | 1.044 | 0.3% | 0.049 | -0.032 [-0.036,-0.028] |
| anyflow | sparse_d0.5_w2 | 5.73 | 1.007 | 1.014 | 0.8% | 0.026 | -0.056 [-0.062,-0.050] |
| rcm | grid_drop2 | 4.24 | 1.151 |  |  | 0.193 |  |
| rcm | steps2 | 3.59 | 1.359 |  |  | 0.256 | +0.063 [+0.057,+0.068] |
| rcm | sparse_d0.1_w1 | 4.22 | 1.156 | 1.154 | 0.3% | 0.394 | +0.201 [+0.189,+0.212] |
| rcm | sparse_d0.2_w1 | 4.36 | 1.120 | 1.118 | 0.2% | 0.324 | +0.131 [+0.118,+0.144] |
| rcm | sparse_d0.3_w1 | 4.48 | 1.088 | 1.087 | 0.1% | 0.286 | +0.093 [+0.081,+0.104] |
| rcm | sparse_d0.5_w1 | 4.75 | 1.027 | 1.027 | 0.0% | 0.194 | +0.001 [-0.013,+0.014]° |
| rcm | sparse_d0.1_w2 | 4.45 | 1.097 | 1.097 | 0.0% | 0.232 | +0.039 [+0.031,+0.048] |
| rcm | sparse_d0.2_w2 | 4.53 | 1.077 | 1.075 | 0.1% | 0.203 | +0.009 [-0.004,+0.023]° |
| rcm | sparse_d0.3_w2 | 4.62 | 1.057 | 1.056 | 0.1% | 0.154 | -0.040 [-0.052,-0.026] |
| rcm | sparse_d0.5_w2 | 4.80 | 1.016 | 1.018 | 0.2% | 0.085 | -0.109 [-0.119,-0.098] |

- D14a anyflow: sparse configs at least as fast as one call fewer (≥ 0.95 × its speedup): sparse_d0.1_w1 → **holds** (each drifts further, 95% CI above 0)
- D14a rcm: sparse configs at least as fast as one call fewer (≥ 0.95 × its speedup): sparse_d0.1_w1, sparse_d0.2_w1, sparse_d0.1_w2 → **holds** (each drifts further, 95% CI above 0)
- D14c (all 16 sparse Amdahl predictions within 15%): **holds**; max error 0.8%
- machine check, rCM-1.3B base first / last: 4.88 / 4.88 s (ratio 1.000)
- anyflow: Amdahl bound of sparse with an infinitely fast kernel, first call dense: 1.193× vs two calls fewer measured 1.429×
- rcm: Amdahl bound of sparse with an infinitely fast kernel, first call dense: 1.253× vs two calls fewer measured 1.359×

## D14d (addendum): settings that drift no more than one call fewer, with an ideal kernel
- a (self-attention / DiT time of the base run): b200 anyflow 0.288, b200 rcm 0.417, h100 anyflow 0.364, h100 rcm 0.512
- anyflow sparse_d0.5_w1 (realised fraction 0.5000, Δ to one call fewer +0.003 [-0.001,+0.007]°): ideal saving in calls b200 0.432, h100 0.547 (one call fewer saves 1; break-even a = 0.667)
- anyflow sparse_d0.2_w2 (realised fraction 0.2031, Δ to one call fewer -0.016 [-0.019,-0.012]): ideal saving in calls b200 0.459, h100 0.581 (one call fewer saves 1; break-even a = 0.627)
- anyflow sparse_d0.3_w2 (realised fraction 0.3008, Δ to one call fewer -0.032 [-0.036,-0.028]): ideal saving in calls b200 0.403, h100 0.510 (one call fewer saves 1; break-even a = 0.715)
- anyflow sparse_d0.5_w2 (realised fraction 0.5000, Δ to one call fewer -0.056 [-0.062,-0.050]): ideal saving in calls b200 0.288, h100 0.364 (one call fewer saves 1; break-even a = 1.000)
- rcm sparse_d0.5_w1 (realised fraction 0.5000, Δ to one call fewer +0.001 [-0.013,+0.014]°): ideal saving in calls b200 0.625, h100 0.768 (one call fewer saves 1; break-even a = 0.667)
- rcm sparse_d0.2_w2 (realised fraction 0.2031, Δ to one call fewer +0.009 [-0.004,+0.023]°): ideal saving in calls b200 0.665, h100 0.816 (one call fewer saves 1; break-even a = 0.627)
- rcm sparse_d0.3_w2 (realised fraction 0.3008, Δ to one call fewer -0.040 [-0.052,-0.026]): ideal saving in calls b200 0.583, h100 0.716 (one call fewer saves 1; break-even a = 0.715)
- rcm sparse_d0.5_w2 (realised fraction 0.5000, Δ to one call fewer -0.109 [-0.119,-0.098]): ideal saving in calls b200 0.417, h100 0.512 (one call fewer saves 1; break-even a = 1.000)
- D14d (every such setting saves < 1 call on b200, h100): **holds**
