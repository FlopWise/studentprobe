# D14: sparse attention at several densities against the step grid

## Fidelity on the B200 (LPIPS to the model's own base; paired difference to one call fewer)

| model | config | n | key-block frac | LPIPS→own | PSNR | aesthetic | CLIP-T | motion | − one call fewer |
|---|---|---|---|---|---|---|---|---|---|
| anyflow | grid_drop2 | 4 |  | 0.061 | 25.59 | 6.807 | 22.17 | 3.4 |  |
| anyflow | steps2 | 4 |  | 0.208 | 19.10 | 6.816 | 23.71 | 4.6 | +0.147 [+0.104,+0.188] |
| anyflow | sparse_d0.1_w1 | 4 | 0.326 | 0.195 | 19.95 | 6.618 | 23.26 | 7.6 | +0.134 [+0.109,+0.157] |
| anyflow | sparse_d0.2_w1 | 4 | 0.402 | 0.143 | 21.31 | 6.705 | 23.13 | 6.7 | +0.081 [+0.070,+0.093] |
| anyflow | sparse_d0.3_w1 | 4 | 0.476 | 0.114 | 22.67 | 6.823 | 23.08 | 5.7 | +0.053 [+0.047,+0.059] |
| anyflow | sparse_d0.5_w1 | 4 | 0.625 | 0.062 | 25.49 | 6.765 | 22.12 | 3.6 | +0.000 [-0.004,+0.005]° |
| anyflow | sparse_d0.1_w2 | 4 | 0.551 | 0.099 | 24.34 | 6.633 | 22.96 | 4.8 | +0.038 [+0.010,+0.065] |
| anyflow | sparse_d0.2_w2 | 4 | 0.602 | 0.054 | 26.52 | 6.716 | 22.80 | 4.6 | -0.007 [-0.015,+0.001]° |
| anyflow | sparse_d0.3_w2 | 4 | 0.650 | 0.038 | 28.13 | 6.707 | 23.09 | 4.0 | -0.023 [-0.028,-0.016] |
| anyflow | sparse_d0.5_w2 | 4 | 0.750 | 0.017 | 31.90 | 6.696 | 22.62 | 3.7 | -0.044 [-0.053,-0.035] |
| anyflow | base | 4 | | 0 | | 6.710 | 22.15 | 3.6 | |
| rcm | grid_drop2 | 4 |  | 0.191 | 21.20 | 6.536 | 23.77 | 10.9 |  |
| rcm | steps2 | 4 |  | 0.238 | 20.06 | 6.412 | 25.01 | 10.8 | +0.047 [+0.043,+0.050] |
| rcm | sparse_d0.1_w1 | 4 | 0.326 | 0.405 | 15.67 | 6.435 | 23.90 | 15.4 | +0.214 [+0.165,+0.253] |
| rcm | sparse_d0.2_w1 | 4 | 0.402 | 0.336 | 16.97 | 6.274 | 23.77 | 12.5 | +0.145 [+0.085,+0.188] |
| rcm | sparse_d0.3_w1 | 4 | 0.476 | 0.295 | 17.72 | 6.462 | 23.63 | 12.9 | +0.104 [+0.042,+0.150] |
| rcm | sparse_d0.5_w1 | 4 | 0.625 | 0.198 | 20.44 | 6.518 | 23.82 | 9.9 | +0.007 [-0.023,+0.037]° |
| rcm | sparse_d0.1_w2 | 4 | 0.551 | 0.260 | 19.03 | 6.431 | 23.54 | 10.7 | +0.068 [+0.036,+0.100] |
| rcm | sparse_d0.2_w2 | 4 | 0.602 | 0.233 | 19.71 | 6.366 | 23.69 | 13.3 | +0.042 [-0.003,+0.086]° |
| rcm | sparse_d0.3_w2 | 4 | 0.650 | 0.183 | 21.33 | 6.397 | 23.35 | 11.2 | -0.008 [-0.059,+0.043]° |
| rcm | sparse_d0.5_w2 | 4 | 0.750 | 0.097 | 25.41 | 6.458 | 23.49 | 10.9 | -0.094 [-0.112,-0.073] |
| rcm | base | 4 | | 0 | | 6.460 | 23.37 | 10.8 | |

## Validity: B200 against the A800 values in the paper (dev prompts)
- anyflow sparse_d0.2_w1: pending (4/33)
- anyflow grid_drop2: pending (4/33)
- rcm sparse_d0.2_w1: pending (4/33)
- rcm grid_drop2: pending (4/33)

## D14b: AnyFlow, sparse d = 0.2 with two dense calls drifts less than one call fewer
- pending

## Speed on the timing GPU (none yet)
- D14a, D14c: pending (no timing GPU)
