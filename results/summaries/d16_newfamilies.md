# D16: Wan2.2 A14B and HunyuanVideo-1.5 4-step students

Third-party distillations by LightX2V. hy15_4s runs at shift 9.0; the pipeline rounds its timesteps to bf16.

## wan22_4s

- latency probe shares: text 0.3%, dit 77.5%, vae 18.3%, other 3.9%, attn_self 27.2%, attn_cross 0.6%, dit_rest 49.8%; e2e 8.56 s; self-attn shape [1, 32760, 40, 128]
- kernel speedups: speedup0.1 1.60, speedup0.2 1.12, speedup0.3 0.86
- D16a (VAE share ≤ 15%): 18.3% → **fails**

| run | predicted e2e× | measured e2e× | error |
|---|---|---|---|
| skip1 | 1.240 | 1.242 | 0.2% |
| skip2 | 1.240 | 1.239 | 0.1% |
| skip3 | 1.240 | 1.240 | 0.0% |
- D16b (each within 5%): **holds**

| timing run | e2e (s) | std | DiT (s) | VAE (s) | text (s) | peak GB | n |
|---|---|---|---|---|---|---|---|
| base | 8.58 | 0.02 | 6.65 | 1.57 | 0.03 | 73.4 | 5 |
| skip1 | 6.91 | 0.01 | 4.98 | 1.57 | 0.03 | 74.0 | 5 |
| skip2 | 6.92 | 0.01 | 4.99 | 1.57 | 0.03 | 74.0 | 5 |
| skip3 | 6.92 | 0.01 | 4.99 | 1.57 | 0.03 | 74.0 | 5 |
| sparse_d0.2_w1 | 8.38 | 0.00 | 6.46 | 1.56 | 0.03 | 73.4 | 5 |
| grid_drop | 6.91 | 0.01 | 4.99 | 1.57 | 0.03 | 73.4 | 5 |

- tuning skip cost (LPIPS→own, 8 prompts): k1 0.423, k2 0.272, k3 0.164
- D16c (k1 costliest, cheapest k2 or k3): costliest k1, cheapest k3 → **holds**

| held-out run | n | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|
| base (mean) | 66 | | 6.6295 | 0.9453 | 25.2267 | 4.1854 | 0.6897 | 0.9893 | 0.9771 |
| skip1 | 66 | +0.395 [+0.373, +0.417] | -0.088 [-0.155, -0.030] | +0.001 [-0.003, +0.005] | +0.107 [-0.163, +0.349] | -0.436 [-0.847, -0.077] | -0.0040 [-0.0152, +0.0082] | +0.0001 [-0.0005, +0.0008] | +0.0027 [+0.0017, +0.0036] |
| skip2 | 66 | +0.275 [+0.256, +0.293] | -0.020 [-0.081, +0.046] | +0.001 [-0.002, +0.003] | +0.083 [-0.164, +0.319] | -0.054 [-0.178, +0.047] | -0.0011 [-0.0093, +0.0058] | -0.0006 [-0.0008, -0.0003] | -0.0006 [-0.0011, -0.0002] |
| skip3 | 66 | +0.163 [+0.152, +0.176] | -0.080 [-0.133, -0.029] | -0.007 [-0.010, -0.005] | +0.057 [-0.183, +0.280] | -0.050 [-0.209, +0.104] | +0.0014 [-0.0040, +0.0066] | -0.0008 [-0.0011, -0.0005] | -0.0005 [-0.0012, +0.0002] |
| fbcache | 66 | +0.172 [+0.161, +0.184] | -0.116 [-0.178, -0.059] | -0.009 [-0.012, -0.006] | +0.129 [-0.134, +0.386] | -0.035 [-0.164, +0.081] | +0.0023 [-0.0031, +0.0081] | -0.0015 [-0.0019, -0.0011] | -0.0012 [-0.0020, -0.0003] |
| sparse_d0.2_w1 | 66 | +0.369 [+0.350, +0.386] | -0.005 [-0.092, +0.082] | -0.013 [-0.020, -0.006] | +0.005 [-0.407, +0.352] | -0.307 [-0.653, -0.005] | +0.0168 [+0.0072, +0.0263] | +0.0017 [+0.0009, +0.0025] | +0.0006 [-0.0000, +0.0011] |
| grid_drop | 66 | +0.280 [+0.261, +0.299] | -0.022 [-0.078, +0.036] | +0.003 [+0.000, +0.006] | +0.222 [+0.033, +0.429] | -0.124 [-0.350, +0.042] | -0.0032 [-0.0109, +0.0035] | -0.0002 [-0.0006, +0.0001] | +0.0007 [+0.0001, +0.0013] |
- D16d (chosen k3 lowest held-out LPIPS→own; others CI > 0 or mean < 0.01): k1 − k3 +0.232 [+0.212, +0.253]; k2 − k3 +0.112 [+0.101, +0.122] → **holds**
- D16e (chosen k3 does not lower aesthetics: CI includes 0 or above): -0.080 [-0.133, -0.029] → **fails**
- FBCache (D7 rule): tau* 0.524785, simulated mean skips 1.00, skipped calls {3: 8}; mean indicator per call k1: 0.7301, k2: 0.8168, k3: 0.3497
- D16f (tuned FBCache skips k2 in fewer than 50% of tuning videos): 0/8 → **holds**
- verification at tau* on the tuning prompts: real mean skips 1.00 (the D7 rule moves tau* once if it differs from 1 by more than 0.25)
- D16h (sparse − grid_drop LPIPS→own CI > 0): LPIPS sparse 0.369, drop 0.280, paired +0.089 [+0.074, +0.104]; measured e2e speedups sparse 1.024×, one call fewer 1.242× → **holds**

## hy15_4s

- latency probe shares: text 0.1%, dit 92.0%, vae 7.1%, other 0.8%, attn_self 82.9%, attn_cross 0.0%, dit_rest 9.1%; e2e 38.26 s; self-attn shape [1, 35375, 16, 128]
- kernel speedups: speedup0.1 1.48, speedup0.2 1.04, speedup0.3 0.80

| run | predicted e2e× | measured e2e× | error |
|---|---|---|---|
| skip1 | 1.299 | 1.297 | 0.1% |
| skip2 | 1.299 | 1.297 | 0.1% |
| skip3 | 1.299 | 1.298 | 0.0% |
- D16b (each within 5%): **holds**

| timing run | e2e (s) | std | DiT (s) | VAE (s) | text (s) | peak GB | n |
|---|---|---|---|---|---|---|---|
| base | 38.24 | 0.01 | 35.16 | 2.73 | 0.02 | 87.1 | 5 |
| skip1 | 29.49 | 0.01 | 26.41 | 2.73 | 0.02 | 87.3 | 5 |
| skip2 | 29.48 | 0.00 | 26.41 | 2.73 | 0.02 | 87.3 | 5 |
| skip3 | 29.45 | 0.01 | 26.41 | 2.71 | 0.02 | 87.3 | 5 |

- tuning skip cost (LPIPS→own, 8 prompts): k1 0.373, k2 0.186, k3 0.202
- D16c (k1 costliest, cheapest k2 or k3): costliest k1, cheapest k2 → **holds**

| held-out run | n | LPIPS→own | Δaesthetic | Δdino_consistency | Δclip_t | Δmotion | Δimaging_quality | Δmotion_smoothness | Δtemporal_flickering |
|---|---|---|---|---|---|---|---|---|---|
| base (mean) | 66 | | 6.0382 | 0.8876 | 24.9931 | 12.2951 | 0.6541 | 0.9932 | 0.9605 |
| skip1 | 66 | +0.311 [+0.285, +0.336] | +0.070 [-0.018, +0.187] | +0.004 [+0.001, +0.007] | +0.367 [+0.136, +0.599] | -0.399 [-0.576, -0.203] | -0.0017 [-0.0091, +0.0055] | +0.0001 [+0.0001, +0.0002] | +0.0044 [+0.0035, +0.0053] |
| skip2 | 66 | +0.158 [+0.142, +0.174] | +0.025 [-0.028, +0.091] | +0.002 [-0.002, +0.006] | +0.219 [+0.038, +0.393] | -0.181 [-0.242, -0.114] | -0.0035 [-0.0076, +0.0003] | +0.0001 [+0.0001, +0.0002] | +0.0037 [+0.0031, +0.0044] |
| skip3 | 66 | +0.153 [+0.136, +0.170] | -0.056 [-0.132, +0.023] | -0.012 [-0.018, -0.006] | +0.437 [+0.164, +0.716] | -0.273 [-0.494, -0.120] | -0.0096 [-0.0176, -0.0026] | -0.0009 [-0.0011, -0.0006] | +0.0055 [+0.0046, +0.0064] |
| fbcache | 66 | +0.311 [+0.285, +0.336] | +0.069 [-0.020, +0.187] | +0.004 [+0.001, +0.007] | +0.358 [+0.121, +0.597] | -0.399 [-0.578, -0.202] | -0.0015 [-0.0086, +0.0057] | +0.0002 [+0.0001, +0.0003] | +0.0044 [+0.0036, +0.0053] |
- D16d (chosen k2 lowest held-out LPIPS→own; others CI > 0 or mean < 0.01): k1 − k2 +0.153 [+0.140, +0.166]; k3 − k2 -0.005 [-0.016, +0.005] → **fails**
- D16e (chosen k2 does not lower aesthetics: CI includes 0 or above): +0.025 [-0.028, +0.091] → **holds**
- FBCache (D7 rule): tau* 0.0507785, simulated mean skips 1.00, skipped calls {1: 8}; mean indicator per call k1: 0.03625, k2: 0.06664, k3: 0.1923
- verification at tau* on the tuning prompts: real mean skips 1.00 (the D7 rule moves tau* once if it differs from 1 by more than 0.25)
- D16g (held-out LPIPS→own, tuned FBCache − k2, mean ≤ 0.02): +0.153 [+0.140, +0.166] → **fails**

