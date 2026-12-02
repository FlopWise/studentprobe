# D17 and D18: values without a threshold; exploratory comparisons

## Registered as reported without a threshold

- fis n=5 − grid2, wan22_4s, 1.864× vs 1.721×:
  - base_lpips: +0.124 [+0.103, +0.143]
  - aesthetic: -0.094 [-0.189, -0.003]
  - dino_consistency: +0.028 [+0.016, +0.040]
  - clip_t: -0.574 [-0.950, -0.215]
  - motion: -2.359 [-3.317, -1.473]
  - imaging_quality: +0.0162 [+0.0013, +0.0306]
  - motion_smoothness: +0.0036 [+0.0026, +0.0045]
  - temporal_flickering: +0.0072 [+0.0050, +0.0096]
- wan22_4s, stack vs its parts, e2e speedup: skip2 1.261×, tae 1.176×, compiled+INT8 1.187×, stack 1.903×; peak 55.44872283935547 GB, base 73.3882966041565 GB
- anyflow, stack vs its parts, e2e speedup: skip2 1.180×, tae 1.495×, compiled 1.200×, stack 2.474×; peak 31.4099063873291 GB, base 17.91069507598877 GB
- wan22_4s, tae vs skip k=2, e2e speedup on one H100: tae 1.176×, skip 1.261×
- anyflow, tae vs skip k=2, e2e speedup on one H100: tae 1.495×, skip 1.180×

## Exploratory, chosen after seeing the scored results

- base levels on wan22_4s: aesthetic 6.598, dino_consistency 0.945, clip_t 25.292, motion 4.231, imaging_quality 0.689, motion_smoothness 0.989, temporal_flickering 0.977
- base levels on anyflow: aesthetic 6.743, dino_consistency 0.969, clip_t 26.358, motion 2.848, imaging_quality 0.700, motion_smoothness 0.990, temporal_flickering 0.982
- base levels on rcm: aesthetic 6.315, dino_consistency 0.908, clip_t 25.497, motion 5.651, imaging_quality 0.679, motion_smoothness 0.987, temporal_flickering 0.972
- same two full calls: reuse at calls 2 and 3 (p_1001) − the student's own two-call grid, wan22_4s, 1.710× vs 1.721×:
  - base_lpips: +0.029 [+0.021, +0.038]
  - aesthetic: -0.206 [-0.283, -0.124]
  - dino_consistency: +0.001 [-0.003, +0.005]
  - clip_t: -0.191 [-0.464, +0.083]
  - motion: +0.039 [-0.353, +0.570]
  - imaging_quality: -0.0095 [-0.0206, +0.0023]
  - motion_smoothness: +0.0004 [-0.0002, +0.0009]
  - temporal_flickering: +0.0001 [-0.0008, +0.0009]
- same two full calls: reuse at calls 2 and 3 (p_1001) − the student's own two-call grid, anyflow, 1.437× vs 1.444×:
  - base_lpips: +0.073 [+0.059, +0.086]
  - aesthetic: -0.240 [-0.316, -0.173]
  - dino_consistency: -0.007 [-0.011, -0.004]
  - clip_t: -0.266 [-0.718, +0.146]
  - motion: +0.172 [-0.111, +0.467]
  - imaging_quality: -0.0230 [-0.0426, -0.0054]
  - motion_smoothness: -0.0012 [-0.0016, -0.0008]
  - temporal_flickering: -0.0004 [-0.0011, +0.0003]
- same two full calls: reuse at calls 2 and 3 (p_1001) − the student's own two-call grid, rcm, 1.372× vs 1.377×:
  - base_lpips: +0.173 [+0.157, +0.189]
  - aesthetic: -0.167 [-0.264, -0.081]
  - dino_consistency: -0.006 [-0.013, +0.002]
  - clip_t: +0.224 [-0.089, +0.608]
  - motion: -1.353 [-2.855, -0.289]
  - imaging_quality: +0.0023 [-0.0076, +0.0116]
  - motion_smoothness: -0.0000 [-0.0006, +0.0005]
  - temporal_flickering: -0.0009 [-0.0017, -0.0000]
- tiny decoder − two-call grid, anyflow, 1.495× vs 1.444×:
  - base_lpips: -0.223 [-0.239, -0.206]
  - aesthetic: +0.050 [-0.012, +0.111]
  - dino_consistency: +0.005 [+0.000, +0.010]
  - clip_t: -0.227 [-0.495, +0.034]
  - motion: +0.457 [+0.121, +1.027]
  - imaging_quality: +0.0021 [-0.0037, +0.0084]
  - motion_smoothness: -0.0001 [-0.0006, +0.0005]
  - temporal_flickering: +0.0007 [-0.0000, +0.0013]
- tiny decoder − two-call grid, rcm, 1.629× vs 1.377×:
  - base_lpips: -0.218 [-0.237, -0.198]
  - aesthetic: -0.090 [-0.171, -0.010]
  - dino_consistency: -0.004 [-0.011, +0.002]
  - clip_t: -0.286 [-0.552, -0.046]
  - motion: +0.206 [-0.133, +0.530]
  - imaging_quality: -0.0071 [-0.0125, -0.0021]
  - motion_smoothness: -0.0013 [-0.0019, -0.0008]
  - temporal_flickering: -0.0017 [-0.0026, -0.0009]
- stack − two-call grid, anyflow, 2.474× vs 1.444×:
  - base_lpips: -0.153 [-0.164, -0.141]
  - aesthetic: +0.043 [-0.031, +0.117]
  - dino_consistency: +0.005 [+0.000, +0.011]
  - clip_t: -0.269 [-0.517, -0.031]
  - motion: +0.226 [+0.076, +0.417]
  - imaging_quality: +0.0013 [-0.0052, +0.0081]
  - motion_smoothness: +0.0003 [-0.0002, +0.0009]
  - temporal_flickering: +0.0020 [+0.0013, +0.0029]
- planner 2.0× stack − skip stack, wan22_4s, 3.206× vs 1.903×:
  - base_lpips: +0.107 [+0.090, +0.124]
  - aesthetic: -0.023 [-0.108, +0.056]
  - dino_consistency: +0.022 [+0.011, +0.036]
  - clip_t: +0.142 [-0.199, +0.445]
  - motion: -2.548 [-3.543, -1.598]
  - imaging_quality: +0.0039 [-0.0039, +0.0119]
  - motion_smoothness: +0.0042 [+0.0030, +0.0054]
  - temporal_flickering: +0.0093 [+0.0066, +0.0119]
- planner stack − skip stack, anyflow, 4.332× vs 2.474×:
  - base_lpips: +0.486 [+0.459, +0.513]
  - aesthetic: -0.498 [-0.696, -0.327]
  - dino_consistency: -0.036 [-0.048, -0.026]
  - clip_t: -0.343 [-0.980, +0.266]
  - motion: -0.565 [-1.310, +0.095]
  - imaging_quality: -0.0233 [-0.0464, +0.0004]
  - motion_smoothness: -0.0019 [-0.0029, -0.0008]
  - temporal_flickering: -0.0021 [-0.0041, +0.0000]

## Tuning: plain errors of quadrature, by sign (exploratory)

