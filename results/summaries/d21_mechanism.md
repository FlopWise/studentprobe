# D21: the central finding where it is weakest

## D21a: teacher and student on the same states

- anyflow (teacher wan, 8 prompts); per call, cos teacher-student / cos student step / cos teacher step: 0: 0.666 / nan / nan; 1: 0.792 / 0.491 / 0.388; 2: 0.829 / 0.759 / 0.770; 3: 0.874 / 0.812 / 0.822
  - D21a-1 (the teacher's change over the same states is ≥ 50% of the student's): +1.089 [+1.066, +1.115] (matched noise: 0.84) → **holds**
  - D21a-2 (cos teacher-student − cos student step, CI > 0): +0.145 [+0.133, +0.155] → **holds**
- rcm (teacher wan, 8 prompts); per call, cos teacher-student / cos student step / cos teacher step: 0: 0.620 / nan / nan; 1: 0.753 / 0.438 / 0.372; 2: 0.791 / 0.579 / 0.579; 3: 0.830 / 0.643 / 0.640
  - D21a-1 (the teacher's change over the same states is ≥ 50% of the student's): +1.052 [+1.043, +1.059] (matched noise: 0.59) → **holds**
  - D21a-2 (cos teacher-student − cos student step, CI > 0): +0.238 [+0.227, +0.249] → **holds**
- rcm14 (teacher wan14, 8 prompts); per call, cos teacher-student / cos student step / cos teacher step: 0: 0.768 / nan / nan; 1: 0.847 / 0.330 / 0.297; 2: 0.916 / 0.481 / 0.449; 3: 0.978 / 0.582 / 0.560
  - D21a-1 (the teacher's change over the same states is ≥ 50% of the student's): +1.055 [+1.052, +1.059] (matched noise: 0.55) → **holds**
  - D21a-2 (cos teacher-student − cos student step, CI > 0): +0.449 [+0.442, +0.456] → **holds**
- ltx (teacher ltx_dev, 8 prompts); per call, cos teacher-student / cos student step / cos teacher step: 0: 0.773 / nan / nan; 1: 0.763 / 0.690 / 0.682; 2: 0.791 / 0.778 / 0.789; 3: 0.816 / 0.853 / 0.853; 4: 0.874 / 0.660 / 0.636; 5: 0.907 / 0.730 / 0.728; 6: 0.934 / 0.776 / 0.767
  - D21a-1 (the teacher's change over the same states is ≥ 50% of the student's): +1.021 [+1.009, +1.034] (matched noise: None) → **holds**
  - D21a-2 (cos teacher-student − cos student step, CI > 0): +0.100 [+0.090, +0.109] → **holds**

## D21b: state-error gain, LPIPS→own

- anyflow: compile floor 0.028
  - by call: e0.03: 0.0192, 0.0044, 0.0012, 0.0027; e0.1: 0.0717, 0.0185, 0.0053, 0.0207; e0.3: 0.2951, 0.1022, 0.0357, 0.1515
  - k0 − k3, eps 0.03: +0.016 [+0.013, +0.021], ratio 7.1
  - k0 − k3, eps 0.1: +0.051 [+0.042, +0.060], ratio 3.5 → D21b-2 (CI > 0): **holds**
  - k0 − k3, eps 0.3: +0.144 [+0.121, +0.164], ratio 1.9
- rcm: compile floor 0.126
  - by call: e0.03: 0.0670, 0.0215, 0.0043, 0.0032; e0.1: 0.1503, 0.0597, 0.0183, 0.0241; e0.3: 0.4044, 0.1894, 0.0939, 0.1730
  - k0 − k3, eps 0.03: +0.064 [+0.054, +0.075], ratio 20.8
  - k0 − k3, eps 0.1: +0.126 [+0.113, +0.139], ratio 6.2 → D21b-2 (CI > 0): **holds**
  - k0 − k3, eps 0.3: +0.231 [+0.208, +0.252], ratio 2.3
- rcm14: compile floor 0.138
  - by call: e0.03: 0.0780, 0.0171, 0.0022, 0.0027; e0.1: 0.1497, 0.0439, 0.0085, 0.0207; e0.3: 0.3879, 0.1314, 0.0364, 0.1476
  - k0 − k3, eps 0.03: +0.075 [+0.066, +0.085], ratio 28.8
  - k0 − k3, eps 0.1: +0.129 [+0.115, +0.143], ratio 7.2 → D21b-2 (CI > 0): **holds**
  - k0 − k3, eps 0.3: +0.240 [+0.223, +0.258], ratio 2.6
- wan22_4s: compile floor 0.172
  - by call: e0.03: 0.1773, 0.0538, 0.0112, 0.0033; e0.1: 0.2449, 0.1014, 0.0321, 0.0242; e0.3: 0.3459, 0.1783, 0.0724, 0.1725
  - k0 − k3, eps 0.03: +0.174 [+0.151, +0.199], ratio 53.3
  - k0 − k3, eps 0.1: +0.221 [+0.197, +0.246], ratio 10.1 → D21b-2 (CI > 0): **holds**
  - k0 − k3, eps 0.3: +0.173 [+0.148, +0.198], ratio 2.0
- ltx: compile floor 0.076
  - by call: e0.03: 0.0821, 0.0502, 0.0276, 0.0037, 0.0005, 0.0002, 0.0002; e0.1: 0.1747, 0.1140, 0.0670, 0.0142, 0.0029, 0.0011, 0.0012; e0.3: 0.3012, 0.2095, 0.1428, 0.0508, 0.0168, 0.0074, 0.0083
  - k1 − k6, eps 0.03: +0.050 [+0.038, +0.062], ratio 261.5
  - k1 − k6, eps 0.1: +0.113 [+0.091, +0.138], ratio 98.8 → D21b-1 (g1 ≥ floor, CI > 0, ratio ≥ 5): **holds**
  - k1 − k6, eps 0.3: +0.201 [+0.175, +0.230], ratio 25.3 → D21b-1 (g1 ≥ floor, CI > 0, ratio ≥ 5): **holds**

## D21c: coverage across query seeds

- anyflow: largest range of cov@0.1 across three query seeds 0.0011 → D21c (≤ 0.02): **holds**; SD across prompts by call: 0: 0.003, 1: 0.005, 2: 0.005, 3: 0.005
- rcm: largest range of cov@0.1 across three query seeds 0.0015 → D21c (≤ 0.02): **holds**; SD across prompts by call: 0: 0.006, 1: 0.002, 2: 0.001, 3: 0.002
- ltx: largest range of cov@0.1 across three query seeds 0.0011 → D21c (≤ 0.02): **holds**; SD across prompts by call: 0: 0.003, 1: 0.003, 2: 0.006, 3: 0.007, 4: 0.007, 5: 0.010, 6: 0.013

