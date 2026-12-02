# D10: the 14B pair at matched noise level (rCM-14B vs Wan2.1-T2V-14B, B200)

## D10a oracle coverage, student − teacher at the matched call
| call k | t student / teacher | cov@0.1 student / teacher / Δ | cov@0.2 student / teacher / Δ |
|---|---|---|---|
| 0 | 988.0 / 987.0 | 0.775 / 0.789 / -0.014 | 0.854 / 0.866 / -0.012 |
| 1 | 932.0 / 934.0 | 0.808 / 0.817 / -0.009 | 0.872 / 0.881 / -0.009 |
| 2 | 852.0 / 854.0 | 0.818 / 0.827 / -0.008 | 0.877 / 0.886 / -0.008 |
| 3 | 608.0 / 613.0 | 0.830 / 0.834 / -0.004 | 0.884 / 0.889 / -0.005 |

- D10a (cov@0.1: |Δ| ≤ 0.03 at calls 1–3, Δ ≥ −0.03 at call 0): **holds**

## D10b block-residual cosine: interval effect vs student-specific extra
| call k | student cos | teacher same-interval | teacher one-step | interval effect | extra | 1.3B: teacher same / rCM |
|---|---|---|---|---|---|---|
| 1 | 0.310 | 0.593 | 0.977 | +0.384 | +0.283 | 0.51 / 0.42 |
| 2 | 0.463 | 0.754 | 0.984 | +0.231 | +0.291 | 0.81 / 0.57 |
| 3 | 0.548 | 0.704 | 0.985 | +0.281 | +0.157 | 0.86 / 0.63 |

- summed interval effect 0.895, summed extra 0.730; interval share 55.1%
- D10b (interval effect > extra, summed over calls 1–3): **holds**
