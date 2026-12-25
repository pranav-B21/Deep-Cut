# Daily held-out tracking

Newest day in the data: 2026-12-18. 126 prompts since Dec 1, of which 3 are left out for too few submissions and 12 for overlapping a training sheet. Decoding: `{"style": "list", "temp": 0.0, "max_tokens": 80}`.

`found@1`: the first answer is one players also gave (absent means unknown, not invented). `uncommon@1`: found, and under 0.5% of submissions. Neither is comparable with `valid@1` or `deepcut+@1` on dev, val or test. Differences are paired on the same prompts; 95% CIs resample days and need 5 days. An interval that includes 0 is noise.

## found@1 (%)

| model | days | prompts | found@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 49.5 [42.3, 57.3] | - |
| `champion_m0` | 18 | 111 | 57.7 [50.0, 64.4] | +8.1 [-4.5, +18.4] |
| `rft_dc_first` | 18 | 111 | 55.0 [45.0, 64.6] | +5.4 [-7.4, +17.0] |

## uncommon@1 (%)

| model | days | prompts | uncommon@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 18.9 [11.4, 27.4] | - |
| `champion_m0` | 18 | 111 | 20.7 [15.3, 25.9] | +1.8 [-8.2, +10.9] |
| `rft_dc_first` | 18 | 111 | 31.5 [23.5, 39.8] | +12.6 [+1.8, +23.0] |

## By week (found@1 / uncommon@1, %)

Prompts differ in difficulty, so compare models within a week, not one week with the next.

| week of | `base_7b` | `champion_m0` | `rft_dc_first` |
|---|---|---|---|
| 2026-11-30 | 53 / 22 (n=36) | 53 / 19 (n=36) | 64 / 42 (n=36) |
| 2026-12-07 | 42 / 18 (n=45) | 58 / 24 (n=45) | 56 / 33 (n=45) |
| 2026-12-14 | 57 / 17 (n=30) | 63 / 17 (n=30) | 43 / 17 (n=30) |
