# Daily held-out tracking

Newest day in the data: 2026-12-23. 161 prompts since Dec 1, of which 0 are left out for too few submissions and 16 for overlapping a training sheet. Days with no data: none. Decoding: `{"style": "list", "temp": 0.0, "max_tokens": 80}`.

`found@1`: the first answer is one players also gave (absent means unknown, not invented). `uncommon@1`: found, and under 0.5% of submissions. Neither is comparable with `valid@1` or `deepcut+@1` on dev, val or test. Differences are paired on the same prompts; 95% CIs resample days and need 5 days. An interval that includes 0 is noise.

Unmatched answers not yet checked for other spellings: 0 (each scores a model low if it's really a match; see `data/daily_reviews.json`).

## found@1 (%)

| model | days | prompts | found@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 61.3 [52.7, 70.3] | - |
| `champion_m0` | 18 | 111 | 70.3 [62.9, 76.6] | +9.0 [+0.0, +17.3] |
| `rft_dc_first` | 18 | 111 | 64.9 [55.0, 75.0] | +3.6 [-5.6, +12.6] |

## uncommon@1 (%)

| model | days | prompts | uncommon@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 24.3 [16.1, 33.9] | - |
| `champion_m0` | 18 | 111 | 27.0 [20.3, 33.6] | +2.7 [-7.1, +11.6] |
| `rft_dc_first` | 18 | 111 | 37.8 [28.4, 48.2] | +13.5 [+0.9, +24.1] |

Average player submission on these prompts: 37.0 [33.1, 40.7]. This flatters players, whose rejected guesses don't seem to be in the data.

## By week (found@1 / uncommon@1, %)

Prompts differ in difficulty, so compare models within a week, not one week with the next.

| week of | `base_7b` | `champion_m0` | `rft_dc_first` |
|---|---|---|---|
| 2026-11-30 | 69 / 28 (n=36) | 69 / 28 (n=36) | 81 / 50 (n=36) |
| 2026-12-07 | 53 / 22 (n=45) | 64 / 24 (n=45) | 58 / 36 (n=45) |
| 2026-12-14 | 63 / 23 (n=30) | 80 / 30 (n=30) | 57 / 27 (n=30) |
