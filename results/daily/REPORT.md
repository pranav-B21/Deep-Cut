# Daily held-out tracking

Newest day in the data: 2026-12-18. 126 prompts since Dec 1, of which 3 are left out for too few submissions and 12 for overlapping a training sheet. Decoding: `{"style": "list", "temp": 0.0, "max_tokens": 80}`.

`found@1`: the first answer is one players also gave (absent means unknown, not invented). `uncommon@1`: found, and under 0.5% of submissions. Neither is comparable with `valid@1` or `deepcut+@1` on dev, val or test. Differences are paired on the same prompts; 95% CIs resample days and need 5 days. An interval that includes 0 is noise.

Unmatched answers not yet checked for other spellings: 0 (each scores a model low if it's really a match; see `data/daily_aliases.json`).

## found@1 (%)

| model | days | prompts | found@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 61.3 [52.7, 70.3] | - |
| `champion_m0` | 18 | 111 | 69.4 [61.8, 76.1] | +8.1 [+0.0, +16.1] |
| `rft_dc_first` | 18 | 111 | 63.1 [51.3, 74.5] | +1.8 [-9.2, +11.8] |

## uncommon@1 (%)

| model | days | prompts | uncommon@1 | vs `base_7b` |
|---|---|---|---|---|
| `base_7b` | 18 | 111 | 23.4 [15.3, 33.0] | - |
| `champion_m0` | 18 | 111 | 25.2 [18.0, 32.1] | +1.8 [-8.0, +10.5] |
| `rft_dc_first` | 18 | 111 | 36.0 [25.9, 47.3] | +12.6 [+0.0, +23.8] |

Average player submission on these prompts: 36.9 [33.1, 40.6]. This flatters players, whose rejected guesses don't seem to be in the data.

## By week (found@1 / uncommon@1, %)

Prompts differ in difficulty, so compare models within a week, not one week with the next.

| week of | `base_7b` | `champion_m0` | `rft_dc_first` |
|---|---|---|---|
| 2026-11-30 | 69 / 28 (n=36) | 69 / 28 (n=36) | 81 / 50 (n=36) |
| 2026-12-07 | 53 / 22 (n=45) | 64 / 24 (n=45) | 58 / 36 (n=45) |
| 2026-12-14 | 63 / 20 (n=30) | 77 / 23 (n=30) | 50 / 20 (n=30) |
