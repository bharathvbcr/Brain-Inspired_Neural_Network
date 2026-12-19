# Protocol v4 C3 — Top-k Margin Routing with CandidateSpike

- protocol version: `v4`
- schedule: **SCIENTIFIC**
- preregistered kill verdict: **KILL** (best local D* = 2 (ftp-2026); best depth-6 gap = 78.4% / 95% LCB 57.2% (dfp-2026))
- fresh test seeds: 12
- disjoint validation seeds: 3
- depths: 1..=6
- top-k routing: `k = 2`, `candidate_scale = 0.500`, `margin_sigma_frac = 0.500`
- LR grid (disjoint validation): [0.005, 0.015, 0.05, 0.15]
- D* threshold: mean >= 0.650 and 95% LCB >= 0.650
- kill gate: local `D* >= 4` OR depth-6 gap closed >= 80% (95% LCB >= 80%)
- matched parameter counts: `true`
- zero test weight updates: `true`
- strict zero-overlap 75/25 split for D >= 4: `true`

## Arm Summary & Kill-Gate Metrics

| routing | arm | D* | D6 mean | D6 95% LCB | D6 gap closed | D6 gap 95% LCB | mean elig_nonzero | mean cand_queued | hash |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `topk-margin-candidate-spike` | `bptt-terminal` | 4 | 0.5117 | 0.4320 | n/a | n/a | 0.0000 | 0.00 | `c3v4-topk-topk-margin-candidate-spike-bptt-terminal-4cd327f18c2aee17` |
| `hard-k1-baseline` | `ftp-2026` | 2 | 0.2435 | 0.2074 | -2.2% | -18.2% | 0.0312 | 0.00 | `c3v4-topk-hard-k1-baseline-ftp-2026-5a43aeb98d59f453` |
| `hard-k1-baseline` | `dfp-2026` | 1 | 0.4427 | 0.4048 | 95.8% | 56.4% | 0.0312 | 0.00 | `c3v4-topk-hard-k1-baseline-dfp-2026-c4bf397ad802a18b` |
| `hard-k1-baseline` | `dkp-pc-2026` | 2 | 0.1810 | 0.1592 | -36.6% | -58.1% | 0.0312 | 0.00 | `c3v4-topk-hard-k1-baseline-dkp-pc-2026-9d7460e8a1775066` |
| `hard-k1-baseline` | `dfa-fixed` | 1 | 0.2721 | 0.1903 | 21.5% | -42.1% | 0.0312 | 0.00 | `c3v4-topk-hard-k1-baseline-dfa-fixed-36260affa0bd8cbc` |
| `topk-margin-candidate-spike` | `ftp-2026` | 2 | 0.2682 | 0.2294 | 9.6% | -9.4% | 0.1980 | 6.97 | `c3v4-topk-topk-margin-candidate-spike-ftp-2026-3d061f1e10788e73` |
| `topk-margin-candidate-spike` | `dfp-2026` | 2 | 0.4167 | 0.3907 | 78.4% | 57.2% | 0.1987 | 6.99 | `c3v4-topk-topk-margin-candidate-spike-dfp-2026-f865f1b4ea08942b` |
| `topk-margin-candidate-spike` | `dkp-pc-2026` | 2 | 0.1849 | 0.1543 | -34.5% | -56.6% | 0.1985 | 6.99 | `c3v4-topk-topk-margin-candidate-spike-dkp-pc-2026-8580d6e55eab1306` |
| `topk-margin-candidate-spike` | `dfa-fixed` | 1 | 0.4349 | 0.3804 | 82.9% | 51.8% | 0.1984 | 6.99 | `c3v4-topk-topk-margin-candidate-spike-dfa-fixed-75e05703ed6b645c` |

## Per-Depth Accuracy, Eligibility Coverage, and Trial Isolation

| depth | routing | arm | selected_lr | mean | SE | 95% LCB | elig_nonzero | cand_queued | neg_elig_frac | params | zero_overlap |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.015 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.00 | 0.000000 | 32 | false |
| 1 | `hard-k1-baseline` | `ftp-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.0312 | 0.00 | 0.000000 | 32 | false |
| 1 | `hard-k1-baseline` | `dfp-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.0312 | 0.00 | 0.000000 | 32 | false |
| 1 | `hard-k1-baseline` | `dkp-pc-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.0312 | 0.00 | 0.000000 | 32 | false |
| 1 | `hard-k1-baseline` | `dfa-fixed` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.0312 | 0.00 | 0.000000 | 32 | false |
| 1 | `topk-margin-candidate-spike` | `ftp-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.1249 | 2.00 | 0.000000 | 32 | false |
| 1 | `topk-margin-candidate-spike` | `dfp-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.1249 | 2.00 | 0.000000 | 32 | false |
| 1 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.1249 | 2.00 | 0.000000 | 32 | false |
| 1 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.005 | 1.0000 | 0.0000 | 1.0000 | 0.1249 | 2.00 | 0.000000 | 32 | false |
| 2 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.015 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.00 | 0.000000 | 64 | false |
| 2 | `hard-k1-baseline` | `ftp-2026` | 0.150 | 0.9167 | 0.0355 | 0.8470 | 0.0312 | 0.00 | 0.000000 | 64 | false |
| 2 | `hard-k1-baseline` | `dfp-2026` | 0.150 | 0.6927 | 0.0380 | 0.6181 | 0.0312 | 0.00 | 0.000000 | 64 | false |
| 2 | `hard-k1-baseline` | `dkp-pc-2026` | 0.150 | 0.7188 | 0.0272 | 0.6654 | 0.0312 | 0.00 | 0.000000 | 64 | false |
| 2 | `hard-k1-baseline` | `dfa-fixed` | 0.005 | 0.5833 | 0.0431 | 0.4989 | 0.0312 | 0.00 | 0.000000 | 64 | false |
| 2 | `topk-margin-candidate-spike` | `ftp-2026` | 0.015 | 1.0000 | 0.0000 | 1.0000 | 0.1871 | 4.00 | 0.000000 | 64 | false |
| 2 | `topk-margin-candidate-spike` | `dfp-2026` | 0.150 | 0.8333 | 0.0320 | 0.7706 | 0.1872 | 4.00 | 0.000000 | 64 | false |
| 2 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.050 | 0.7604 | 0.0104 | 0.7400 | 0.1874 | 4.00 | 0.000000 | 64 | false |
| 2 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.005 | 0.6667 | 0.0347 | 0.5987 | 0.1861 | 3.98 | 0.000000 | 64 | false |
| 3 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.150 | 0.9792 | 0.0208 | 0.9383 | 0.0000 | 0.00 | 0.000000 | 96 | false |
| 3 | `hard-k1-baseline` | `ftp-2026` | 0.050 | 0.6562 | 0.0482 | 0.5618 | 0.0312 | 0.00 | 0.000000 | 96 | false |
| 3 | `hard-k1-baseline` | `dfp-2026` | 0.150 | 0.5469 | 0.0248 | 0.4983 | 0.0312 | 0.00 | 0.000000 | 96 | false |
| 3 | `hard-k1-baseline` | `dkp-pc-2026` | 0.015 | 0.4375 | 0.0298 | 0.3791 | 0.0312 | 0.00 | 0.000000 | 96 | false |
| 3 | `hard-k1-baseline` | `dfa-fixed` | 0.050 | 0.4609 | 0.0313 | 0.3996 | 0.0312 | 0.00 | 0.000000 | 96 | false |
| 3 | `topk-margin-candidate-spike` | `ftp-2026` | 0.050 | 0.7292 | 0.0650 | 0.6018 | 0.2069 | 5.97 | 0.000000 | 96 | false |
| 3 | `topk-margin-candidate-spike` | `dfp-2026` | 0.050 | 0.5234 | 0.0139 | 0.4961 | 0.2082 | 6.00 | 0.000000 | 96 | false |
| 3 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.150 | 0.5156 | 0.0082 | 0.4996 | 0.2082 | 6.00 | 0.000000 | 96 | false |
| 3 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.005 | 0.4974 | 0.0098 | 0.4782 | 0.2079 | 5.99 | 0.000000 | 96 | false |
| 4 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.150 | 0.8594 | 0.0318 | 0.7970 | 0.0000 | 0.00 | 0.000000 | 128 | true |
| 4 | `hard-k1-baseline` | `ftp-2026` | 0.150 | 0.2031 | 0.0408 | 0.1232 | 0.0312 | 0.00 | 0.000000 | 128 | true |
| 4 | `hard-k1-baseline` | `dfp-2026` | 0.050 | 0.2969 | 0.0268 | 0.2444 | 0.0312 | 0.00 | 0.000000 | 128 | true |
| 4 | `hard-k1-baseline` | `dkp-pc-2026` | 0.015 | 0.1719 | 0.0378 | 0.0978 | 0.0312 | 0.00 | 0.000000 | 128 | true |
| 4 | `hard-k1-baseline` | `dfa-fixed` | 0.015 | 0.2292 | 0.0291 | 0.1721 | 0.0312 | 0.00 | 0.000000 | 128 | true |
| 4 | `topk-margin-candidate-spike` | `ftp-2026` | 0.050 | 0.2812 | 0.0588 | 0.1659 | 0.2178 | 7.98 | 0.000000 | 128 | true |
| 4 | `topk-margin-candidate-spike` | `dfp-2026` | 0.015 | 0.2500 | 0.0298 | 0.1916 | 0.2185 | 7.99 | 0.000000 | 128 | true |
| 4 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.150 | 0.2760 | 0.0348 | 0.2078 | 0.2184 | 7.99 | 0.000000 | 128 | true |
| 4 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.150 | 0.2917 | 0.0291 | 0.2346 | 0.2185 | 7.99 | 0.000000 | 128 | true |
| 5 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.150 | 0.7396 | 0.0478 | 0.6459 | 0.0000 | 0.00 | 0.000000 | 160 | true |
| 5 | `hard-k1-baseline` | `ftp-2026` | 0.150 | 0.1693 | 0.0161 | 0.1378 | 0.0312 | 0.00 | 0.000000 | 160 | true |
| 5 | `hard-k1-baseline` | `dfp-2026` | 0.150 | 0.4115 | 0.0246 | 0.3633 | 0.0312 | 0.00 | 0.000000 | 160 | true |
| 5 | `hard-k1-baseline` | `dkp-pc-2026` | 0.005 | 0.1771 | 0.0232 | 0.1316 | 0.0312 | 0.00 | 0.000000 | 160 | true |
| 5 | `hard-k1-baseline` | `dfa-fixed` | 0.005 | 0.2682 | 0.0309 | 0.2077 | 0.0312 | 0.00 | 0.000000 | 160 | true |
| 5 | `topk-margin-candidate-spike` | `ftp-2026` | 0.150 | 0.2578 | 0.0459 | 0.1679 | 0.2238 | 9.96 | 0.000000 | 160 | true |
| 5 | `topk-margin-candidate-spike` | `dfp-2026` | 0.150 | 0.4141 | 0.0145 | 0.3857 | 0.2246 | 9.98 | 0.000000 | 160 | true |
| 5 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.150 | 0.2500 | 0.0413 | 0.1691 | 0.2243 | 9.98 | 0.000000 | 160 | true |
| 5 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.150 | 0.3620 | 0.0256 | 0.3117 | 0.2243 | 9.98 | 0.000000 | 160 | true |
| 6 | `topk-margin-candidate-spike` | `bptt-terminal` | 0.150 | 0.5117 | 0.0407 | 0.4320 | 0.0000 | 0.00 | 0.000000 | 192 | true |
| 6 | `hard-k1-baseline` | `ftp-2026` | 0.150 | 0.2435 | 0.0184 | 0.2074 | 0.0312 | 0.00 | 0.000000 | 192 | true |
| 6 | `hard-k1-baseline` | `dfp-2026` | 0.150 | 0.4427 | 0.0194 | 0.4048 | 0.0312 | 0.00 | 0.000000 | 192 | true |
| 6 | `hard-k1-baseline` | `dkp-pc-2026` | 0.015 | 0.1810 | 0.0111 | 0.1592 | 0.0312 | 0.00 | 0.000000 | 192 | true |
| 6 | `hard-k1-baseline` | `dfa-fixed` | 0.050 | 0.2721 | 0.0418 | 0.1903 | 0.0312 | 0.00 | 0.000000 | 192 | true |
| 6 | `topk-margin-candidate-spike` | `ftp-2026` | 0.150 | 0.2682 | 0.0198 | 0.2294 | 0.2276 | 11.93 | 0.000000 | 192 | true |
| 6 | `topk-margin-candidate-spike` | `dfp-2026` | 0.050 | 0.4167 | 0.0132 | 0.3907 | 0.2289 | 11.99 | 0.000000 | 192 | true |
| 6 | `topk-margin-candidate-spike` | `dkp-pc-2026` | 0.015 | 0.1849 | 0.0156 | 0.1543 | 0.2278 | 11.96 | 0.000000 | 192 | true |
| 6 | `topk-margin-candidate-spike` | `dfa-fixed` | 0.150 | 0.4349 | 0.0278 | 0.3804 | 0.2286 | 11.98 | 0.000000 | 192 | true |
