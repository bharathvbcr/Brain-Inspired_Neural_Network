# Multi-compartment dendritic coincidence with local contrastive eligibility

**Protocol:** v151  
**Hash:** `dendritic-coincidence-v151-1eb1d4922ce15705`  
**Schedule:** paired Variant A & B; 5 fresh seeds; 200/80/100 (train/val/test); 20 epochs; dendritic hidden=37 (K=4 compartments, 4888 params) vs parameter-matched BPTT width=132 (4888 params)  
**Verdict:** **PASS — multi-compartment dendritic coincidence solves Variant B locally**

## Summary

| Variant | Raw-rate | Time-shuffled | Dendritic test (mean) | Dendritic test (min–max) | BPTT-Adam test | BPTT-SGD test | Somatic active frac | Plateau frac | Ablation: no plateau | Ablation: shuffled delays |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000–1.0000 | 1.0000 | 1.0000 | 0.1937 | 0.1937 | — | — |
| B. rate-immune | 0.2500 | 0.2180 | 0.9940 | 0.9800–1.0000 | 0.9920 | 0.2500 | 0.2292 | 0.2292 | 0.2500 | 0.2140 |

## Per-seed audit

| Seed | Variant | Raw rate | Time-shuf | Dend train | Dend test | Classes | BPTT-Adam | BPTT-SGD | Somatic frac | Plateau frac | No-plateau | Shuf-delay | Selected grid | Replay |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 16005038059078811649 | A. rate-accessible | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.1941 | 0.1941 | 1.0000 | 0.9300 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059078811649 | B. rate-immune | 0.2500 | 0.2200 | 1.0000 | 1.0000 | 4/4 | 0.9800 | 0.2500 | 0.2768 | 0.2768 | 0.2500 | 0.2000 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059347247344 | A. rate-accessible | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.1819 | 0.1819 | 1.0000 | 0.8700 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059347247344 | B. rate-immune | 0.2500 | 0.2100 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 0.2500 | 0.2046 | 0.2046 | 0.2500 | 0.2000 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059615683043 | A. rate-accessible | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.2208 | 0.2208 | 1.0000 | 0.9300 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059615683043 | B. rate-immune | 0.2500 | 0.2700 | 1.0000 | 0.9800 | 4/4 | 1.0000 | 0.2500 | 0.2551 | 0.2551 | 0.2500 | 0.2000 | lr=0.025,th=0.70,sp=1.25,sig=0.75 / sgd=0.025 | yes |
| 16005038059884118738 | A. rate-accessible | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.1924 | 0.1924 | 1.0000 | 0.9000 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038059884118738 | B. rate-immune | 0.2500 | 0.1600 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 0.2500 | 0.1843 | 0.1843 | 0.2500 | 0.2500 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038060152554437 | A. rate-accessible | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.1795 | 0.1795 | 1.0000 | 1.0000 | lr=0.025,th=0.70,sp=1.00,sig=0.75 / sgd=0.025 | yes |
| 16005038060152554437 | B. rate-immune | 0.2500 | 0.2300 | 1.0000 | 0.9900 | 4/4 | 0.9800 | 0.2500 | 0.2251 | 0.2251 | 0.2500 | 0.2200 | lr=0.025,th=0.70,sp=1.25,sig=0.75 / sgd=0.025 | yes |

Parameter parity (4888 == 4888): **yes**. Controls valid: **yes**. Activity health: **yes**. Bit-exact replay: **yes**. All parameters finite: **yes**. Paired intervention exact: **yes**.
