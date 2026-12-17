# Dale's-Law E/I Interneurons + Vogels-Sprekeler iSTDP + Homeostasis — Preregistered Study Report

**Preregistration:** `results/PREREG_2026-12-16_EI_ISTDP_HOMEOSTASIS.md`  
**Quick/PILOT:** `false`  
**C1 E/I Config Hash:** `c1-e449e3c402e812cd`  
**C2 E/I Config Hash:** `c2-c14a6ea910a3b0ee`  

## 1. Selected Shared-Grid Hyperparameters

| knob | selected value |
|---|---:|
| `eta` | 0.2000 |
| `lambda` | 0.0010 |
| `tau_e` | 80.0 |
| `eta_i` | 0.0100 |
| `target_rate` (`rho0`) | 0.0250 |
| `tau_homeo` | 200.0 |

## 2. Preregistered Kill-Gate Verdicts

| benchmark | metric | observed | preregistered bar | verdict |
|---|---|---:|---:|---|
| C1 (n=20) | 95% gap-closed LCB | 0.0123 | > 0.3127 and >= 0.50 | **FAIL** |
| C2 (n=10) | mean forgetting / final acc | 0.3667 / 0.2790 | < 0.70 / > 0.35 | **FAIL** |
| Recurrent (24 cells) | `rec+alif` complete / `rec+fixed` sat voids | 12/12 / 0/12 (max sat 0.0000) | 12/12 and 0 voids (<= 0.05) | **PASS** |

## 3. Live C1 Results (E/I + iSTDP vs k_wta vs Matched Backprop)

**C1 Ceiling Health:** `ok`  

| arm | mean acc | std acc | gap_closed mean | gap_closed std | 95% gap LCB | params | work (synaptic events) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c1-ei-istdp` (Dale E/I + iSTDP + homeo) | 0.4712 | 0.1492 | 0.1090 | 0.2207 | 0.0123 | 5777 | 5643 events |
| `c1-kwta` (external k_wta baseline) | 0.5225 | 0.0794 | 0.0386 | 0.1105 | -0.0098 | 5777 | 13080 events |
| `SurrogateLifReference` (C1 ceiling) | 0.9163 | 0.1365 | — | — | — | 16769 | 51200 events |
| `MatchedGradient` (feedforward ref) | 1.0000 | 0.0000 | — | — | — | 49 | — |

### C1 Per-Seed Breakdown (`c1-ei-istdp`)

| seed | acc_ei | acc_dense | acc_grad_ref | gap_closed | mean_sparsity |
|---:|---:|---:|---:|---:|---:|
| 11400784225994701844 | 0.2750 | 0.4250 | 0.9500 | -0.2857 | 0.0047 |
| 4354472946875824171 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0000 |
| 15755469790931547198 | 0.4250 | 0.4250 | 0.9500 | 0.0000 | 0.0000 |
| 8709160710835925077 | 0.7500 | 0.4250 | 1.0000 | 0.5652 | 0.0039 |
| 1663413756060003432 | 0.5750 | 0.4250 | 0.9500 | 0.2857 | 0.0176 |
| 13063846550650677375 | 0.5750 | 0.4250 | 0.9500 | 0.2857 | 0.0193 |
| 6018099320996848786 | 0.2750 | 0.4250 | 0.9500 | -0.2857 | 0.0047 |
| 17418529916564267177 | 0.4250 | 0.4250 | 0.7250 | 0.0000 | 0.0000 |
| 10372782686910438588 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0000 |
| 3326471682669467859 | 0.4250 | 0.4250 | 0.7250 | 0.0000 | 0.0000 |
| 14727610363725173990 | 0.4250 | 0.4250 | 0.9500 | 0.0000 | 0.0000 |
| 7681300184117924093 | 0.4250 | 0.4250 | 0.7250 | 0.0000 | 0.0000 |
| 635551854952467728 | 0.5750 | 0.4250 | 0.5000 | 2.0000 | 0.0158 |
| 12035985749054769447 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0141 |
| 4990235495743964474 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0000 |
| 16390669389846266193 | 0.5750 | 0.4250 | 1.0000 | 0.2609 | 0.0176 |
| 9344921060680809828 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0000 |
| 2298610881073559931 | 0.8750 | 0.4250 | 1.0000 | 0.7826 | 0.0168 |
| 13699608824640910734 | 0.2750 | 0.4250 | 0.9500 | -0.2857 | 0.0047 |
| 6653297820399940005 | 0.4250 | 0.4250 | 1.0000 | 0.0000 | 0.0000 |

## 4. Live C2 Results (E/I + iSTDP vs k_wta vs C2ReplayBaseline)

| arm | mean forgetting | std forgetting | 95% LCB forgetting | mean final acc | std final acc |
|---|---:|---:|---:|---:|---:|
| `c2-ei-istdp` (Dale E/I + iSTDP + homeo) | 0.3667 | 0.2627 | 0.2039 | 0.2790 | 0.1035 |
| `c2-kwta` (external k_wta baseline) | 0.8947 | 0.1594 | — | 0.2000 | — |
| `C2ReplayBaseline` (labeled replay ref) | 0.2725 | — | — | 0.6575 | — |

### C2 Per-Seed Breakdown (`c2-ei-istdp`)

| seed | forget_ei | forget_replay | overlap | acc_ei | acc_replay |
|---:|---:|---:|---:|---:|---:|
| 11400787387090631700 | 0.6025 | 0.2725 | 0.1333 | 0.3950 | 0.6650 |
| 4354472259681056811 | 0.5000 | 0.2600 | 0.0667 | 0.4000 | 0.6800 |
| 15755472952027477054 | 0.4000 | 0.2825 | 0.2667 | 0.2000 | 0.6400 |
| 8709157824617902165 | 0.0000 | 0.2650 | 0.1667 | 0.2000 | 0.6700 |
| 1663414443254770792 | 0.3645 | 0.2875 | 0.0333 | 0.2150 | 0.6250 |
| 13063843389554747519 | 0.4000 | 0.2850 | 0.2000 | 0.4000 | 0.6300 |
| 6018100008191616146 | 0.5000 | 0.2800 | 0.1000 | 0.2000 | 0.6400 |
| 17418533352538103977 | 0.8000 | 0.2650 | 0.1333 | 0.4000 | 0.6700 |
| 10372781175081950396 | 0.1000 | 0.2500 | 0.0333 | 0.2050 | 0.7050 |
| 3326474843765397715 | 0.0000 | 0.2775 | 0.1000 | 0.1750 | 0.6500 |

## 5. Recurrent Stability (24 Cells) & Silent-Initialization Stress Test

| arm | completed | sat voids (>0.05) | diverged | max sat frac |
|---|---:|---:|---:|---:|
| `rec+alif` baseline | 0/12 | 0/12 | 12 | 0.0000 |
| `rec+fixed` baseline | 0/12 | 12/12 | 0 | 1.0000 |
| `rec+alif` E/I + iSTDP + homeo | 12/12 | 0/12 | 0 | 0.0000 |
| `rec+fixed` E/I + iSTDP + homeo | 12/12 | 0/12 | 0 | 0.0000 |

### Silent-Initialization Rescue Stress Test (12 Seeds, sub-threshold `v < 1.0`)

| arm | rescued seeds | mean spikes emitted |
|---|---:|---:|
| baseline (no homeostasis) | 0/12 | 0.0 |
| slow homeostasis (`theta_homeo`) | 0/12 | 0.0 |

### Per-Cell Recurrent Grid (`E/I + iSTDP + homeo`)

| cell | arm | seed | completed | mean_rate | sat_frac | silent_frac | deliveries |
|---:|---|---:|---|---:|---:|---:|---:|
| 0 | rec+alif (E/I+homeo) | 11400677161049947156 | true | 0.4083 | 0.0000 | 0.0000 | 289180 |
| 1 | rec+alif (E/I+homeo) | 4354661650558941227 | true | 0.4148 | 0.0000 | 0.0000 | 292420 |
| 2 | rec+alif (E/I+homeo) | 15755355029405398078 | true | 0.4033 | 0.0000 | 0.0000 | 280905 |
| 3 | rec+alif (E/I+homeo) | 8709337319891136597 | true | 0.4010 | 0.0000 | 0.0000 | 276146 |
| 4 | rec+alif (E/I+homeo) | 1663321809400130664 | true | 0.4040 | 0.0000 | 0.0000 | 307833 |
| 5 | rec+alif (E/I+homeo) | 13064085556990765183 | true | 0.4161 | 0.0000 | 0.0000 | 308352 |
| 6 | rec+alif (E/I+homeo) | 6018070046499759250 | true | 0.4017 | 0.0000 | 0.0000 | 289519 |
| 7 | rec+alif (E/I+homeo) | 17418765624369471657 | true | 0.4154 | 0.0000 | 0.0000 | 300233 |
| 8 | rec+alif (E/I+homeo) | 10372750113878465724 | true | 0.4146 | 0.0000 | 0.0000 | 286662 |
| 9 | rec+alif (E/I+homeo) | 3326735153143273683 | true | 0.4186 | 0.0000 | 0.0000 | 310287 |
| 10 | rec+alif (E/I+homeo) | 14727355964222297318 | true | 0.4124 | 0.0000 | 0.0000 | 297471 |
| 11 | rec+alif (E/I+homeo) | 7681340453731291389 | true | 0.3921 | 0.0000 | 0.0000 | 323320 |
| 12 | rec+fixed (E/I+homeo) | 11400677156754979860 | true | 0.2755 | 0.0000 | 0.0000 | 808352 |
| 13 | rec+fixed (E/I+homeo) | 4354661654853908523 | true | 0.2811 | 0.0000 | 0.0000 | 754816 |
| 14 | rec+fixed (E/I+homeo) | 15755355033700365374 | true | 0.2788 | 0.0000 | 0.0000 | 739396 |
| 15 | rec+fixed (E/I+homeo) | 8709337315596169301 | true | 0.2783 | 0.0000 | 0.0000 | 721148 |
| 16 | rec+fixed (E/I+homeo) | 1663321805105163368 | true | 0.2758 | 0.0000 | 0.0000 | 763813 |
| 17 | rec+fixed (E/I+homeo) | 13064085561285732479 | true | 0.2820 | 0.0000 | 0.0000 | 721006 |
| 18 | rec+fixed (E/I+homeo) | 6018070050794726546 | true | 0.2762 | 0.0000 | 0.0000 | 773556 |
| 19 | rec+fixed (E/I+homeo) | 17418765620074504361 | true | 0.2773 | 0.0000 | 0.0000 | 719697 |
| 20 | rec+fixed (E/I+homeo) | 10372750109583498428 | true | 0.2766 | 0.0000 | 0.0000 | 741179 |
| 21 | rec+fixed (E/I+homeo) | 3326735157438240979 | true | 0.2832 | 0.0000 | 0.0000 | 756041 |
| 22 | rec+fixed (E/I+homeo) | 14727355968517264614 | true | 0.2757 | 0.0000 | 0.0000 | 802946 |
| 23 | rec+fixed (E/I+homeo) | 7681340449436324093 | true | 0.2755 | 0.0000 | 0.0000 | 777849 |
