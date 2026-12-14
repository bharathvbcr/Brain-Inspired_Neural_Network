<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/png/logo-dark@900.png">
    <img src="assets/png/logo@900.png" alt="BINN" width="360">
  </picture>
</p>

# BINN

<p align="left">
  <a href="https://binn.vbcr.dev/"><img src="https://img.shields.io/badge/website-binn.vbcr.dev-EC4899?style=flat&logo=safari&logoColor=white" alt="Live Website"></a>
  <img src="https://img.shields.io/badge/architecture-Rust_8--Crate_Workspace-orange" alt="Architecture">
  <img src="https://img.shields.io/badge/learning-non--backprop_local_STDP-purple" alt="Learning">
</p>

**Brain-Inspired Neural Network Substrate** — a from-scratch Rust research instrument and simulation engine for testing one falsifiable question:

> Can a sparse-assembly, locally learned, event-driven network learn competitively **without backpropagation**?

<p>
  <a href="https://binn.vbcr.dev/"><strong>Explore the Live Interactive Simulation Showcase (binn.vbcr.dev) &rarr;</strong></a>
</p>

BINN is not a product or neuromorphic deployment framework. It is an exact, deterministic software instrument built with preregistered kill-gates to isolate the computational capabilities and limits of biological learning primitives.

**New to the experiments?** Start with the [study notes](docs/STUDY_NOTES.md): a biology-first explanation of spikes, learning, readouts, controls, and the latest Wave 29 results, without heavy mathematics.

Prefer to explore visually? Open the [interactive study lab](docs/study-lab.html) or the [experiment map](docs/diagrams/experiment-path.html). The lab includes animated teaching examples and the actual Wave 29 results, and works offline.

---

## 1. System Architecture

BINN organizes biological principles into a tightly coupled hierarchy spanning from single-compartment dynamics up to multi-area network assemblies and experiment harnesses:

```mermaid
flowchart TD
    subgraph Data["L6: Data & Encoding"]
        Input[Continuous / Temporal Stream] --> Encoders[Fixed Encoders: Rate / Latency / Pop]
        Encoders --> SpikeEvents[Timestamped Spike Events]
    end

    subgraph SimulationEngine["L3: Event-Driven Substrate (binn-engine)"]
        SpikeEvents --> TimingWheel["Hierarchical Timing Wheel (O(1) Queue)"]
        TimingWheel --> CSR["CSR / CSC Graph Routing"]
        CSR --> Neurons["Multi-Compartment Dendritic LIF Cells"]
    end

    subgraph AreaDynamics["L4: Assembly Dynamics (binn-areas)"]
        Neurons --> kWTA["k-WTA Lateral Inhibition (Target Sparsity k/N)"]
        kWTA --> Assemblies["Assembly Formation (project / associate)"]
    end

    subgraph PlasticityEngine["L5: Online Learning (binn-learn)"]
        Assemblies --> Traces["Synaptic STDP Eligibility Traces e_ij(t)"]
        RewardMod["Neuromodulator / Credit Signal M_j(t)"] --> ThreeFactor["Three-Factor Rule: Δw = η · e · M - λ · w"]
        Traces --> ThreeFactor
        ThreeFactor --> SynapseUpdate["O(1) Sequence Memory Weight Update"]
        SynapseUpdate --> CSR
    end

    subgraph Harness["L7: Experiment Harness (binn-lab)"]
        Assemblies --> Decoders["Fixed Decoders / Readout Audit"]
        Decoders --> Gates["Preregistered Verification Gates (G2–G5)"]
    end
```

---

## 2. Core Architectural Components

### A. Multi-Compartment Dendritic LIF Neuron (`binn-engine::Cell`)

Each neuron consists of an adaptive somatic compartment $v(t)$, an adaptive somatic threshold $\theta(t)$, and $K=4$ independent dendritic branches $v_{\text{dend}}[i](t)$:

```mermaid
flowchart LR
    subgraph SynapticInputs["Synaptic Event Impulses"]
        In0["Synapse on Branch 0"] --> Dend0["Branch 0: v_dend[0]"]
        In1["Synapse on Branch 1"] --> Dend1["Branch 1: v_dend[1]"]
        InK["Synapse on Branch K"] --> DendK["Branch K: v_dend[K]"]
    end

    subgraph CellSoma["Soma Dynamics"]
        Dend0 -->|Coupling g_c| Soma["Soma: dv/dt = -v + Σ g_c(v_dend - v)"]
        Dend1 -->|Coupling g_c| Soma
        DendK -->|Coupling g_c| Soma
        AdaptiveThresh["Adaptive Threshold θ(t)"] -.->|Comparison v >= θ| Comparator{"Spike Threshold"}
        Soma --> Comparator
    end

    Comparator -->|Yes| Fire["Emit Spike Event (Tick, CellId)"]
    Fire -->|Reset v = 0, Jump θ += Δθ| Reset["Soma Reset (Dendrites Preserved)"]
```

#### Differential Equations:
$$\tau_d \frac{d v_{\text{dend}}[i]}{dt} = -v_{\text{dend}}[i] + I[i]$$
$$\tau_m \frac{dv}{dt} = -v + \sum_{i=1}^K g_c \left( v_{\text{dend}}[i] - v \right)$$
$$\tau_\theta \frac{d\theta}{dt} = -(\theta - \theta_{\text{rest}})$$

- **Analytical Lazy Evaluation:** Sub-threshold dynamics are evaluated analytically when an event touches the cell ($O(1)$ per event), incurring zero compute overhead for silent neurons.
- **Impulse Deposition:** Synapses deposit charge directly into target dendritic branches; supralinear dendritic coincidence is supported via $\sum \max(0, v_{\text{dend}}[i])^2$.
- **Spike Reset:** Somatic spikes reset only the soma ($v \leftarrow 0.0, \theta \leftarrow \theta + \Delta\theta$), preserving dendritic branch potentials across emission.

---

### B. Areas, Assemblies & $k$-WTA Lateral Inhibition (`binn-areas`)

Neurons are partitioned into contiguous populations called **Areas**. An Area restricts maximum concurrent firing to $k$ neurons through lateral inhibition, enforcing strict activity sparsity ($\approx k/N$):

```mermaid
flowchart TD
    subgraph InputAssembly["Source Area / Assembly A"]
        A_spikes["Active Neurons (k winners)"]
    end

    subgraph Projection["Synaptic Projection"]
        A_spikes -->|Sparse CSR Weights + Delays| DendriticDrive["Dendritic Deposition on Area B"]
    end

    subgraph TargetArea["Target Area B (Capacity N)"]
        DendriticDrive --> RawScores["Somatic Potentials / Scores"]
        RawScores --> SelectTopK["k-WTA Selection: O(N) select_nth_unstable_by"]
        SelectTopK --> Winners["k Winners Take All"]
        SelectTopK --> Muted["(N - k) Neurons Muted (θ = ∞)"]
    end

    Winners --> AssemblyB["Assembly B Formed (k members)"]
    AssemblyB -.->|Hebbian associate| Recurrent["Potentiate A <-> B Synapses"]
```

- **Hard $k$-WTA:** Fast $O(N)$ partial selection partitioning top-$k$ scores with deterministic tie-breaking (highest potential $\to$ lowest `CellId`).
- **Soft / Annealed $k$-WTA:** Probabilistic winner selection via $\text{softmax}(s_i / T)$ for temperature-annealed training.
- **Assembly Calculus:** High-level graph operations `project(src, dst)` and `associate(a, b)` model compositional neural assemblies.

---

### C. Online Three-Factor Local Plasticity (`binn-learn`)

Synaptic updates require zero backpropagation through time (BPTT), maintaining **$O(1)$ resident memory in sequence length**:

$$\Delta w_{ij} = \eta \cdot e_{ij}(t) \cdot M_j(t) - \lambda \cdot w_{ij}$$

```mermaid
flowchart LR
    PreSpike["Pre-synaptic Spike (Cell i)"] --> STDP{"STDP Kernel Pairing"}
    PostSpike["Post-synaptic Spike (Cell j)"] --> STDP
    STDP --> Trace["Eligibility Trace: de_ij/dt = -e_ij/τ_e + STDP(Δt)"]

    Trace --> WeightUpdate["Weight Delta: Δw = η · e_ij · M_j - λ · w_ij"]
    Modulator["Neuromodulator / Feedback M_j(t)"] --> WeightUpdate
    WeightUpdate --> SynapticWeight["Updated Synaptic Weight w_ij"]
```

- **Eligibility Traces ($e_{ij}$):** Synaptic pre/post coincidence triggers exponential decay eligibility traces without global coordination. Reverse CSC indexes enable $O(\text{fan-in})$ postsynaptic lookups.
- **Third Factor ($M_j$):** Global scalar reward, vector Direct Feedback Alignment (DFA), or REINFORCE feedback signals.
- **Selective Weight Decay:** Applied only to synapses with active eligibility ($|e_{ij}| > 10^{-8}$) to avoid baseline weight erosion during quiescence.

---

### D. Event-Driven Simulation & Timing Wheel (`binn-engine::TimingWheel`)

```mermaid
flowchart TD
    subgraph TimingWheelStructure["Hierarchical 8-Level Timing Wheel"]
        L0["Level 0: 256 Ticks (1 Tick/Slot)"]
        L1["Level 1: 65,536 Ticks (256 Ticks/Slot)"]
        L7["... Level 7: Full u64 Time Horizon"]
    end

    Bitmask["Occupancy Bitmask (32 x u64 words)"] -->|"trailing_zeros acceleration"| L0
    Insert["Schedule Event at Tick t"] -->|"O(1) Hash Insert"| TimingWheelStructure
    L0 -->|"O(1) Cascade"| Pop["Pop Earliest Event Batch"]
    Pop --> BatchExecute["Execute Spikes at Current Tick"]
```

- **Bitmask Acceleration:** 32-word `u64` bitmask eliminates pointer-chasing scans over empty bucket deques.
- **Activity $\propto$ Compute:** Idle cells incur zero processing time; total work scales with active spike events.

---

## 3. The Research Bet & What Happened

### The Core Hypothesis
The central thesis was that compartmental LIF cells, sparse $k$-WTA assemblies, and online three-factor plasticity could match gradient-based learning on temporal sequence benchmarks without backward unrolls.

<!-- BEGIN LEDGER -->
<!-- Generated from claims/ledger.toml (sha256:25382a26cdeb) by scripts/sync_claim_ledger.py. Do not edit by hand. -->

### What the Experiments Found (Ledger-Verified Confirmatory Claims)

Every number below is generated from [`claims/ledger.toml`](claims/ledger.toml) and verified in CI against an attested preregistration commit, an in-repo manifest/analyser, and an explicit confidence interval or bound.

| Claim | Verified Result | Confidence Interval / Bound | Provenance & Verification |
|---|---|---|---|
| **Broadcast ±1 Three-Factor Insufficiency (Gate G2 / C1 Lead Negative)**<br>Broadcast ±1 scalar reward stays at chance on both repaired dense-LIF forward graphs; survives the silent-init repair unchanged. | **0.5000** FF / **0.5100** Rec (`FAIL`, `c1-match-6f6000f148f7d30c`, n=20) | 95% gap LCB **0.0000** (FF) / **−0.0192** (Rec) vs 0.50 bar | Prereg: [`PREREG_2026-08-25_MATCHED_ARCH_RERUN_ON_BOTH_FORWARDS.md`](results/PREREG_2026-08-25_MATCHED_ARCH_RERUN_ON_BOTH_FORWARDS.md) (`c57a749`)<br>Report: [`RESULT_2026-08-25_MATCHED_ARCH_RERUN.md`](results/RESULT_2026-08-25_MATCHED_ARCH_RERUN.md)<br>Verify: `cargo run --locked --release -p binn-lab --bin c1 -- --matched-arch --config-hash c1-match-6f6000f148f7d30c` |
| **Matched DFA & Matched RL Controls (Post-Repair Dense-LIF)**<br>Graded feedback alignment and REINFORCE × frozen B_i pass on repaired spiking forwards (disclose broadcast-graded 0.9975; EventProp reversed to PASS 0.8900/0.9450). | DFA **0.9925** FF / **0.9875** Rec (`PASS`); RL **0.9950** FF / **0.9812** Rec (`PASS`, n=20) | 95% gap LCB **0.9689** (DFA, `c1-dfa-f79c01ea36fe27d7`) / **0.9765** (RL, `c1-rl-d35e13c758e522f8`) | Prereg: [`PREREG_2026-08-25_MATCHED_ARCH_RERUN_ON_BOTH_FORWARDS.md`](results/PREREG_2026-08-25_MATCHED_ARCH_RERUN_ON_BOTH_FORWARDS.md) (`c57a749`)<br>Report: [`RESULT_2026-08-25_MATCHED_ARCH_RERUN.md`](results/RESULT_2026-08-25_MATCHED_ARCH_RERUN.md)<br>Verify: `cargo run --locked --release -p binn-lab --bin c1 -- --matched-dfa --config-hash c1-dfa-f79c01ea36fe27d7` |
| **SHD Temporal Attention Readout Gain over Rate Readout (Anchor)**<br>Full-sequence self-attention readout over feedforward LIF spikes clears 0.80 on 12/12 anchor seeds and sustains +0.1275 gain across 32 seeds. | **0.8320** (`+0.1258`, 12/12 ≥ 0.80); **0.8332** (`+0.1275` at n=32, glibc fleet, BPTT) | Intact gain **+0.1275 [+0.1228, +0.1322]** (95% paired bootstrap CI, n=32) | Prereg: [`PREREG_2026-08-27_THE_MECHANISM_ACROSS_THE_DESIGN_SPACE.md`](results/PREREG_2026-08-27_THE_MECHANISM_ACROSS_THE_DESIGN_SPACE.md) (`d4a64f7`)<br>Report: [`DID_INTERVALS_2026-09-29.md`](results/DID_INTERVALS_2026-09-29.md)<br>Verify: `python3 scripts/did_confidence_intervals.py` |
| **SHD Anchor Temporal-Order Dependence (Bin-Shuffled Share & DiD)**<br>Destroying temporal order removes 94.5% of the anchor gain (post-hoc share with paired bootstrap CI; replaces retired n=12 96% figure). | **94.5%** of intact gain lost under bin-shuffling (`DiD +0.1205`, 32/32 seeds) | Share **90.9%–97.9%**, DiD **+0.1205 [+0.1142, +0.1267]** (95% paired bootstrap CI, n=32) | Prereg: [`PREREG_2026-08-27_THE_MECHANISM_ACROSS_THE_DESIGN_SPACE.md`](results/PREREG_2026-08-27_THE_MECHANISM_ACROSS_THE_DESIGN_SPACE.md) (`d4a64f7`)<br>Report: [`AMENDMENT_2026-09-29_THE_CLAIM_IS_WHERE_THERE_IS_A_GAIN_TO_LOSE.md`](results/AMENDMENT_2026-09-29_THE_CLAIM_IS_WHERE_THERE_IS_A_GAIN_TO_LOSE.md)<br>Verify: `python3 scripts/did_confidence_intervals.py --share` |
| **SHD Spike-Dropout Robustness (Wave 29, 90% Spike Destruction)**<br>Destroying 90% of spikes hurts the rate readout (−0.1112) more than attention (−0.0646), confirming the mechanism does not run through spike counts. | DiD **−0.0467** (attention gain grows 0.1193 → 0.1659 at p90, Apple libm, n=12) | Seed DiD span **[−0.0795, −0.0172]** (H29-1: 12/12 < +0.03; H29-2: 11/12 < −0.03) | Prereg: [`PREREG_2026-09-07_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md`](results/PREREG_2026-09-07_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md) (`20b7a20`)<br>Report: [`RESULT_2026-09-09_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md`](results/RESULT_2026-09-09_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md)<br>Verify: `python3 scripts/aws/analyse_wave29.py results/shd_attention_wave29_local` |

### Exploratory & Unpreregistered Findings (Quarantined)

The entries below are **not** confirmatory claims: they lack preregistered attestation and/or confidence intervals and are explicitly quarantined until next-wave preregistered runs complete.

| Exploratory Track | Status Badge | Observed Figures (Unpreregistered) | Source & Quarantine Notice |
|---|---|---|---|
| **Live k-WTA Transfer Barrier (v13–v24)**<br>Transferring continuous credit rules to event-driven k-WTA architectures stalls; historical 0.51 gap estimate is retired. | `EXPLORATORY` | Severe accuracy drop under hard k-WTA & muted thresholds (v13–v24) | Report: [`CODE_FIRST_TRANSFER_STATUS.md`](results/CODE_FIRST_TRANSFER_STATUS.md)<br>Run: `cargo run --locked --release -p binn-lab --bin c1 -- --config-hash c1-118207fbc3eaba53` |
| **Post-G2 Overrides: G3 Continual Forgetting (C2) & G4 Scaling (R2)**<br>Exploratory post-G2 branches; no confidence intervals computed yet — governed by draft next-wave G3/G4 preregistrations. | `EXPLORATORY` | G3 `FAIL` (local forgetting 0.8948 vs replay 0.2725, n=10); G4 `NO-GO` (slope −0.1924, n=8) | Report: [`c2_g3.md`](results/c2_g3.md)<br>Run: `cargo run --release -p binn-lab --bin c2 -- --enable-c2 --out results/c2_g3.md` |
| **Sleep-Provenance Consolidation (U21 / binn-learn::consolidation)**<br>Unpreregistered exploratory post-G2 override without CIs; quarantined until spiking U21 preregistered controls complete. | `EXPLORATORY` | 0.0000 mean forgetting, 1.0000 final mean accuracy vs 0.8000 / 0.2000 FIFO replay (n=10) | Report: [`u21_consolidation.md`](results/u21_consolidation.md)<br>Run: `cargo run --release -p binn-lab --bin extensions -- --enable-u21` |
| **Weight-Space Programming & Direct Synaptic Synthesis**<br>Unpreregistered diagnostic & zero-gradient surgery without CIs; original probe manifest scratch/binn_wsp_probe/Cargo.toml is absent from repository. | `EXPLORATORY` | 0/150 trained .weights; c1-spike-s 0.4700→0.9887; C3 D*=3→8; C2 forgetting 0.8948→0.1760 | Report: [`WEIGHT_SPACE_PROGRAMMING.md`](results/WEIGHT_SPACE_PROGRAMMING.md)<br>Unpreregistered exploratory report; cited probe manifest scratch/binn_wsp_probe/Cargo.toml is absent from the repository. |

### Next-Wave Preregistration Governance (`draft`)

8 next-wave tracks are registered in `draft` state in [`claims/ledger.toml`](claims/ledger.toml) and blocked from confirmatory promotion until all pre-commit checklist items are checked and attested by a git commit:

- `g2_controls` (`draft`): Next-wave Gate G2 (C1) strengthened controls on non-saturated headroom task
- `g3_controls` (`draft`): Next-wave Gate G3 (C2) continual learning controls with confidence intervals
- `g4_controls` (`draft`): Next-wave Gate G4 (R2) multi-area scaling controls
- `g5_controls` (`draft`): Next-wave Gate G5 efficiency and activity-vs-compute controls
- `u21_spiking_controls` (`draft`): Next-wave spiking U21 sleep-provenance consolidation controls
- `wsp_next_wave` (`draft`): Next-wave Weight-Space Programming confirmatory study with in-repo harness
- `shd_delays` (`draft`): [PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md](results/PREREG_2026-11-08_ATTENTION_ON_THE_DELAY_SUBSTRATE.md) — Attention read-out on the learned-delay substrate (DCLS)
- `shd_fast_numerics` (`draft`): [PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md](results/PREREG_2026-11-11_FAST_NUMERICS_BRIDGE.md) — Fast-numerics bridge: --numerics blas vs exact at the SHD anchor (n=24)
<!-- END LEDGER -->

---

## 4. Workspace Architecture

Strict upward crate dependency: `lab → data → learn → areas → engine → core`.

```mermaid
graph BT
    Core["binn-core (L2: Numerics, CSR/CSC, SIMD, RNG)"]
    Engine["binn-engine (L3: Timing Wheel, LIF Cells, Events)"]
    Areas["binn-areas (L4: k-WTA, Assemblies, Wiring)"]
    Learn["binn-learn (L5: 3-Factor Plasticity, Baselines)"]
    Data["binn-data (L6: Fixed Encoders/Decoders, Datasets, Metrics)"]
    Lab["binn-lab (L7: Harness, Gates, Config Hashes, Logging)"]

    Core --> Engine
    Core --> Data
    Engine --> Areas
    Engine --> Learn
    Areas --> Learn
    Areas --> Lab
    Learn --> Lab
    Data --> Lab
```

| Crate | Layer | Purpose |
|---|---|---|
| [`binn-core`](binn-core/) | L2 | Numeric foundation: SoA buffers, CSR/CSC sparse graphs, ChaCha12 RNG, SIMD vectorization, associative scans |
| [`binn-engine`](binn-engine/) | L3 | Event-driven simulation engine: 8-level timing wheel, multi-compartment LIF cells, synapse tables |
| [`binn-areas`](binn-areas/) | L4 | Cortical populations: $k$-WTA competition, Assembly Calculus (`project`, `associate`), wiring priors |
| [`binn-learn`](binn-learn/) | L5 | Online 3-factor plasticity ($\Delta w = \eta e M - \lambda w$), STDP eligibility, DFA/e-prop/BPTT reference baselines |
| [`binn-data`](binn-data/) | L6 | Fixed rate/latency/population encoders/decoders, SHD dataset framing, disjoint work accounting metrics |
| [`binn-lab`](binn-lab/) | L7 | Experiment runners, multi-seed statistical harnesses, config hashes, verification gates |

---

## 5. Status & Gate Verification

| Gate | Result | Metric / Hash | Scientific Verdict |
|---|---|---|---|
| **G2 (C1 Crux)** | **FAIL** | `c1-118207fbc3eaba53` | Local 3-factor / assembly learning stayed near chance; matched gradient reference passed |
| **Matched DFA** | **PASS** | `c1-dfa-f79c01ea36fe27d7` | Accuracy **0.9925**, Gap LCB **0.9689** (disclose broadcast-graded **0.9975**) |
| **Matched RL** | **PASS** | `c1-rl-d35e13c758e522f8` | Accuracy **0.9950**, Gap LCB **0.9765** (REINFORCE × frozen $B_i$) |
| **G3 (C2 Continual)** | **FAIL** | Local forgetting 0.8948 vs replay baseline 0.2725 | Plasticity alone does not prevent catastrophic forgetting without replay |
| **G4 (R2 Scaling)** | **NO-GO** | Degrading curve (slope −0.1924 vs ln(#areas)) | Area composition does not compound accuracy without hierarchy |
| **SHD Attention Readout** | **0.8320 (12/12 $\ge$ 0.80)** | Waves 1–29, $n=12$ at the anchor, 0 voided | Headline **0.8320** (+0.1258 over rate readout; **0.8332**/+0.1275 at $n=32$). Mechanism is **temporal order** (+0.1337 shuffle drop at $n=12$, **+0.1347 in 32/32**), and it **runs through position** (−0.0752), **has a timescale** ($\tau_{1/2}$ = **261 ms**) and **does not run through spike counts** — destroying 90% of spikes leaves the advantage intact and in fact **grows** it (DiD **−0.0467**, 11/12, wave 29 on Apple libm) |
| **Weight-Space Programming** | **DIAGNOSTIC & SURGERY** | [`WEIGHT_SPACE_PROGRAMMING.md`](results/WEIGHT_SPACE_PROGRAMMING.md) | Direct weight-space synthesis & repair across C1 ($0.47 \to 0.99$), C2 ($0.89 \to 0.18$ forgetting), C3 ($D^* = 3 \to 8$), and SHD/Attention |

---

## 6. Quick Start

```bash
cd binn

# 1. Build, run unit & integration tests, check global constraints (GC1-GC7)
cargo test --locked --workspace
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
./scripts/gc_checks.sh

# 2. Run C1 / Gate G2 Quick Pilot (diagnostic only)
cargo run --locked --release -p binn-lab --bin c1 -- --quick

# 3. Replay exact scientific hashes
# Matched broadcast ±1 (FAIL):
cargo run --locked --release -p binn-lab --bin c1 -- --matched-arch \
  --config-hash c1-match-6f6000f148f7d30c

# Matched DFA (PASS):
cargo run --locked --release -p binn-lab --bin c1 -- --matched-dfa \
  --config-hash c1-dfa-f79c01ea36fe27d7

# Matched RL (PASS):
cargo run --locked --release -p binn-lab --bin c1 -- --matched-rl \
  --config-hash c1-rl-d35e13c758e522f8

# Canonical C1 / Gate G2 Replay:
cargo run --locked --release -p binn-lab --bin c1 -- \
  --config-hash c1-118207fbc3eaba53 --out results/c1_g2_replay.md
```

---

## 7. Experiment Inventory & Overrides

| Binary | Gate | Status | Description |
|---|---|---|---|
| `c1` | G2 | Default | Primary crux: local assembly learning vs matched gradient/DFA/RL references |
| `credit-assignment` | — | Default | Exact-forward matched/RPE/e-prop/DFA repreregistration sweep |
| `c2` | G3 | Opt-in | Class-incremental learning and catastrophic forgetting |
| `c3` | — | Opt-in | Multi-layer credit assignment depth analysis |
| `c3-production` | — | Opt-in | Production-engine C3 v2 depth sweep |
| `r1` | — | Opt-in | Multi-area composition sweep |
| `r2` | G4 | Opt-in | Scaling curve vs area count |
| `extensions` | — | Opt-in | U21 consolidation, U22 pruning, U23 resting-state diagnostics |
| `efficiency` | G5 | Opt-in | Activity-vs-compute accounting & reset barrier headroom |

### Post-G2 Overrides (Explicit Flags Required)
G2 FAIL is permanent. Running downstream experiments requires explicit opt-in flags:
```bash
cargo run --release -p binn-lab --bin c2 -- --enable-c2 --out results/c2_g3.md
cargo run --release -p binn-lab --bin c3 -- --enable-c3 --out results/c3_credit_depth.md
cargo run --release -p binn-lab --bin r1 -- --enable-r1 --out results/r1_composition.md
cargo run --release -p binn-lab --bin r2 -- --enable-r2 --out results/r2_scaling.md
```

---

## 8. Performance & Systems Benchmarks (Waves 1–4)

All simulation, plasticity, and GPU substrate hot paths undergo continuous profiling and 5-round interleaved ABBA benchmarking (`pre -> post -> post -> pre -> pre -> post...`) against verified bit-exact baselines on the reference host (Apple M5 Pro, 64 GB unified memory). See [`results/PERF_AUDIT_2026-11-02_WAVES_1_3.md`](results/PERF_AUDIT_2026-11-02_WAVES_1_3.md) for full Wave 1–4 audit provenance.

| Target Subsystem | Metric / Workload | Pre-Optimization | Post-Wave-4 | Speedup (Min-of-5) | Memory / Invariant Impact |
|---|---|---:|---:|---:|---|
| **End-to-End Simulation** | `c1 --micro` ($N=10\text{k}$ cells, $2.57\text{M}$ syn) | $844.0\text{ ms}$ (pre-W1)<br>$260.0\text{ ms}$ (pre-W4) | **$104.3\text{ ms}$** ($92.4\text{ ms}$ cond) | **$\sim 8.1\times$ cumulative**<br>($2.49\times\text{–}2.67\times$ Wave 4) | $185.4\text{ MB}$ RSS (**$-8.4\text{ MB}$ vs pre-W3**); 100% bit-exact JSON replay |
| **Lazy Engine Reset** | `Engine::reset_state` ($N=10\text{k}$, 64 dirty) | $10.23\text{ }\mu\text{s}$ | **$0.113\text{ }\mu\text{s}$** | **$90.57\times$** ($93.45\times$ med) | Lazy-armed `O(D)` dirty-cell tracking; zero one-shot engine allocs |
| **SHD ALIF Training** | `ShdAlifArm` FF / Rec ($700\times 128, T=100$) | $178.6\text{ ms}$ / $299.1\text{ ms}$ | **$4.06\text{ ms}$ / $29.3\text{ ms}$** | **$43.96\times$ / $10.22\times$** | Factored 1D eligibility traces + active-channel sparse scans |
| **Metal Multi-Tick GPU** | 64-tick recurrent SpMV+LIF ($N=4\text{k}..16\text{k}$) | $38.0\text{ ms}$ / $54.5\text{ ms}$ | **$1.08\text{ ms}$ / $2.88\text{ ms}$** | **$35.25\times$ / $18.93\times$** | 1 `MTLComputeCommandEncoder` + 1 `MTLCommandBuffer` (`uploads=1, syncs=1`) |
| **SHD e-prop / Eval** | 700-ch e-prop kernel / `temporal-sensitivity` | $102.6\text{ ms}$ / $1,205.9\text{ ms}$ | **$11.8\text{ ms}$ / $507.0\text{ ms}$** | **$8.72\times$ / $2.38\times$** | Channel-major active-sparse scans + forward-only matched-arm eval |
| **Metal Single-Pass LIF** | Fused packed-spike + LIF ($N=50\text{k}$) | $3.48\text{ ms}$ | **$0.90\text{ ms}$** | **$3.88\times$** ($1.21\times$ med) | Single-pass `fused_spikes_lif` eliminates intermediate current DRAM pass |
| **Synaptic Delay Query** | `Engine::max_synaptic_delay` (500k syn) | $153.1\text{ }\mu\text{s}$ | **$0.25\text{ ns}$** | **$\sim 606,000\times$** | $O(1)$ atomic delay caching; eliminates $7.4\text{ GB}$ DRAM reads/run |

---

## 9. Offline Viewer & Figures

```bash
# Export trace from C1 run to JSONL
cargo run -p binn-lab --bin c1 -- --quick --export-trace results/c1_trace.jsonl

# Open the self-contained interactive viewer in your browser
open results/viewer.html

# Render vector paper figures (uses pure Rust plotters, no Python/matplotlib)
cargo run --locked --release -p binn-lab --features plots --bin paper-figures -- \
  --out results/runs/2026-07-23-paper-hard-both/figures
```

---

## 10. Global Architectural Constraints (CI Enforced)

All code adheres to strict global constraints verified by `.github/workflows/ci.yml` and `scripts/gc_checks.sh`:

| ID | Constraint | Enforcement |
|---|---|---|
| **GC1** | **No Autograd on Production Path** | Zero backpropagation graphs or dense matmuls in `binn-engine`, `binn-areas`, or `binn-learn` production paths. |
| **GC2** | **Zero External ML Frameworks** | No `torch`, `candle`, or `tensorflow` dependencies. |
| **GC3** | **Bit Determinism** | Bit-identical results for identical PRNG seeds across identical platforms. |
| **GC4** | **Fixed Input Encoders** | Encoders are fixed functions; zero learned autodiff front-ends. |
| **GC5** | **Benchmark Coverage** | All hot simulation paths have compiling Criterion benchmarks. |
| **GC6** | **Zero Undocumented Unsafe** | `#![deny(unsafe_code)]` or mandatory architectural justification. |
| **GC7** | **Activity Sparsity Logging** | Firing activity ratio ($\le k/N$) must be logged for every run. |

---

## 11. Documentation Index

Root holds five documents; everything else lives under `results/`,
`hybrid-results/`, or `docs/`.

**Study guide** — [Understanding BINN experiments from scratch](docs/STUDY_NOTES.md): biological comparisons, an example walkthrough, the Wave 29 result, and self-check questions.

**Root**

- [`BINN_Agent_Build_Spec_v8.md`](BINN_Agent_Build_Spec_v8.md) — the specification; the only one the code cites
- [`BINN_HYBRID_PROTOCOL.md`](BINN_HYBRID_PROTOCOL.md) — the successor line (H0 `HYBRID_NO_GO`); its evidence is under `hybrid-results/`, never `results/`
- [`CLAUDE.md`](CLAUDE.md) / `AGENTS.md` — agent workspace guide (one file, two names)

**Record** — [`results/INDEX.md`](results/INDEX.md) is generated by `scripts/build_results_index.py` and is the entry point. Read a retired document only through the document that retired it; the index says which.

- [`results/PERF_AUDIT_2026-11-02_WAVES_1_3.md`](results/PERF_AUDIT_2026-11-02_WAVES_1_3.md) — 5-round interleaved ABBA performance audit across Waves 1–4 ($\sim 8.1\times$ process / $9.1\times$ condition cumulative end-to-end acceleration, $10\times\text{–}44\times$ SHD mega-kernels, $19\times\text{–}35\times$ multi-tick Metal GPU fusion, $\sim 606,000\times$ delay query speedup)
- [`results/WEIGHT_SPACE_PROGRAMMING.md`](results/WEIGHT_SPACE_PROGRAMMING.md) — weight-space reading and zero-gradient surgery analysis
- [`results/POST_G2_BUILD.md`](results/POST_G2_BUILD.md) — post-G2 engineering build and verified units (U14–U25)
- [`results/PAPER_DRAFT.md`](results/PAPER_DRAFT.md) — paper prose draft
- [`results/PAPER_GAPS_2026-08-29.md`](results/PAPER_GAPS_2026-08-29.md) — what stands between the package and submission
- [`results/TODO_2026-08-07_OPEN_WORK.md`](results/TODO_2026-08-07_OPEN_WORK.md) — open work, by blocking order; §9 holds external reading and candidate experiments
- [`results/SUMMARY_2026-08-22_CAMPAIGN_AND_RECORD_REPAIR.md`](results/SUMMARY_2026-08-22_CAMPAIGN_AND_RECORD_REPAIR.md) — the 2026-08-19→22 record: 720 cells across ten waves, four withdrawn results
- [`results/PUBLISHABLE_CLAIMS.md`](results/PUBLISHABLE_CLAIMS.md), [`results/PAPER_RESULTS_TABLE.md`](results/PAPER_RESULTS_TABLE.md) — claim ladder and results table; both **retired in part** by the 2026-08-25 matched-architecture re-run, read their banners first

**Archive** — [`docs/archive/genesis/`](docs/archive/genesis/README.md): the v1–v7 planning lineage that produced Spec v8, and two chatbot literature reviews. Not evidence; do not cite.

---

## License & Acknowledgements

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option. See [NOTICE](NOTICE) for full scientific and baseline attributions:

- **[Thvnvtos/SNN-delays](https://github.com/Thvnvtos/SNN-delays)** (*Hammouamri, Khalfaoui-Hassani, & Masquelier, ICLR 2024*) — Published delayed-SNN reference baseline on SHD.
- **Spiking Heidelberg Digits (SHD)** (*Cramer, Stradmann, Schemmel, & Zenke, IEEE TNNLS 2020*, [Zenke Lab](https://compneuro.net/)) — Primary spiking audio benchmark dataset.
- **Local Credit-Assignment Foundations** — Inspired by *e-prop* (*Bellec et al., Nature Communications 2020*), *Direct Feedback Alignment* (*Nøkland, NeurIPS 2016*), and *SuperSpike* (*Zenke & Ganguli, 2018*).
