# Chapter 1 — Problem Statement, Motivation, and Contributions

*Game-Theoretic MARL Framework for Managing Unsignalized Intersections in Mixed Traffic: Offline Pre-training with Real-World Scenarios*

## 1.1 Background

Unsignalized intersections — all-way stop, two-way stop, yield-controlled, and uncontrolled junctions — are the urban nodes at which the strongest behavioural heterogeneity in road traffic emerges. Without a centralised right-of-way authority, agents must coordinate access to a shared conflict region by exchanging behavioural cues and resolving the resulting strategic interaction (Markkula et al., 2020). Crash statistics (NHTSA, 2022; ERSO, 2021) consistently attribute 40–60% of intersection-related fatalities to these junctions, with Vulnerable Road Users (VRUs) disproportionately represented.

The arrival of automated vehicles produces a *mixed-autonomy* regime in which the system must coordinate across heterogeneous decision-making layers — AVs, Human-driven Vehicles (HVs), and VRUs (Wu et al., 2021; Schwarting et al., 2019). Classical controllers and end-to-end imitation policies have been shown brittle outside the calibration domain (Ivanovic et al., 2022). Multi-Agent Reinforcement Learning (MARL) has produced strong results on idealised benchmarks (Leurent, 2018; Peng et al., 2021) but still suffers from three coupled problems: a *behavioural-realism gap* between simulator agents and real urban participants, *strategic non-stationarity* in mixed traffic, and the absence of *cross-dataset transfer* (Bahari et al., 2022).

## 1.2 Problem Statement

> **Problem.** Existing RL and MARL approaches to unsignalized intersection management (i) train predominantly in simulators whose agent behavioural models — typically default IDM (Treiber, Hennecke, & Helbing, 2000) and Social Force Model (Helbing & Molnár, 1995) parameter sets — are not calibrated against real-world data; (ii) do not explicitly model the strategic, leader-follower nature of mixed-autonomy interactions, instead assuming cooperative or independent decision-makers; (iii) rely on single-dataset training corpora and therefore overfit to a single sensor stack, geographic region, and traffic culture; and (iv) inadequately represent VRU dynamics, which are critical at unsignalized junctions. As a consequence, learned policies behave unsafely and inefficiently outside their training distribution, including in the real-world settings where AVs must negotiate with unmodelled human strategic intent.

A unified, *cross-dataset* corpus of classified interaction scenarios at unsignalized intersections does not currently exist in a form that is directly replayable into a high-fidelity simulator. Equally, an offline-pre-training regime that exploits such a corpus to seed a game-theoretic MARL policy — before online fine-tuning in a CARLA-SUMO co-simulation with data-calibrated IDM/SFM agents — has not been comprehensively reported. This thesis addresses both gaps simultaneously.

## 1.3 Research Questions

- **RQ1.** Can a unified, dataset-agnostic schema and Scenario Extraction Engine reproducibly mine and classify interaction scenarios (AV-HV, HV-HV, AV-VRU, HV-VRU) at unsignalized intersections from Waymo (Ettinger et al., 2021), Lyft Level 5 (Houston et al., 2021), and Argoverse 2 (Wilson et al., 2021)?
- **RQ2.** Does calibrating IDM and SFM parameters on the extracted scenarios meaningfully reduce the behavioural-realism gap, measured on held-out trajectories?
- **RQ3.** Does formulating the AV-HV-VRU interaction as a *Stackelberg-Markov Game* and pre-training offline on the unified corpus yield safety, efficiency, and comfort improvements over single-stage and cooperative MARL baselines?
- **RQ4.** Do the improvements transfer across datasets and across intersection topologies (4-leg, T-junction, roundabout-adjacent)?

## 1.4 Motivation

### Why unsignalized intersections, mixed traffic, and VRUs

Unsignalized intersections concentrate risk because conflict resolution depends on negotiated yielding rather than centralised arbitration; the *behavioural model* of each participant therefore dominates outcomes (Rasouli & Tsotsos, 2019). Empirical observation confirms this is fundamentally a *game* (Sadigh et al., 2018; Fisac et al., 2019), not an optimisation problem in isolation. The mixed-autonomy transition will last decades (Wu et al., 2021), so the policies deployed must be safe and acceptable to non-AV road users.

### Why offline pre-training on cross-dataset real-world scenarios

Offline RL has matured into a deployable paradigm (Levine et al., 2020; Kumar et al., 2020). Pre-training on real trajectories closes the *behavioural-realism gap*. The three target datasets are deliberately diverse along geography, sensor stack, and annotation style, making their union the ideal corpus for cross-dataset training (Bahari et al., 2022).

### Why a Stackelberg-Markov Game

Real driver-pedestrian and AV-HV interactions are asymmetric: one agent commits first (the *leader*), the other best-responds (the *follower*) (Markkula et al., 2020; Camara et al., 2020). This asymmetry is empirically observable in trajectory data and is a critical inductive bias absent from cooperative MARL such as QMIX, MAPPO, and MADDPG (Rashid et al., 2020; Yu et al., 2022; Lowe et al., 2017).

### Comparison with previous works

The table below positions the thesis against the most influential recent works on unsignalized intersections, RL for AVs, and offline / multi-agent driving research. "✓" = strong support, "◐" = partial, "✗" = absent.

| Reference (APA) | Real-data corpus | Cross-dataset (≥3) | Unsignalized focus | Mixed traffic (AV+HV+VRU) | Calibrated IDM/SFM | Co-sim (CARLA+SUMO) | MARL | Game-theoretic | Offline pre-training | Replayable schema | Open-source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Leurent (2018) — highway-env | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ |
| Wu et al. (2021) — Flow | ✗ | ✗ | ◐ | ◐ | ✗ | ◐ (SUMO only) | ✓ | ✗ | ✗ | ✗ | ✓ |
| Peng et al. (2021) — MetaDrive | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ | ✓ |
| Sadigh et al. (2018) — IRL | ✗ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ |
| Fisac et al. (2019) — hierarchical game | ◐ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Schwarting et al. (2019) — SVO | ◐ | ✗ | ◐ | ✓ | ✗ | ✗ | ◐ | ✓ | ✗ | ✗ | ✗ |
| Bouton et al. (2019) — POMDP | ✗ | ✗ | ✓ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ |
| Liu et al. (2021) — Stackelberg lane change | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| Suo et al. (2021) — TrafficSim (Lyft) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ |
| Igl et al. (2022) — Symphony (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ◐ | ✗ |
| Gulino et al. (2023) — Waymax (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ◐ | ✗ | ✓ | ◐ | ✓ |
| Vinitsky et al. (2022) — Nocturne (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✓ | ✗ | ◐ | ◐ | ✓ |
| Zhang et al. (2023) — InterSim | ◐ | ✗ | ✓ | ✓ | ✗ | ✗ | ◐ | ✗ | ◐ | ✗ | ✗ |
| Rahmani et al. (2024) — Unsignalized AV-HV | ✓ (Lyft, Waymo) | ◐ (2) | ✓ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ |
| **This thesis** | **✓ (Waymo, Lyft, Argoverse 2)** | **✓ (3)** | **✓** | **✓ (AV+HV+VRU)** | **✓** | **✓** | **✓** | **✓ (Stackelberg)** | **✓ (CQL)** | **✓** | **✓** |

No prior work simultaneously delivers cross-dataset scenario unification, data-calibrated behavioural priors, CARLA-SUMO co-simulation, and a game-theoretic MARL formulation with offline pre-training. This combination is the unique contribution of the thesis.

## 1.5 Contributions

- **C1. Cross-dataset library of classified interaction scenarios at unsignalized intersections.** A unified corpus of replayable scenarios mined from WOMD, Lyft Level 5, and Argoverse 2, classified by interaction type (AV-HV, HV-HV, AV-VRU, HV-VRU) and topology (cross, merge, follow, yield), annotated with safety surrogates (PET, TTC, deceleration peaks), and serialised in a single schema (`SEE-Scenario v1`). The library is released as a community benchmark.

- **C2. Scenario Extraction Engine (SEE).** A reproducible six-stage extraction pipeline — map parsing → intersection localisation → trajectory curation → conflict detection → behavioural labelling → unified-schema export — that is dataset-agnostic. SEE generalises and consolidates earlier dataset-specific pipelines (Rahmani et al., 2024) into a single polymorphic implementation covering all three datasets.

- **C3. Data-calibrated IDM and Social Force Model parameter sets.** IDM (car-following + gap-acceptance) and SFM (pedestrian + cyclist) parameters are fitted by trajectory matching against the extracted scenarios. These priors are deployable in any microscopic simulator and quantifiably reduce the simulation-to-reality gap.

- **C4. Integrated CARLA-SUMO co-simulation environment with scenario replay.** A bridge between CARLA's high-fidelity vehicle dynamics and SUMO's microscopic traffic flow is configured so that extracted SEE scenarios can be replayed deterministically while AV agents are controlled by the learned policy. VRUs are spawned with calibrated SFM dynamics.

- **C5. Stackelberg-Markov Game formulation and GT-MARL algorithm.** The unsignalized-intersection problem is formalised as a Stackelberg-Markov Game with role assignment driven by the empirical conflict-time ordering. A two-stage GT-MARL algorithm is proposed: (i) offline pre-training with Conservative Q-Learning (Kumar et al., 2020) on the SEE corpus, and (ii) online fine-tuning with Stackelberg Multi-Agent PPO with opponent-modelling.

- **C6. Comprehensive evaluation methodology.** A multi-axis protocol covering safety (PET, TTC, conflict rate, hard-brake rate), efficiency (throughput, delay, success rate), comfort (jerk, RMS acceleration), and social acceptability (VRU yielding, SVO alignment), with statistical tests, ablations, and cross-dataset transfer experiments.

- **C7. Empirical evidence.** A demonstration that the proposed framework outperforms five strong baselines on a held-out, cross-dataset test set, with ablations confirming the additive contributions of cross-dataset scenarios, calibrated priors, and the Stackelberg structure.
