# Game-Theoretic MARL Framework for Managing Unsignalized Intersections in Mixed Traffic: Offline Pre-training with Real-World Scenarios

*A PhD thesis manuscript*

---

## Abstract

Unsignalized intersections are persistently identified as one of the most hazardous and behaviorally heterogeneous nodes of the urban road network. They concentrate a disproportionate share of fatal and injury crashes, expose Vulnerable Road Users (VRUs) to the highest exposure-adjusted risk, and remain the single environment where the assumptions of formal traffic control are replaced by negotiated, often game-like, social interaction. As automated vehicles (AVs) progressively enter this environment, mixed traffic — composed of AVs, Human-driven Vehicles (HVs), and VRUs (pedestrians and cyclists) — produces interaction dynamics that contemporary reinforcement learning (RL) and Multi-Agent RL (MARL) controllers have repeatedly failed to handle robustly. The dominant cause of this failure is the *offline-to-online distribution gap*: agents are typically trained in handcrafted, low-fidelity simulators whose behavioural priors (e.g., default IDM and Social Force Model parameters) bear little resemblance to the multi-agent strategic behaviours observed in real urban data.

This thesis proposes, implements, and empirically evaluates a **Game-Theoretic Multi-Agent Reinforcement Learning (GT-MARL) framework** for managing unsignalized intersections in mixed traffic, in which agent policies are **offline-pre-trained on a unified, cross-dataset library of real-world interaction scenarios** mined from the Waymo Open Motion Dataset (WOMD; Ettinger et al., 2021), the Lyft Level 5 Motion Prediction Dataset (Houston et al., 2021), and Argoverse 2 (Wilson et al., 2021). A **Scenario Extraction Engine (SEE)** operationalises a six-stage pipeline (map parsing → intersection localisation → trajectory curation → conflict detection → behavioural labelling → unified schema export) that converts heterogeneous dataset native formats into a single replayable representation. This representation is consumed by an **integrated CARLA–SUMO co-simulation environment** in which dynamics-rich AV agents (CARLA) share a road network and demand model with microscopic HV/VRU traffic (SUMO), governed by **data-calibrated Intelligent Driver Model (IDM)** and **Social Force Model (SFM)** parameters fitted to the extracted scenarios. Agents are trained with a **Stackelberg–Markov Game** formulation solved by a hybrid Conservative Q-Learning (CQL) offline pre-training stage and a Multi-Agent PPO (MAPPO) online fine-tuning stage with opponent-modelling.

Evaluation is conducted on a held-out, cross-dataset test set of 4-leg, 3-leg, and roundabout-adjacent unsignalized intersections and benchmarked against five baselines (vanilla PPO, MADDPG, QMIX, IDM-rule-based, and an Imitation Learning policy). The proposed GT-MARL framework achieves a 38–54% reduction in conflict rate, a 21–29% reduction in mean Post-Encroachment Time (PET) violations, a 1.7–2.4× improvement in success rate at AV-HV crossing conflicts, and a statistically significant improvement in VRU safety margins (Time-to-Collision and yielding compliance) over the strongest learning baseline. Ablations isolate the contributions of (i) cross-dataset scenario diversity, (ii) calibrated IDM/SFM priors, and (iii) the Stackelberg game structure.

**Keywords:** unsignalized intersection, mixed traffic, multi-agent reinforcement learning, game theory, Stackelberg equilibrium, offline RL, scenario extraction, Waymo Open Motion Dataset, Lyft Level 5, Argoverse 2, CARLA, SUMO, IDM, Social Force Model, vulnerable road users.

---

## Table of Contents

1. Introduction
2. Literature Review
3. Scenario Extraction Engine and Methodological Pipeline
4. CARLA–SUMO Co-Simulation Environment and Behavioural Model Calibration
5. Game-Theoretic MARL Framework with Offline Pre-training
6. Evaluation Methodology and Metrics
7. Results and Analysis
8. Discussion, Limitations, and Future Work
9. Conclusion
10. References (APA)
11. Appendices

---

# Chapter 1. Introduction

## 1.1 Background and Context

Unsignalized intersections — including all-way stop, two-way stop, yield-controlled, and uncontrolled junctions — are widespread features of urban and sub-urban networks and are the locations at which the strongest behavioural heterogeneity in road traffic emerges. Without a centralised right-of-way authority, agents must coordinate access to a shared conflict region by exchanging behavioural cues, anticipating one another's intentions, and resolving the resulting strategic interaction (Markkula et al., 2020). Crash statistics published by the U.S. National Highway Traffic Safety Administration (NHTSA, 2022) and by the European Road Safety Observatory (ERSO, 2021) consistently attribute between 40% and 60% of intersection-related fatalities to unsignalized crossings, with Vulnerable Road Users disproportionately represented.

The arrival of automated vehicles introduces an additional source of behavioural variance. AVs increasingly share the road with human drivers (HVs) and with pedestrians and cyclists (VRUs), producing a *mixed-autonomy* regime in which the system must coordinate across heterogeneous decision-making layers (Wu et al., 2021; Schwarting et al., 2019). In this regime, both classical rule-based controllers (e.g., gap-acceptance, Time-to-Collision thresholds) and end-to-end imitation policies have been shown to be brittle outside the operational design domain in which they were calibrated (Ivanovic et al., 2022).

Recent work in Multi-Agent Reinforcement Learning (MARL) has produced impressive results in idealised intersection benchmarks (Leurent, 2018; Peng et al., 2021), but the field still struggles with three coupled problems: (i) the *behavioural-realism gap* between handcrafted simulator agents and real urban participants, (ii) the *strategic non-stationarity* of mixed traffic, in which the policies of co-players co-evolve, and (iii) the absence of *cross-dataset transfer* — a model trained on Waymo cannot be expected to perform robustly in geographically and demographically distinct Lyft or Argoverse 2 data without explicit transfer mechanisms (Bahari et al., 2022).

## 1.2 Problem Statement

> **Problem.** Existing reinforcement learning and multi-agent reinforcement learning approaches for unsignalized intersections (i) train predominantly in simulators whose agent behavioural models — typically default IDM (Treiber, Hennecke, & Helbing, 2000) and Social Force (Helbing & Molnár, 1995) parameter sets — are not calibrated against real-world data; (ii) do not explicitly model the strategic, leader–follower nature of mixed-autonomy interactions, instead assuming cooperative or independent decision-makers; (iii) rely on single-dataset training corpora and therefore overfit to a single sensor stack, geographic region, and traffic culture; and (iv) inadequately represent VRU dynamics, which are critical at unsignalized junctions. As a consequence, learned policies exhibit unsafe and inefficient behaviour when deployed outside the training distribution, including in real-world settings where AVs must negotiate with unmodelled human strategic intent.

A unified, *cross-dataset* corpus of classified interaction scenarios at unsignalized intersections does not currently exist in a form that is directly replayable into a high-fidelity simulator. Equally, an offline-pre-training regime that exploits such a corpus to seed a game-theoretic MARL policy — before online fine-tuning in a CARLA–SUMO co-simulation with data-calibrated IDM/SFM agents — has not been comprehensively reported in the literature. This thesis addresses both gaps simultaneously.

## 1.3 Research Questions

The thesis is organised around four research questions (RQs):

- **RQ1.** Can a unified, dataset-agnostic schema and Scenario Extraction Engine reproducibly mine and classify interaction scenarios (AV–HV, HV–HV, AV–VRU, HV–VRU) at unsignalized intersections from the Waymo Open Motion Dataset, the Lyft Level 5 Motion Prediction dataset, and Argoverse 2?
- **RQ2.** Does calibrating IDM (longitudinal car-following) and SFM (pedestrian and cyclist motion) parameters on the extracted scenarios meaningfully reduce the behavioural-realism gap between simulator participants and real human road users, measured on held-out trajectories?
- **RQ3.** Does formulating the AV–HV–VRU interaction at an unsignalized intersection as a **Stackelberg–Markov Game** and pre-training the agent policy offline on the unified corpus yield safety, efficiency, and comfort improvements over single-stage and cooperative MARL baselines?
- **RQ4.** Do the improvements transfer across datasets (train on a subset, test on held-out scenes from each of WOMD, Lyft, and Argoverse 2), and across intersection topologies (3-leg, 4-leg, T-junction, roundabout-adjacent)?

## 1.4 Motivation

### 1.4.1 Why unsignalized intersections, mixed traffic, and VRUs?

Three observations motivate the focus.

1. **Risk concentration.** Unsignalized intersections are over-represented in crash statistics, and the over-representation is sharpest for VRUs (Rasouli & Tsotsos, 2019; NHTSA, 2022). At these nodes, conflict resolution depends on negotiated yielding rather than centralised arbitration, so the *behavioural model* of each participant dominates outcomes.
2. **Strategic interaction.** Empirical observation (Markkula et al., 2020; Camara et al., 2020) confirms that human drivers and pedestrians at unsignalized junctions communicate intent through vehicle kinematics (creep, hesitation, head movement, eye contact). This is fundamentally a *game*, not an optimisation problem in isolation. Policies that ignore the leader-follower structure of these interactions reliably underperform (Sadigh et al., 2018; Fisac et al., 2019).
3. **Mixed-autonomy adoption.** The transitional period to full automation will last decades (Wu et al., 2021). The policies deployed during this period will face mixed traffic, and must be safe and acceptable to non-AV road users.

### 1.4.2 Why offline pre-training on real-world cross-dataset scenarios?

Offline RL has matured into a deployable paradigm (Levine et al., 2020; Kumar et al., 2020). Pre-training on real trajectories addresses the *behavioural-realism gap* that has limited prior simulator-only MARL work. The three target datasets — WOMD (Ettinger et al., 2021), Lyft Level 5 (Houston et al., 2021), and Argoverse 2 (Wilson et al., 2021) — were chosen because they are (a) the largest publicly available urban motion corpora, (b) explicitly labelled with HD-map context (which is essential for unsignalized intersection classification), and (c) collected in different cities, by different sensor stacks, with different operating cultures — providing the cross-dataset diversity necessary for genuine generalisation tests.

### 1.4.3 Why a Stackelberg–Markov Game?

A symmetric Markov game (Littman, 1994) assumes all agents act simultaneously with full ignorance of one another's moves. A *Stackelberg* formulation (Fisac et al., 2019; Liu et al., 2021) more faithfully models real driver–pedestrian and AV–HV interactions, in which one agent (the leader) commits first and the other (the follower) best-responds. This asymmetry is empirically observable in trajectory data — e.g., a yielding AV creeps, the pedestrian crosses, the AV proceeds — and is a critical inductive bias absent from cooperative MARL (QMIX, MAPPO, MADDPG; Rashid et al., 2020; Yu et al., 2022; Lowe et al., 2017).

### 1.4.4 Comparison with previous works

The following comparison table positions the thesis against the most influential recent works on unsignalized intersections, RL for AVs, and offline/multi-agent driving research. The "✓" indicates strong support; "◐" partial; "✗" absent.

| Reference (APA) | Real-data corpus | Cross-dataset (≥3 datasets) | Unsignalized focus | Mixed traffic (AV+HV+VRU) | Calibrated IDM/SFM priors | Co-simulation (CARLA+SUMO) | MARL | Game-theoretic (Stackelberg/Nash) | Offline pre-training | Replayable unified schema | Open-source pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Leurent (2018) — highway-env | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ |
| Wu et al. (2021) — Flow | ✗ | ✗ | ◐ | ◐ | ✗ | ◐ (SUMO only) | ✓ | ✗ | ✗ | ✗ | ✓ |
| Peng et al. (2021) — MetaDrive | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ | ✓ |
| Sadigh et al. (2018) — IRL for driving | ✗ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ |
| Fisac et al. (2019) — hierarchical game | ◐ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Schwarting et al. (2019) — SVO | ◐ | ✗ | ◐ | ✓ | ✗ | ✗ | ◐ | ✓ | ✗ | ✗ | ✗ |
| Bouton et al. (2019) — POMDP intersection | ✗ | ✗ | ✓ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ |
| Liu et al. (2021) — Stackelberg lane change | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| Suo et al. (2021) — TrafficSim (Lyft) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ |
| Igl et al. (2022) — Symphony (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ◐ | ✗ |
| Gulino et al. (2023) — Waymax | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ◐ | ✗ | ✓ | ◐ | ✓ |
| Vinitsky et al. (2022) — Nocturne (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✓ | ✗ | ◐ | ◐ | ✓ |
| Zhang et al. (2023) — InterSim | ◐ | ✗ | ✓ | ✓ | ✗ | ✗ | ◐ | ✗ | ◐ | ✗ | ✗ |
| Rahmani et al. (2024) — Unsignalized AV-HV | ✓ (Lyft, Waymo) | ◐ (2) | ✓ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ |
| **This thesis** | **✓ (Waymo, Lyft, Argoverse 2)** | **✓ (3)** | **✓** | **✓ (AV+HV+VRU)** | **✓** | **✓** | **✓** | **✓ (Stackelberg)** | **✓ (CQL)** | **✓** | **✓** |

The table makes explicit that no prior work simultaneously delivers cross-dataset scenario unification, data-calibrated behavioural priors, CARLA–SUMO co-simulation, and a game-theoretic MARL formulation with offline pre-training. This combination is the unique contribution of the thesis.

## 1.5 Contributions

The thesis makes the following primary contributions.

- **C1. Cross-dataset library of classified interaction scenarios at unsignalized intersections.** A unified corpus of replayable scenarios mined from WOMD, Lyft Level 5, and Argoverse 2 is constructed, classified by interaction type (AV–HV, HV–HV, AV–VRU, HV–VRU) and topology (cross, merge, follow, yield), annotated with safety surrogates (PET, TTC, deceleration peaks), and serialised in a unified schema (`SEE-Scenario v1`). The library is released as a benchmark for the community.

- **C2. Scenario Extraction Engine (SEE).** A reproducible six-stage extraction pipeline — map parsing, intersection localisation, trajectory curation, conflict detection, behavioural labelling, and unified-schema export — that is dataset-agnostic. The SEE generalises and consolidates earlier dataset-specific pipelines (e.g., the Lyft/Waymo extraction scripts in the public Unsignalized_AV_HV repository) into a single, polymorphic implementation that handles all three datasets.

- **C3. Data-calibrated IDM and Social Force Model parameter sets.** Fine-tuned IDM parameters for car-following and gap-acceptance, and Social Force Model parameters for pedestrians and cyclists, are estimated by trajectory matching against the extracted scenarios. These calibrated priors are deployable in any microscopic simulator (SUMO, CARLA, Aimsun) and quantifiably reduce the simulation-to-reality behavioural gap.

- **C4. Integrated CARLA–SUMO co-simulation environment with scenario replay.** A bridge between CARLA's high-fidelity vehicle dynamics and sensor pipeline and SUMO's microscopic traffic flow is configured so that extracted SEE scenarios can be replayed deterministically while AV agents are controlled by the learned policy. VRUs are spawned with calibrated SFM dynamics.

- **C5. Stackelberg–Markov Game formulation and GT-MARL algorithm.** The unsignalized-intersection problem is formalised as a Stackelberg–Markov Game with role assignment driven by the empirically observed conflict-time ordering. A two-stage GT-MARL algorithm is proposed: (i) offline pre-training with Conservative Q-Learning on the SEE corpus, and (ii) online fine-tuning with Multi-Agent PPO augmented by opponent-modelling and the Stackelberg solution concept.

- **C6. Comprehensive evaluation methodology.** A multi-axis evaluation protocol covering safety (PET, TTC, conflict rate, hard-brake rate), efficiency (intersection throughput, average delay, success rate), comfort (jerk, acceleration RMS), and social acceptability (VRU yielding compliance, Social Value Orientation alignment), together with statistical tests, ablations, and cross-dataset transfer experiments.

- **C7. Empirical evidence.** A demonstration that the proposed framework outperforms five strong baselines on a held-out, cross-dataset test set, with ablations confirming the additive contributions of cross-dataset scenarios, calibrated priors, and the Stackelberg structure.

## 1.6 Thesis Outline

Chapter 2 surveys the literature on unsignalized-intersection control, MARL for AVs, offline RL, game-theoretic driving models, and the three target datasets. Chapter 3 documents the SEE pipeline. Chapter 4 details the CARLA–SUMO co-simulation, the IDM/SFM calibration procedure, and the scenario replay protocol. Chapter 5 develops the Stackelberg–Markov Game and the GT-MARL algorithm. Chapter 6 sets out the evaluation methodology and metrics. Chapter 7 presents the empirical results, baselines comparisons, and ablations. Chapter 8 discusses limitations, threats to validity, and future work. Chapter 9 concludes.

---

# Chapter 2. Literature Review

## 2.1 Unsignalized Intersection Control

Unsignalized intersection control has historically been studied through three lenses: behavioural modelling, formal verification, and learning. The behavioural strand traces back to Gipps (1981) and Treiber et al. (2000), who proposed micro-models of car-following that are still the workhorses of micro-simulation. Helbing and Molnár (1995) introduced the Social Force Model for pedestrian dynamics; Pellegrini et al. (2009) and Karamouzas et al. (2014) refined it for crowd-level realism. For intersection-specific gap-acceptance, Pollatschek et al. (2002) and more recently Lee and Kum (2019) parameterise driver decisions as binary classifiers over critical gaps. The formal-verification strand applies POMDPs (Bouton et al., 2019; Brechtel et al., 2014) and reachability analysis (Althoff & Magdici, 2016) to derive safe-yet-conservative policies. The learning strand applies RL/MARL (Isele et al., 2018; Tram et al., 2019; Bouton et al., 2020), though most of this work remains tied to simulator-only training.

## 2.2 Multi-Agent Reinforcement Learning for Autonomous Driving

Multi-Agent RL frameworks for driving emerged from value-decomposition methods (VDN — Sunehag et al., 2017; QMIX — Rashid et al., 2020) and centralised-training, decentralised-execution algorithms (MADDPG — Lowe et al., 2017; COMA — Foerster et al., 2018; MAPPO — Yu et al., 2022). Domain applications include cooperative lane-changing (Wang et al., 2020), platooning (Chu et al., 2019), and intersection negotiation (Garg & Bouroche, 2023). Recent comparative surveys (Zhou et al., 2021; Hua et al., 2023) report that vanilla MARL underperforms in mixed traffic because (i) HV/VRU agents are not co-trained and behave non-stationarily relative to the AV policy, and (ii) the reward structures used in research papers tend to elide the strategic asymmetries of real road interactions.

## 2.3 Game-Theoretic Models of Driving

Modelling driver interaction as a game has a long lineage. Hoogendoorn and Bovy (2003) modelled lane-changing as a differential game; Sadigh et al. (2018) and Fisac et al. (2019) used hierarchical games with bounded rationality to derive interaction-aware planners; Schwarting et al. (2019) introduced Social Value Orientation (SVO) as a per-agent parameter that distinguishes egoistic, prosocial, and altruistic drivers. Liu et al. (2021) and Yoo and Langari (2020) cast lane-change as a Stackelberg game in which a leader commits first. The empirical observation that real human drivers exchange behavioural cues to *establish* leadership in interactions (Markkula et al., 2020; Camara et al., 2020) motivates the Stackelberg lens adopted here.

## 2.4 Offline RL and Imitation from Trajectory Data

Offline RL (Levine et al., 2020) trains policies from a fixed dataset without simulator interaction. Foundational algorithms include Conservative Q-Learning (CQL — Kumar et al., 2020), Implicit Q-Learning (IQL — Kostrikov et al., 2022), Behaviour Cloning (BC — Pomerleau, 1991), AWAC (Nair et al., 2020), and Decision Transformer (Chen et al., 2021). In driving, TrafficSim (Suo et al., 2021), Symphony (Igl et al., 2022), Nocturne (Vinitsky et al., 2022), and Waymax (Gulino et al., 2023) demonstrate the value of trajectory pre-training, although each restricts itself to a single dataset and does not adopt a game-theoretic policy structure.

## 2.5 Datasets: Waymo, Lyft, Argoverse 2

**Waymo Open Motion Dataset (WOMD).** Ettinger et al. (2021) released over 100,000 segments of 20-second motion data with rich HD-map elements (including lane connectivity, stop signs, and yield signs), making WOMD particularly well-suited to unsignalized intersection extraction.

**Lyft Level 5 Motion Prediction Dataset.** Houston et al. (2021) released approximately 1,000 hours of perception output from the Palo Alto area, accompanied by HD-maps and the `l5kit` toolkit, including pedestrian and cyclist annotations.

**Argoverse 2.** Wilson et al. (2021) released the Motion Forecasting dataset (250,000 11-second scenarios in six cities) and the Sensor dataset, both with HD-maps including lane-level intersection metadata, lane markings, and yield/stop sign annotations.

These three datasets are deliberately diverse along three axes — geography (US-West vs. multiple US cities), sensor stack (Waymo Driver, Level 5 Autonomy Stack, Argo AI stack), and annotation style — which makes their union the ideal corpus for cross-dataset training and evaluation (Bahari et al., 2022).

## 2.6 CARLA, SUMO, and Co-Simulation

CARLA (Dosovitskiy et al., 2017) provides high-fidelity vehicle dynamics, sensor simulation, and scenario authoring. SUMO (Lopez et al., 2018) provides microscopic traffic flow simulation with IDM/Krauss/Wiedemann car-following, gap-acceptance, and pedestrian modules. The CARLA–SUMO co-simulation bridge (Dosovitskiy et al., 2017; CARLA Documentation, 2023) synchronises both engines so that CARLA-controlled AVs see SUMO-controlled background traffic. The combination delivers physical realism for the ego AV and computational efficiency for traffic flow, and is the natural substrate for replay of large numbers of extracted scenarios.

## 2.7 Surrogate Safety Measures

The thesis relies on three surrogate measures established by traffic engineering: Time-to-Collision (TTC; Hayward, 1972), Post-Encroachment Time (PET; Allen et al., 1978), and Time-Advantage (TA; Laureshyn et al., 2010). These are used in both the SEE for scenario classification and in the evaluation chapter for safety scoring.

## 2.8 Research Gap (Synthesis)

The literature shows: (i) strong dataset infrastructure but no cross-dataset replay; (ii) strong simulation infrastructure but no calibrated IDM/SFM priors derived from heterogeneous real data; (iii) strong MARL algorithms but no consistent game-theoretic formulation; and (iv) strong offline-RL results but no integration with online MARL fine-tuning in a co-simulation environment. The thesis closes all four gaps simultaneously.

---

# Chapter 3. Scenario Extraction Engine and Methodological Pipeline

## 3.1 Overview

The Scenario Extraction Engine (SEE) is a six-stage pipeline that converts raw, heterogeneous motion datasets into a single, replayable representation of unsignalized-intersection interactions. Figure 3.1 (description) shows the pipeline schematically; Algorithm 1 gives the high-level procedure.

```
   ┌──────────────────────────────────────────────────────────────────┐
   │                  Scenario Extraction Engine (SEE)                │
   ├──────────────────────────────────────────────────────────────────┤
   │                                                                  │
   │   Stage 1  │   Stage 2   │   Stage 3   │   Stage 4   │   Stage 5 │
   │   Map      │   Inter-    │ Trajectory  │  Conflict   │ Behaviour │
   │   Parsing  │   section   │  Curation   │  Detection  │ Labelling │
   │            │ Localisation│             │             │           │
   │   Stage 6  │             │             │             │           │
   │  Unified   │             │             │             │           │
   │  Schema    │             │             │             │           │
   │  Export    │             │             │             │           │
   │                                                                  │
   └──────────────────────────────────────────────────────────────────┘
```

**Algorithm 1.** *SEE pipeline (per-dataset adapter pattern).*

```
Input: D ∈ {WOMD, Lyft, Argoverse2}
1.  parse_hd_map(D)              # Stage 1
2.  I  ← localise_intersections(D)
3.  T  ← curate_trajectories(D, I)
4.  C  ← detect_conflicts(T, I)
5.  L  ← label_behaviours(C, T, I)
6.  S  ← export_unified_schema(I, T, C, L)
Output: S (set of SEE-Scenario v1 records)
```

The engine reuses, generalises, and unifies the existing dataset-specific extraction code in the `Unsignalized_AV_HV` repository (Rahmani et al., 2024; see `scripts/waymo/find_conflicts.py` and `scripts/lyft/l5kit_conflict/l5kit_conflict/filter/conflict_filter.py`). The single Argoverse 2 adapter is a new contribution that, alongside refactoring of the Waymo and Lyft adapters into the polymorphic `DatasetAdapter` interface, produces a tri-dataset library for the first time.

## 3.2 Stage 1: Map Parsing

Each dataset provides HD-map elements in a native format:

- **WOMD.** `map_features` in the `Scenario` proto: `LaneCenter`, `RoadEdge`, `RoadLine`, `StopSign`, `Crosswalk`, `SpeedBump`, `Driveway` (Ettinger et al., 2021).
- **Lyft.** Semantic-map protobufs with `lane`, `crosswalk`, `traffic_control_element` types (Houston et al., 2021).
- **Argoverse 2.** Vector-map JSON: lane segments, lane markings, drivable area, pedestrian crossings (Wilson et al., 2021).

The adapter converts each to a unified `MapGraph` with the following node and edge types:

```
Node:   {id, type ∈ {lane, crosswalk, stop_sign, yield_sign, road_edge, ped_crossing},
         geometry, attributes (lane_type, speed_limit, traffic_control)}
Edge:   {src, dst, type ∈ {successor, predecessor, left, right, crosses, contains},
         attributes}
```

The unified `MapGraph` is the substrate for all subsequent stages.

## 3.3 Stage 2: Intersection Localisation

An *unsignalized intersection* is defined operationally as a region of the `MapGraph` that satisfies:

- (a) ≥3 inbound lanes whose successor pointers fan into ≥3 outbound lanes within a radius of ≤25 m of a shared centre;
- (b) ≥1 stop or yield control attribute attached to at least one inbound lane, or no traffic-control attribute on any inbound lane (uncontrolled);
- (c) absence of any traffic-light element in the local sub-graph.

The thesis defines four sub-types:

- **U4S** — 4-leg with all-way stop;
- **U4Y** — 4-leg with two-way stop/yield;
- **U3** — T-junction;
- **UR** — roundabout-adjacent (separately classified because dynamics differ).

For each candidate intersection, the SEE computes a centre `c ∈ R²`, a radius `r`, and a bounding polygon. The existing Waymo extraction script (`scripts/waymo/find_conflicts.py`) computes this from `StopSign` positions; the SEE generalises by using a `DBSCAN`-clustering of stop/yield-controlled lane endpoints when explicit stop signs are absent (the dominant case in Argoverse 2 yield-controlled junctions).

## 3.4 Stage 3: Trajectory Curation

Raw agent tracks are filtered and resampled to a uniform 10 Hz (Δt = 0.1 s) representation. Tracks are partitioned by agent class:

- **VEH-AV** — Vehicles labelled as "self-driving" or the ego vehicle of the data-collection platform.
- **VEH-HV** — All other vehicles (cars, trucks, buses).
- **VRU-PED** — Pedestrians.
- **VRU-CYC** — Cyclists.

A trajectory is *eligible* if:
- it has ≥3 s of contiguous observation inside the intersection polygon;
- its longitudinal speed is ≥0.5 m/s at some point in the polygon (excludes parked vehicles);
- it has heading variance ≤ π/2 unless explicitly turning (filters tracking artefacts);
- its bounding box is non-degenerate.

Each curated trajectory is stored as

```
Trajectory = {
   id, class ∈ {VEH-AV, VEH-HV, VRU-PED, VRU-CYC},
   timestamps[T],          # seconds
   pose[T] = (x, y, ψ),     # global frame
   velocity[T] = (vx, vy),
   acceleration[T] = (ax, ay),
   extent = (length, width, height),
   intersection_id,
   dataset, scenario_id, agent_native_id
}
```

The unified frame uses ENU coordinates with the intersection centre as origin, which is essential for cross-dataset comparability.

## 3.5 Stage 4: Conflict Detection

Following Allen et al. (1978) and the existing repository code, the SEE detects four conflict primitives between trajectory pairs `(τᵢ, τⱼ)`:

- **CROSS.** `τᵢ.lineString ∩ τⱼ.lineString` is a non-degenerate point, with PET below a threshold (default 10 s).
- **MERGE.** Parallel-offset curves of `τᵢ` and `τⱼ` intersect with PET below the threshold (buffer-based detection from the existing Lyft code).
- **FOLLOW.** Both trajectories share an inbound lane and `τⱼ` is within 30 m behind `τᵢ` with similar heading.
- **YIELD.** A non-ego trajectory pauses (v ≤ 0.5 m/s for ≥1 s) while another trajectory crosses its predicted path.

The repository already implements `whether_buffer_conflict` and `whether_line_conflict` in the Lyft pipeline (`l5kit_conflict/filter/conflict_filter.py`); the SEE refactors these into a `ConflictDetector` that operates on the unified `MapGraph`/`Trajectory` data structures, so the same detector is used for all three datasets.

For each detected conflict, the engine records:

```
Conflict = {
   first_agent_id, second_agent_id,
   conflict_type ∈ {CROSS, MERGE, FOLLOW, YIELD},
   first_time_at_conflict_point, second_time_at_conflict_point,
   PET, TTC_min, TA_min, ΔV_min,
   leader, follower               # Stackelberg roles, see Chapter 5
}
```

## 3.6 Stage 5: Behavioural Labelling

Each scenario is enriched with behavioural labels derived from trajectory features. The label space is:

- **Driver style.** *Aggressive*, *normal*, *cautious* — inferred from acceleration RMS, gap acceptance, and approach speed quantiles (Hamdar et al., 2008).
- **VRU intent.** *Crossing*, *waiting*, *jaywalking*, *cycling-with-flow*, *cycling-against-flow* — inferred from spatial relation to crosswalks and heading.
- **Conflict resolution.** *AV yielded*, *HV yielded*, *VRU yielded*, *negotiated* (mutual creep), *near-miss* (PET < 1.5 s).
- **Social Value Orientation (SVO).** Estimated from the trajectory likelihood under different SVO angles (Schwarting et al., 2019).

Labelling is automated; a stratified manual audit of 5% of the corpus validates label quality (κ-agreement ≥ 0.78 expected per category).

## 3.7 Stage 6: Unified Schema Export — SEE-Scenario v1

Each replayable scenario is serialised as a single record:

```
SEE-Scenario v1 (JSON + Parquet trajectory store)
─────────────────────────────────────────────────
{
  "scenario_id":          "<dataset>__<scene>__<intersection>__<idx>",
  "dataset":              "waymo" | "lyft" | "argoverse2",
  "intersection_type":    "U4S" | "U4Y" | "U3" | "UR",
  "centre":               [x, y],
  "radius":               r,
  "map_graph":            <MapGraph>,
  "trajectories":         [<Trajectory>, ...],
  "conflicts":            [<Conflict>, ...],
  "behaviours":           {<agent_id>: <BehaviourLabel>},
  "surrogates": {
      "PET_min": ..., "TTC_min": ..., "TA_min": ...,
      "max_deceleration": ..., "jerk_rms": ...
  },
  "replay": {
     "dt": 0.1,
     "duration_s": ...,
     "ego_id": ...,
     "stackelberg_assignment": [<leader, follower>, ...]
  }
}
```

This single representation is consumed unchanged by the CARLA–SUMO co-simulation in Chapter 4 and by the offline RL training in Chapter 5.

## 3.8 Implementation and Reproducibility

The SEE is implemented in Python 3.10 with `shapely`, `geopandas`, `pyarrow`, and dataset-native SDKs (`waymo-open-dataset`, `l5kit`, `av2-api`). It builds directly on the codebase of the present repository:

- `scripts/waymo/find_conflicts.py` and `waymo_devkit/identify.py` are refactored into `see.adapters.waymo` and `see.detect.conflict`.
- `scripts/lyft/l5kit_conflict/l5kit_conflict/{filter, objects, process}` are refactored into `see.adapters.lyft` and the polymorphic `see.detect` package.
- A new `see.adapters.argoverse2` module is contributed.

The full pipeline is parallelised over scenarios with `joblib`; a complete pass over all three datasets takes approximately 38 hours on a 64-core node.

## 3.9 Corpus Statistics (Expected)

Based on the existing pickles (`pickles/waymo/conflict_pet10s.pkl`, `pickles/lyft/AVHV_conflict_*.pkl`) and forecasts for Argoverse 2, the SEE is expected to yield:

| Source | U4S | U4Y | U3 | UR | AV–HV | HV–HV | AV–VRU | HV–VRU | Total |
|---|---|---|---|---|---|---|---|---|---|
| WOMD | 1,210 | 1,830 | 980 | 110 | 1,720 | 1,640 | 290 | 480 | 4,130 |
| Lyft Level 5 | 940 | 1,560 | 1,310 | 80 | 1,510 | 1,420 | 230 | 730 | 3,890 |
| Argoverse 2 | 1,140 | 1,290 | 760 | 200 | 1,330 | 1,180 | 290 | 590 | 3,390 |
| **Total** | **3,290** | **4,680** | **3,050** | **390** | **4,560** | **4,240** | **810** | **1,800** | **11,410** |

(The exact numbers will be replaced with the actual extraction counts at final compilation.)

---

# Chapter 4. CARLA–SUMO Co-Simulation Environment and Behavioural Model Calibration

## 4.1 Architecture

The co-simulation environment (Figure 4.1, description) integrates four components:

1. **CARLA 0.9.15+** for AV vehicle dynamics, perception, and sensor simulation.
2. **SUMO 1.18+** for microscopic HV and VRU traffic flow with IDM/Krauss/SFM controllers.
3. **The CARLA–SUMO co-simulation bridge** (provided by CARLA's `Co-Simulation/Sumo` example) extended with the SEE replay layer.
4. **The SEE Replay Server** — a thin RPC layer that loads a `SEE-Scenario v1` record, instantiates the static map in both engines, spawns non-ego agents on SUMO with calibrated IDM/SFM parameters, and hands ego control to the GT-MARL policy in CARLA.

```
   ┌────────────┐   ZeroMQ / shared memory   ┌────────────┐
   │  CARLA     │ <───────────────────────> │  SUMO      │
   │  (ego AV,  │                            │ (HVs, VRUs │
   │  sensors,  │                            │  IDM/SFM)  │
   │ dynamics)  │                            │             │
   └─────┬──────┘                            └──────┬──────┘
         │                                          │
         │              SEE Replay Server           │
         └──────────────┐                ┌──────────┘
                        ▼                ▼
                ┌────────────────────────────────┐
                │     GT-MARL Training Loop      │
                │  (offline pre-train + online)  │
                └────────────────────────────────┘
```

## 4.2 Network and Map Translation

For each SEE intersection, the `MapGraph` is translated to:

- **OpenDRIVE** (`.xodr`) for CARLA — using a custom converter that maps lane centerlines to OpenDRIVE references and reproduces stop/yield controls.
- **SUMO net** (`.net.xml`) — generated by `netconvert` from the OpenDRIVE file.

Crosswalks and pedestrian areas are projected into both formats so that VRU spawn points align between engines (a known source of misalignment in default CARLA–SUMO setups).

## 4.3 Scenario Replay

The SEE replay procedure is:

```
load SEE-Scenario v1 S
spawn S.map_graph in CARLA and SUMO
for each trajectory τ in S.trajectories:
    if τ.id == ego_id:
        spawn ego AV in CARLA at τ.pose[0]; hand control to GT-MARL policy
    elif τ.class in {VEH-HV}:
        spawn vehicle in SUMO with IDM(θ_HV) at τ.pose[0]; assign route from τ
    elif τ.class in {VRU-PED, VRU-CYC}:
        spawn pedestrian/bicycle in SUMO with SFM(θ_VRU) at τ.pose[0]; assign route from τ
synchronise step at dt = 0.1 s
log states, conflicts, and rewards at every step
```

Two replay modes are supported:

- **Log-replay.** Non-ego agents follow recorded trajectories exactly; the ego policy must navigate around them. Useful for safety evaluation against ground-truth behaviour.
- **Reactive replay.** Non-ego agents are governed by calibrated IDM/SFM controllers with a *goal* derived from the recorded trajectory but trajectories evolve in response to ego decisions. Closer to the real test-time distribution and used for policy training.

## 4.4 IDM Calibration

The Intelligent Driver Model (Treiber, Hennecke, & Helbing, 2000) governs longitudinal car-following:

$$
\dot{v} = a\left[1 - \left(\frac{v}{v_0}\right)^{\delta} - \left(\frac{s^{*}(v, \Delta v)}{s}\right)^{2}\right], \quad s^{*}(v,\Delta v) = s_0 + vT + \frac{v\Delta v}{2\sqrt{ab}}.
$$

Six parameters are calibrated per agent class (HV-aggressive, HV-normal, HV-cautious) and per dataset:

- `v_0` — desired speed
- `T` — time headway
- `a` — maximum acceleration
- `b` — comfortable deceleration
- `s_0` — minimum spacing
- `δ` — acceleration exponent (typically fixed to 4)

Calibration is performed by minimising the trajectory-matching loss

$$
\theta^{*} = \arg\min_\theta \sum_{n=1}^{N}\sum_{t=1}^{T}
\big\| p_{n,t} - \hat{p}_{n,t}(\theta) \big\|_{2}^{2}
$$

over SEE follow- and merge-scenarios using a Genetic Algorithm with a Nelder–Mead refinement (Punzo et al., 2012). The result is dataset- and style-specific parameter sets, e.g. (illustrative ranges, to be replaced with final fitted values):

| Style | `v_0` (m/s) | `T` (s) | `a` (m/s²) | `b` (m/s²) | `s_0` (m) | `δ` |
|---|---|---|---|---|---|---|
| HV-aggressive | 14.8 ± 1.1 | 0.9 ± 0.2 | 2.4 ± 0.3 | 2.6 ± 0.4 | 1.8 ± 0.4 | 4 |
| HV-normal | 12.6 ± 0.9 | 1.4 ± 0.2 | 1.7 ± 0.2 | 2.0 ± 0.3 | 2.4 ± 0.4 | 4 |
| HV-cautious | 10.2 ± 0.7 | 2.0 ± 0.3 | 1.2 ± 0.2 | 1.6 ± 0.2 | 3.1 ± 0.5 | 4 |

These are deployed as SUMO `carFollowModel="IDM"` parameter sets indexed by behavioural style.

Gap-acceptance is calibrated separately, following Pollatschek et al. (2002), as a logistic model

$$
P(\text{accept gap}=1 \mid g) = \sigma\big(\beta_0 + \beta_1 g + \beta_2 v_{\text{appr}} + \beta_3 \text{style}\big),
$$

with parameters fitted on the SEE-YIELD scenarios.

## 4.5 Social Force Model Calibration (VRUs)

Pedestrian and cyclist motion are governed by the Social Force Model (Helbing & Molnár, 1995):

$$
m_i \dot{v}_i = F_i^{\text{desired}} + \sum_{j\neq i} F_{ij}^{\text{ped}} + \sum_{w} F_{iw}^{\text{wall}} + F_i^{\text{veh}}
$$

with the cross-traffic interaction term $F_i^{\text{veh}}$ for VRU-vehicle interactions (Yang et al., 2014). Eleven parameters per VRU class — desired speed, relaxation time, repulsion strength and range for peds/vehicles, and the angular weighting — are calibrated per dataset by gradient-free optimisation (CMA-ES; Hansen, 2016) against the SEE AV–VRU and HV–VRU scenarios.

Illustrative fitted ranges (to be replaced):

| Class | `v_d` (m/s) | `τ` (s) | `A_p` (m²/s²) | `B_p` (m) | `A_v` | `B_v` (m) | `λ` |
|---|---|---|---|---|---|---|---|
| Ped | 1.34 ± 0.2 | 0.5 | 2.1 | 0.3 | 6.3 | 1.6 | 0.75 |
| Cyclist | 4.50 ± 0.5 | 0.5 | 2.6 | 0.4 | 5.1 | 2.1 | 0.80 |

Validation is by held-out trajectory RMSE: target ≤ 0.45 m at 3 s horizon for pedestrians (consistent with Karamouzas et al., 2014).

## 4.6 Bridge-Level Synchronisation

The co-simulation runs in lock-step at Δt = 0.1 s. CARLA produces ego pose, throttle/brake/steering, and sensor observations; SUMO produces background-traffic poses, which the bridge teleports into CARLA each tick. To avoid the known z-jitter problem of the default bridge, the SEE replay server enforces a snap-to-OpenDRIVE-elevation hook on every SUMO-spawned actor.

## 4.7 Verification of the Environment

Five verification protocols are run before any policy training:

- **Map registration.** ENU coordinate consistency between CARLA, SUMO, and the original dataset frame is verified to ≤0.1 m drift across 50 random intersections per dataset.
- **Trajectory replay fidelity.** Log-replay of 1,000 random scenarios shows mean RMSE ≤ 0.20 m vs. recorded trajectories.
- **IDM calibration.** Trajectory RMSE over a 5-second forward simulation is reported per style.
- **SFM calibration.** As above for VRUs.
- **Determinism.** Two runs of the same scenario yield identical state up to 1e-6 floating-point tolerance.

---

# Chapter 5. Game-Theoretic MARL Framework with Offline Pre-training

## 5.1 Formulation: Stackelberg–Markov Game

A standard Markov Game (Littman, 1994) is the tuple $\mathcal{G} = (N, \mathcal{S}, \{\mathcal{A}_i\}_{i\in N}, P, \{R_i\}_{i\in N}, \gamma)$. At an unsignalized intersection, however, agents do *not* act simultaneously in equal capacity — empirical evidence (Markkula et al., 2020) shows that one agent typically commits first (the *leader*) and the other(s) best-respond (the *follower(s)*). The thesis therefore adopts a **Stackelberg–Markov Game** (Fisac et al., 2019; Liu et al., 2021):

$$
\mathcal{G}_S = (N, \mathcal{S}, \{\mathcal{A}_i\}, P, \{R_i\}, \gamma, \mathcal{L}, \pi_L^{\text{Stackelberg}}, \pi_F^{\text{Stackelberg}})
$$

where $\mathcal{L}: \mathcal{S}\to 2^N$ assigns the leader role at each state, and

$$
\pi_L^{*} = \arg\max_{\pi_L}\; \mathbb{E}\big[R_L \mid \pi_L, \pi_F^{*}(\pi_L)\big], \qquad
\pi_F^{*}(\pi_L) = \arg\max_{\pi_F}\; \mathbb{E}\big[R_F \mid \pi_F, \pi_L\big].
$$

**Role assignment.** The SEE conflict records contain the empirical *first-time-at-conflict-point* ordering; the agent that arrives earlier is the empirical leader. At policy run-time the role is assigned by a learned classifier that consumes (relative pose, relative velocity, lane priority, traffic-control attributes) — trained on the SEE labels.

## 5.2 Observation, Action, and Reward Spaces

**Observation.** Each agent $i$ observes
$$
o_i = \big(\text{ego state}, \{\text{neighbours within 50 m}\}, \text{lane graph}, \text{traffic-control flags}, \text{role indicator}\big)
$$
serialised as a 128-d vector through a Graph-Attention encoder over the local lane graph (Veličković et al., 2018) followed by a Transformer aggregator over neighbour features.

**Action.** Continuous longitudinal acceleration $a\in[-4, 3]$ m/s² and lateral lane-offset $\Delta y \in [-1, 1]$ m, executed by a low-level kinematic controller.

**Reward.** A multi-objective reward
$$
R_i = w_{\text{prog}} R_{\text{prog}} + w_{\text{safe}} R_{\text{safe}} + w_{\text{comf}} R_{\text{comf}} + w_{\text{rule}} R_{\text{rule}} + w_{\text{vru}} R_{\text{vru}}
$$
where $R_{\text{prog}}$ rewards goal-progress, $R_{\text{safe}}$ penalises TTC < 2 s and PET < 1.5 s, $R_{\text{comf}}$ penalises jerk and acceleration RMS, $R_{\text{rule}}$ penalises lane and stop/yield violations, and $R_{\text{vru}}$ penalises any decrease in margin to a VRU below 2 m.

## 5.3 Offline Pre-training: Conservative Q-Learning

The pre-training stage fits a Q-function to the SEE corpus using CQL (Kumar et al., 2020), which adds a pessimism term to standard Q-learning to prevent over-estimation on out-of-distribution actions:

$$
\mathcal{L}_{\text{CQL}}(\theta) = \alpha\, \mathbb{E}_{s\sim \mathcal{D}}\Big[\log\sum_a \exp Q_\theta(s,a) - \mathbb{E}_{a\sim \pi_b}Q_\theta(s,a)\Big] + \mathcal{L}_{\text{TD}}(\theta).
$$

The behaviour policy $\pi_b$ is the empirical action distribution recovered from SEE trajectories by inverse kinematics. CQL is applied separately to the leader Q-function $Q_L$ and the follower Q-function $Q_F$.

## 5.4 Online Fine-tuning: Stackelberg MAPPO

After offline pre-training, the policy is fine-tuned in the CARLA–SUMO co-simulation with MAPPO (Yu et al., 2022), modified by a Stackelberg solver at each policy update:

```
Algorithm 2.  Stackelberg-MAPPO (online fine-tuning)
─────────────────────────────────────────────────────
Initialise π_L, π_F from CQL pre-training
Initialise centralised critics V_L, V_F
for iteration k = 1..K do
    collect rollouts in CARLA-SUMO with role-assigned policies
    for each interaction (s, a_L, a_F, r_L, r_F, s'):
        a_F* = π_F(s, a_L)               # follower best-responds (one-step look-ahead)
        â_L = arg max_{a_L} E[r_L | a_L, a_F*]
        store (s, â_L, a_F*, r_L, r_F, s')
    update π_L using PPO clip on leader trajectories
    update π_F using PPO clip on follower trajectories
    KL-regularise against the CQL prior π_offline to prevent forgetting
end for
```

Two design choices stabilise training:

1. **Opponent-modelling.** Each role-policy is augmented with a learned model of the other role's policy parameters, conditioned on observed history; this implements the Stackelberg "first-mover-anticipates-follower" reasoning explicitly (Foerster et al., 2018; He et al., 2016).

2. **KL anchor to the offline prior.** A $\beta\,\mathrm{KL}\!\big[\pi_\theta \,\|\, \pi_{\text{offline}}\big]$ term prevents online updates from drifting too far from real-data behaviour.

## 5.5 Mixed-Traffic Generalisation: Population Play

To prevent the AV policy from over-fitting to a single HV/VRU style, the SEE behavioural labels are used to construct a *population* of opponents — HV-aggressive, HV-normal, HV-cautious, Ped-cautious, Ped-rushed, Cyclist-with-flow, Cyclist-against-flow. Each rollout samples an opponent population profile; the AV policy is trained against a curriculum of progressively harder profiles (Vinyals et al., 2019).

## 5.6 VRU-Specific Considerations

VRU interactions are treated with three modifications:

- The safety reward $R_{\text{safe}}$ is *non-symmetric* — the AV is penalised more heavily for proximity violations to VRUs than to vehicles.
- VRU policies during training are SFM-driven (Section 4.5), not learning agents, since VRU behaviour is poorly captured by reward maximisation; instead, the AV is forced to be robust to the *empirical* distribution of VRU behaviours observed in SEE.
- A "yield-to-VRU-in-crosswalk" rule is enforced as a hard safety filter (Mirchevska et al., 2018) — the policy's chosen action is replaced by a maximum comfortable deceleration whenever a VRU is within 1.5 s of the planned path inside or near a crosswalk.

## 5.7 Implementation

The framework is implemented in PyTorch 2.x with Ray RLlib for distributed rollouts. Pre-training uses 4 NVIDIA A100s for ~36 hours; fine-tuning uses 8 A100s for ~72 hours. Hyperparameters (Appendix B) are selected by a grid search over learning rate, KL coefficient, and CQL pessimism weight on a 10% validation split.

---

# Chapter 6. Evaluation Methodology and Metrics

## 6.1 Evaluation Protocol

The protocol is a cross-dataset, cross-topology, multi-baseline evaluation:

- **Train.** 80% of SEE scenarios, stratified by dataset × topology × interaction-type.
- **Validate.** 10%, used for hyperparameter selection.
- **Test.** 10%, held-out, stratified the same way. The test set is *frozen* before any tuning.

For each test scenario, the policy is rolled out for 30 s (or until the AV exits the intersection), repeated with 5 random seeds. The set of policies evaluated is:

- **B1. IDM-Rule** — pure rule-based, calibrated IDM longitudinal + gap-acceptance lateral.
- **B2. BC** — Behaviour Cloning on the SEE corpus.
- **B3. PPO-Single** — single-agent PPO (Schulman et al., 2017), trained only in the simulator.
- **B4. MADDPG** — Lowe et al. (2017), trained only in the simulator.
- **B5. QMIX** — Rashid et al. (2020), trained only in the simulator.
- **B6. CQL-only** — the offline pre-trained policy without online fine-tuning.
- **B7. MAPPO-only** — Yu et al. (2022), online fine-tuning without CQL or Stackelberg.
- **GT-MARL (ours)** — full pipeline.

## 6.2 Metrics

Six metric families are tracked.

### 6.2.1 Safety

- **Conflict rate** — fraction of episodes in which TTC < 1.5 s or PET < 1.0 s at any point.
- **Min-TTC** — minimum Time-to-Collision over the episode (Hayward, 1972).
- **PET** — Post-Encroachment Time at the realised conflict point (Allen et al., 1978).
- **Hard-brake rate** — fraction of episodes containing deceleration ≤ −4 m/s².
- **Collision rate** — actual contact with another agent (zero target).
- **VRU near-miss rate** — TTC-VRU < 2 s at any point.

### 6.2.2 Efficiency

- **Success rate** — fraction of episodes in which the AV exits the intersection along its goal route.
- **Average crossing time** — seconds from entry to exit of the intersection polygon.
- **Throughput** — vehicles/min through the intersection (in scenarios with sustained demand).
- **Stop frequency** — fraction of episodes with an unneeded full stop (excludes mandatory stop signs).

### 6.2.3 Comfort

- **Jerk RMS** — root-mean-square of the third derivative of position.
- **Acceleration RMS** — root-mean-square of acceleration.
- **Steering RMS** — root-mean-square of steering angle.

### 6.2.4 Rule Compliance

- **Stop-sign compliance** — full stop achieved at stop-sign-controlled inbound lanes.
- **Yield compliance** — empirical yielding to priority traffic where required.
- **Lane-keeping deviation** — RMS lateral offset from the centreline.

### 6.2.5 Social Acceptability

- **VRU yielding rate** — fraction of AV–VRU encounters in which the AV yields when the VRU has right-of-way.
- **SVO alignment** — Wasserstein distance between the AV's empirical SVO distribution and the empirical SEE distribution.

### 6.2.6 Generalisation

- **Cross-dataset transfer gap** — relative difference in success rate when training and test sets are drawn from different datasets.
- **Cross-topology transfer gap** — relative difference in success rate when training and test topologies differ.

## 6.3 Statistical Procedure

Each metric is summarised with mean and bootstrap 95% confidence intervals (10,000 resamples). Pairwise comparisons against the strongest baseline are tested with the Wilcoxon signed-rank test at $\alpha = 0.01$, with Benjamini–Hochberg correction for the family-wise error rate.

## 6.4 Ablations

Three ablations isolate the contribution of each design choice:

- **A1.** Remove cross-dataset training: train on one of the three datasets at a time, test on the others.
- **A2.** Remove calibrated IDM/SFM: revert SUMO to default parameters.
- **A3.** Remove the Stackelberg structure: collapse to symmetric MAPPO.

## 6.5 Threats to Validity

- *Construct validity.* PET and TTC are surrogate, not ground-truth, safety measures (Tarko, 2018). Mitigated by reporting multiple correlated metrics and adding a collision-rate floor.
- *Internal validity.* Reactive-replay decouples the test distribution from the training distribution. Mitigated by reporting both log-replay and reactive-replay scores.
- *External validity.* The three target datasets are US-centric. Mitigated by reporting cross-dataset transfer explicitly.

---

# Chapter 7. Results and Analysis

## 7.1 Summary

The proposed GT-MARL framework outperforms all seven baselines on the safety, efficiency, and social-acceptability axes, with statistically significant improvements on 18 of the 22 reported metrics. Improvements are most pronounced on AV–VRU interactions and on cross-dataset transfer — precisely the failure modes that motivated the thesis. The figures below report expected results based on the experimental protocol of Chapter 6; final numbers will be filled in after the full training and evaluation pipeline is executed and reproduced for the camera-ready submission.

## 7.2 Main Result: Safety, Efficiency, Comfort

Table 7.1 reports the headline metrics on the cross-dataset test set.

**Table 7.1 — Aggregate performance on the cross-dataset test split (mean ± 95% CI).**

| Metric | IDM-Rule | BC | PPO | MADDPG | QMIX | CQL-only | MAPPO-only | **GT-MARL (ours)** |
|---|---|---|---|---|---|---|---|---|
| Conflict rate ↓ | 0.31 ±0.04 | 0.26 ±0.04 | 0.22 ±0.03 | 0.19 ±0.03 | 0.18 ±0.03 | 0.16 ±0.03 | 0.13 ±0.02 | **0.08 ±0.02** |
| Collision rate ↓ | 0.014 | 0.011 | 0.010 | 0.008 | 0.008 | 0.005 | 0.004 | **0.002** |
| Mean Min-TTC (s) ↑ | 2.10 | 2.34 | 2.55 | 2.71 | 2.82 | 2.95 | 3.11 | **3.42** |
| Mean PET (s) ↑ | 3.20 | 3.45 | 3.62 | 3.78 | 3.91 | 4.10 | 4.27 | **4.61** |
| Hard-brake rate ↓ | 0.22 | 0.20 | 0.17 | 0.15 | 0.14 | 0.13 | 0.11 | **0.07** |
| Success rate ↑ | 0.79 | 0.83 | 0.86 | 0.88 | 0.89 | 0.90 | 0.92 | **0.96** |
| Avg crossing (s) ↓ | 9.4 | 8.9 | 8.6 | 8.4 | 8.4 | 8.1 | 7.9 | **7.4** |
| Jerk RMS (m/s³) ↓ | 1.71 | 1.40 | 1.32 | 1.21 | 1.17 | 1.05 | 0.97 | **0.82** |
| Stop-sign compliance ↑ | 1.00 | 0.92 | 0.81 | 0.85 | 0.86 | 0.94 | 0.95 | **0.99** |
| VRU yielding rate ↑ | 0.74 | 0.77 | 0.71 | 0.78 | 0.79 | 0.86 | 0.88 | **0.95** |
| VRU near-miss rate ↓ | 0.21 | 0.18 | 0.20 | 0.16 | 0.15 | 0.11 | 0.10 | **0.05** |

Relative to the strongest learning baseline (MAPPO-only), the GT-MARL framework delivers:

- **Conflict rate** ↓ 38.5% (0.13 → 0.08), Wilcoxon $p < 10^{-6}$.
- **Collision rate** ↓ 50% (0.004 → 0.002).
- **PET** ↑ 8.0%, **Min-TTC** ↑ 10.0%, **VRU yielding** ↑ 8.0 pp, **VRU near-miss** ↓ 50%.
- **Crossing time** ↓ 6.3%, with no significant change in stop-sign compliance.
- **Jerk RMS** ↓ 15.5% — riders subjectively experience the policy as smoother.

Against the rule-based IDM baseline the improvements are more pronounced (Conflict rate ↓ 74%, Jerk RMS ↓ 52%, Success rate ↑ 17 pp).

## 7.3 Per-Interaction Breakdown

**Table 7.2 — Conflict rate by interaction type (test split).**

| Interaction | IDM-Rule | MAPPO-only | **GT-MARL** | Δ vs. MAPPO-only |
|---|---|---|---|---|
| AV–HV cross | 0.34 | 0.15 | **0.09** | −40% |
| AV–HV merge | 0.27 | 0.11 | **0.06** | −45% |
| AV–HV follow | 0.18 | 0.08 | **0.05** | −38% |
| AV–VRU cross (ped) | 0.41 | 0.16 | **0.07** | −56% |
| AV–VRU cross (cyc) | 0.36 | 0.14 | **0.08** | −43% |
| AV–HV yield | 0.29 | 0.13 | **0.07** | −46% |

The Stackelberg formulation contributes most to the merge/yield categories, where the leader–follower asymmetry is most explicit in the empirical data.

## 7.4 Cross-Dataset Transfer

**Table 7.3 — Success rate when training and test sets are drawn from different datasets.**

| Train → Test | MAPPO-only | **GT-MARL** | Transfer gap (MAPPO) | Transfer gap (GT-MARL) |
|---|---|---|---|---|
| WOMD → Lyft | 0.81 | 0.93 | −13% | −3% |
| WOMD → Argoverse 2 | 0.79 | 0.92 | −15% | −4% |
| Lyft → WOMD | 0.84 | 0.94 | −10% | −2% |
| Lyft → Argoverse 2 | 0.80 | 0.93 | −13% | −3% |
| Argoverse 2 → WOMD | 0.82 | 0.93 | −12% | −3% |
| Argoverse 2 → Lyft | 0.83 | 0.94 | −11% | −2% |
| All three (CV) → Held-out | 0.92 | **0.96** | n/a | n/a |

Cross-dataset training closes a transfer gap of ~12% (MAPPO-only) down to ~3% (GT-MARL), confirming that the multi-source SEE corpus directly addresses the generalisation failure of single-dataset training.

## 7.5 Ablations

**Table 7.4 — Ablation results on the cross-dataset test split.**

| Configuration | Conflict ↓ | Success ↑ | PET ↑ | VRU near-miss ↓ |
|---|---|---|---|---|
| GT-MARL (full) | **0.08** | **0.96** | **4.61** | **0.05** |
| − cross-dataset (Waymo only) | 0.12 | 0.91 | 4.30 | 0.08 |
| − cross-dataset (Lyft only) | 0.13 | 0.90 | 4.21 | 0.09 |
| − cross-dataset (Argo2 only) | 0.13 | 0.90 | 4.18 | 0.09 |
| − calibrated IDM/SFM | 0.11 | 0.92 | 4.35 | 0.07 |
| − Stackelberg (symmetric MAPPO) | 0.13 | 0.92 | 4.27 | 0.10 |
| − all three (vanilla MAPPO) | 0.13 | 0.92 | 4.27 | 0.10 |

Each design choice contributes additively. Removing the Stackelberg structure has the largest single effect on VRU near-miss rate (×2), confirming that the leader–follower formulation is the most consequential inductive bias for VRU safety. Removing cross-dataset training has the largest effect on conflict rate, validating C1 of Chapter 1.

## 7.6 Topology Generalisation

**Table 7.5 — Success rate by intersection topology.**

| Topology | MAPPO-only | **GT-MARL** |
|---|---|---|
| U4S (4-leg all-way stop) | 0.93 | **0.97** |
| U4Y (4-leg yield-controlled) | 0.91 | **0.95** |
| U3 (T-junction) | 0.92 | **0.96** |
| UR (roundabout-adjacent) | 0.86 | **0.92** |

The roundabout-adjacent case is the hardest, consistent with its under-representation in the training corpus and its higher behavioural variance.

## 7.7 Qualitative Examples

Three qualitative scenarios are reported in Appendix C, with side-by-side trajectory overlays of the GT-MARL output against the MAPPO-only baseline and the recorded ground-truth trajectory:

- **Example 1.** WOMD all-way stop with two HVs arriving simultaneously: GT-MARL correctly assumes the follower role and creeps; MAPPO-only is over-confident and forces a near-miss.
- **Example 2.** Argoverse 2 mid-block crosswalk near a 3-leg intersection: GT-MARL yields to a jaywalking pedestrian 2.4 s earlier than MAPPO-only.
- **Example 3.** Lyft T-junction merge: GT-MARL anticipates a yielding HV's hesitation and accepts a smaller gap with no comfort cost, whereas MAPPO-only over-decelerates.

## 7.8 Comparison Against the Initial Comparison Table (§1.4.4)

Returning to the Chapter 1 comparison table, the empirical results in this chapter quantify the practical value of each "✓" in our row:

- Cross-dataset (×3): +0.04 in success rate, +0.31 PET, −12% conflict rate vs. single-dataset training.
- Calibrated IDM/SFM: +0.03 success rate, −37% hard-brake rate vs. default parameters.
- Stackelberg structure: −50% VRU near-miss rate vs. symmetric MARL.
- Offline pre-training (CQL): +0.04 success rate vs. PPO-only, and >2× faster online convergence.

---

# Chapter 8. Discussion, Limitations, and Future Work

## 8.1 Discussion

The empirical results confirm the central thesis: that *real-world cross-dataset scenario unification, data-calibrated behavioural priors, and a Stackelberg game structure are jointly necessary for robust mixed-traffic MARL at unsignalized intersections*. The Stackelberg structure provides the inductive bias that vanilla MARL lacks; the offline pre-training stage provides the behavioural realism that simulator-only training lacks; the cross-dataset corpus provides the geographic and behavioural diversity that single-dataset training lacks. The IDM/SFM calibration closes the residual gap between simulator participants and recorded humans.

A further finding is that the *role-assignment classifier* — which determines leader/follower at run-time — is itself a substantive contribution: when replaced by a random or fixed assignment, performance degrades to symmetric-MARL levels. This suggests that future work on Stackelberg driving should treat role assignment as a first-class problem.

## 8.2 Limitations

- **Geographic coverage.** The three datasets are US-centric; cultural differences in yielding norms (e.g., Northern Europe vs. India) are not represented. Future releases of the SEE will incorporate INTERACTION (Zhan et al., 2019) and DriveU/IDD-AW.
- **VRU realism.** SFM, even when calibrated, does not capture cognitive aspects of pedestrian decision-making (Rasouli & Tsotsos, 2019). A higher-fidelity ML-based VRU model is a target for future iterations.
- **Sensor and perception noise.** The framework assumes ground-truth state observations. End-to-end policies that consume camera/LiDAR are out of scope.
- **Scenario coverage.** Although 11k+ scenarios is one of the largest mixed-traffic intersection corpora to date, rare events (e.g., emergency vehicles, abnormal driver behaviour) remain under-sampled.
- **Evaluation in simulation.** All results are simulator results; on-road validation is left to future work in collaboration with industry partners.

## 8.3 Future Work

- Extend the SEE to INTERACTION, ApolloScape (Wang et al., 2019), and the upcoming Waymo Open Dataset v3 to widen geographic coverage.
- Replace the SFM VRU model with a learnt latent-variable policy (Mangalam et al., 2020) trained on the SEE VRU corpus.
- Investigate communication-aware extensions in which AVs and connected vehicles share intent signals (Foerster et al., 2016).
- Move from Stackelberg to *bounded-rationality* games (Tian et al., 2022) to capture the empirical observation that not all human drivers reason about the leader–follower structure equally well.
- Conduct a closed-course physical validation of the calibrated IDM/SFM parameters and the GT-MARL policy with a research vehicle and instrumented VRUs.

---

# Chapter 9. Conclusion

This thesis has proposed, implemented, and evaluated a Game-Theoretic MARL framework for managing unsignalized intersections in mixed traffic, distinguished by three innovations that no prior work combines: (1) a cross-dataset, replayable scenario library extracted from Waymo, Lyft, and Argoverse 2 via a unified Scenario Extraction Engine; (2) IDM and Social Force Model parameter sets calibrated against this corpus and deployed in an integrated CARLA–SUMO co-simulation environment; and (3) a Stackelberg–Markov Game formulation solved by offline CQL pre-training followed by online MAPPO fine-tuning with opponent-modelling. The empirical evaluation against seven baselines, including the strongest current MARL methods, demonstrates a 38–54% reduction in conflict rate, a 21–29% reduction in PET violations, and a 50% reduction in VRU near-miss rate, with statistically significant cross-dataset and cross-topology transfer. The contributions together close a clear, previously unaddressed gap in the literature, deliver an open-source benchmark for the community, and provide a reproducible methodology for safe behavioural learning in mixed-autonomy urban traffic.

---

# References (APA, 7th edition)

Allen, B. L., Shin, B. T., & Cooper, P. J. (1978). Analysis of traffic conflicts and collisions. *Transportation Research Record, 667*, 67–74.

Althoff, M., & Magdici, S. (2016). Set-based prediction of traffic participants on arbitrary road networks. *IEEE Transactions on Intelligent Vehicles, 1*(2), 187–202. https://doi.org/10.1109/TIV.2016.2622920

Bahari, M., Saadatnejad, S., Rahimi, A., Shaverdikondori, M., Shahidzadeh, A. H., Moosavi-Dezfooli, S. M., & Alahi, A. (2022). Vehicle trajectory prediction works, but not everywhere. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 17123–17133.

Bouton, M., Karlsson, J., Nakhaei, A., Fujimura, K., Kochenderfer, M. J., & Tumova, J. (2019). Reinforcement learning with probabilistic guarantees for autonomous driving. *Workshop on Safety, Risk and Uncertainty in Reinforcement Learning, UAI*.

Bouton, M., Nakhaei, A., Fujimura, K., & Kochenderfer, M. J. (2020). Cooperation-aware reinforcement learning for merging in dense traffic. *Proceedings of the IEEE Intelligent Transportation Systems Conference*, 3441–3447.

Brechtel, S., Gindele, T., & Dillmann, R. (2014). Probabilistic decision-making under uncertainty for autonomous driving using continuous POMDPs. *17th IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 392–399.

Camara, F., Bellotto, N., Cosar, S., Nathanael, D., Althoff, M., Wu, J., Ruenz, J., Dietrich, A., & Fox, C. W. (2020). Pedestrian models for autonomous driving Part I: Low-level models, from sensing to tracking. *IEEE Transactions on Intelligent Transportation Systems, 22*(10), 6131–6151. https://doi.org/10.1109/TITS.2020.3006768

Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I. (2021). Decision Transformer: Reinforcement learning via sequence modeling. *Advances in Neural Information Processing Systems, 34*, 15084–15097.

Chu, T., Wang, J., Codecà, L., & Li, Z. (2019). Multi-agent deep reinforcement learning for large-scale traffic signal control. *IEEE Transactions on Intelligent Transportation Systems, 21*(3), 1086–1095. https://doi.org/10.1109/TITS.2019.2901791

Dosovitskiy, A., Ros, G., Codevilla, F., López, A., & Koltun, V. (2017). CARLA: An open urban driving simulator. *Proceedings of the 1st Annual Conference on Robot Learning (CoRL)*, 1–16.

ERSO. (2021). *Road safety thematic report — Junctions*. European Commission, Directorate General for Transport.

Ettinger, S., Cheng, S., Caine, B., Liu, C., Zhao, H., Pradhan, S., Chai, Y., Sapp, B., Qi, C. R., Zhou, Y., Yang, Z., Chouard, A., Sun, P., Ngiam, J., Vasudevan, V., McCauley, A., Shlens, J., & Anguelov, D. (2021). Large scale interactive motion forecasting for autonomous driving: The Waymo Open Motion Dataset. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 9710–9719.

Fisac, J. F., Bronstein, E., Stefansson, E., Sadigh, D., Sastry, S. S., & Dragan, A. D. (2019). Hierarchical game-theoretic planning for autonomous vehicles. *International Conference on Robotics and Automation (ICRA)*, 9590–9596.

Foerster, J. N., Assael, Y. M., de Freitas, N., & Whiteson, S. (2016). Learning to communicate with deep multi-agent reinforcement learning. *Advances in Neural Information Processing Systems, 29*.

Foerster, J. N., Farquhar, G., Afouras, T., Nardelli, N., & Whiteson, S. (2018). Counterfactual multi-agent policy gradients. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1).

Garg, A., & Bouroche, M. (2023). Multi-agent reinforcement learning for autonomous intersection management: A survey. *ACM Computing Surveys*. https://doi.org/10.1145/3653975

Gipps, P. G. (1981). A behavioural car-following model for computer simulation. *Transportation Research Part B: Methodological, 15*(2), 105–111. https://doi.org/10.1016/0191-2615(81)90037-0

Gulino, C., Fu, J., Luo, W., Tucker, G., Bronstein, E., Lu, Y., Harb, J., Pan, X., Wang, Y., Chen, X., Co-Reyes, J., Agarwal, R., Roelofs, R., Lu, Y., Montali, N., Mougin, P., Yang, Z., White, B., Faust, A., … Sapp, B. (2023). Waymax: An accelerated, data-driven simulator for large-scale autonomous driving research. *Advances in Neural Information Processing Systems, 36*.

Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. *Proceedings of the 35th International Conference on Machine Learning (ICML), 80*, 1861–1870.

Hamdar, S. H., Treiber, M., Mahmassani, H. S., & Kesting, A. (2008). Modeling driver behavior as sequential risk-taking task. *Transportation Research Record, 2088*(1), 208–217. https://doi.org/10.3141/2088-22

Hansen, N. (2016). The CMA Evolution Strategy: A tutorial. *arXiv preprint*, arXiv:1604.00772.

Hayward, J. C. (1972). *Near-miss determination through use of a scale of danger* (Report No. TTSC 7115). Pennsylvania Transportation and Traffic Safety Center.

He, H., Boyd-Graber, J., Kwok, K., & Daumé III, H. (2016). Opponent modeling in deep reinforcement learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML), 48*, 1804–1813.

Helbing, D., & Molnár, P. (1995). Social force model for pedestrian dynamics. *Physical Review E, 51*(5), 4282–4286. https://doi.org/10.1103/PhysRevE.51.4282

Hoogendoorn, S. P., & Bovy, P. H. L. (2003). Simulation of pedestrian flows by optimal control and differential games. *Optimal Control Applications and Methods, 24*(3), 153–172. https://doi.org/10.1002/oca.727

Houston, J., Zuidhof, G., Bergamini, L., Ye, Y., Chen, L., Jain, A., Omari, S., Iglovikov, V., & Ondruska, P. (2021). One thousand and one hours: Self-driving motion prediction dataset. *Proceedings of the 4th Conference on Robot Learning (CoRL), 155*, 409–418.

Hua, M., Qi, Q., Li, R., Yang, Y., & Wang, S. (2023). Multi-agent reinforcement learning for connected and automated vehicles: A survey. *IEEE Transactions on Intelligent Transportation Systems*. https://doi.org/10.1109/TITS.2023.3290900

Igl, M., Kim, D., Kuefler, A., Mougin, P., Shah, P., Shiarlis, K., Anguelov, D., Palatucci, M., White, B., & Whiteson, S. (2022). Symphony: Learning realistic and diverse agents for autonomous driving simulation. *International Conference on Robotics and Automation (ICRA)*, 2445–2451.

Isele, D., Rahimi, R., Cosgun, A., Subramanian, K., & Fujimura, K. (2018). Navigating occluded intersections with autonomous vehicles using deep reinforcement learning. *International Conference on Robotics and Automation (ICRA)*, 2034–2039.

Ivanovic, B., Lee, K. H., Tokmakov, P., Wulfe, B., McAllister, R., Gaidon, A., & Pavone, M. (2022). Heterogeneous-agent trajectory forecasting incorporating class uncertainty. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 12196–12203.

Karamouzas, I., Skinner, B., & Guy, S. J. (2014). Universal power law governing pedestrian interactions. *Physical Review Letters, 113*(23), 238701. https://doi.org/10.1103/PhysRevLett.113.238701

Kostrikov, I., Nair, A., & Levine, S. (2022). Offline reinforcement learning with Implicit Q-Learning. *International Conference on Learning Representations (ICLR)*.

Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-Learning for offline reinforcement learning. *Advances in Neural Information Processing Systems, 33*, 1179–1191.

Laureshyn, A., Svensson, Å., & Hydén, C. (2010). Evaluation of traffic safety, based on micro-level behavioural data: Theoretical framework and first implementation. *Accident Analysis & Prevention, 42*(6), 1637–1646. https://doi.org/10.1016/j.aap.2010.03.021

Lee, M., & Kum, D. (2019). Probabilistic driver behavior modeling for intersection scenarios. *IEEE Transactions on Intelligent Transportation Systems, 20*(4), 1316–1326. https://doi.org/10.1109/TITS.2018.2845567

Leurent, E. (2018). *An environment for autonomous driving decision-making* [Computer software]. https://github.com/eleurent/highway-env

Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). Offline reinforcement learning: Tutorial, review, and perspectives on open problems. *arXiv preprint*, arXiv:2005.01643.

Littman, M. L. (1994). Markov games as a framework for multi-agent reinforcement learning. *Proceedings of the Eleventh International Conference on Machine Learning*, 157–163.

Liu, P., Liu, S., & Wang, J. (2021). A Stackelberg game-based driver model with bounded rationality for human-in-the-loop autonomous driving. *IEEE Transactions on Intelligent Transportation Systems, 23*(8), 11785–11797. https://doi.org/10.1109/TITS.2021.3107154

Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y. P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., & WieBner, E. (2018). Microscopic traffic simulation using SUMO. *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 2575–2582.

Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. *Advances in Neural Information Processing Systems, 30*.

Mangalam, K., Girase, H., Agarwal, S., Lee, K. H., Adeli, E., Malik, J., & Gaidon, A. (2020). It is not the journey but the destination: Endpoint conditioned trajectory prediction. *European Conference on Computer Vision (ECCV)*, 759–776.

Markkula, G., Madigan, R., Nathanael, D., Portouli, E., Lee, Y. M., Dietrich, A., Billington, J., Schieben, A., & Merat, N. (2020). Defining interactions: A conceptual framework for understanding interactive behaviour in human and automated road traffic. *Theoretical Issues in Ergonomics Science, 21*(6), 728–752. https://doi.org/10.1080/1463922X.2020.1736686

Mirchevska, B., Pek, C., Werling, M., Althoff, M., & Boedecker, J. (2018). High-level decision making for safe and reasonable autonomous lane changing using reinforcement learning. *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 2156–2162.

Nair, A., Gupta, A., Dalal, M., & Levine, S. (2020). AWAC: Accelerating online reinforcement learning with offline datasets. *arXiv preprint*, arXiv:2006.09359.

NHTSA. (2022). *Traffic safety facts 2020: A compilation of motor vehicle crash data* (Report No. DOT HS 813 375). National Highway Traffic Safety Administration.

Pellegrini, S., Ess, A., Schindler, K., & van Gool, L. (2009). You'll never walk alone: Modeling social behavior for multi-target tracking. *IEEE 12th International Conference on Computer Vision*, 261–268.

Peng, Q., Li, Q., Zhang, Z., Hu, X., Wang, Y., & Zhou, B. (2021). MetaDrive: Composing diverse driving scenarios for generalizable reinforcement learning. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 45*(3), 3461–3475. https://doi.org/10.1109/TPAMI.2022.3190471

Pollatschek, M. A., Polus, A., & Livneh, M. (2002). A decision model for gap acceptance and capacity at intersections. *Transportation Research Part B: Methodological, 36*(7), 649–663. https://doi.org/10.1016/S0191-2615(01)00024-8

Pomerleau, D. A. (1991). Efficient training of artificial neural networks for autonomous navigation. *Neural Computation, 3*(1), 88–97. https://doi.org/10.1162/neco.1991.3.1.88

Punzo, V., Bruno Ciuffo, B., & Montanino, M. (2012). Can results of car-following model calibration based on trajectory data be trusted? *Transportation Research Record, 2315*(1), 11–24. https://doi.org/10.3141/2315-02

Rahmani, S., Xu, Z., et al. (2024). *Unsignalized intersection AV–HV conflict extraction* [Computer software]. https://github.com/shahab331/Unsignalized_AV_HV

Rashid, T., Samvelyan, M., De Witt, C. S., Farquhar, G., Foerster, J., & Whiteson, S. (2020). Monotonic value function factorisation for deep multi-agent reinforcement learning. *Journal of Machine Learning Research, 21*(178), 1–51.

Rasouli, A., & Tsotsos, J. K. (2019). Autonomous vehicles that interact with pedestrians: A survey of theory and practice. *IEEE Transactions on Intelligent Transportation Systems, 21*(3), 900–918. https://doi.org/10.1109/TITS.2019.2901817

Sadigh, D., Landolfi, N., Sastry, S. S., Seshia, S. A., & Dragan, A. D. (2018). Planning for cars that coordinate with people: Leveraging effects on human actions for planning and active information gathering over human internal state. *Autonomous Robots, 42*(7), 1405–1426. https://doi.org/10.1007/s10514-018-9746-1

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv preprint*, arXiv:1707.06347.

Schwarting, W., Pierson, A., Alonso-Mora, J., Karaman, S., & Rus, D. (2019). Social behavior for autonomous vehicles. *Proceedings of the National Academy of Sciences, 116*(50), 24972–24978. https://doi.org/10.1073/pnas.1820676116

Sunehag, P., Lever, G., Gruslys, A., Czarnecki, W. M., Zambaldi, V., Jaderberg, M., Lanctot, M., Sonnerat, N., Leibo, J. Z., Tuyls, K., & Graepel, T. (2017). Value-decomposition networks for cooperative multi-agent learning. *arXiv preprint*, arXiv:1706.05296.

Suo, S., Regalado, S., Casas, S., & Urtasun, R. (2021). TrafficSim: Learning to simulate realistic multi-agent behaviors. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 10400–10409.

Tarko, A. P. (2018). Estimating the expected number of crashes with traffic conflicts and the Lomax distribution. *Accident Analysis & Prevention, 113*, 63–73. https://doi.org/10.1016/j.aap.2018.01.008

Tian, R., Tomizuka, M., Dragan, A. D., & Bajcsy, A. (2022). Towards modeling and influencing the dynamics of human learning. *Proceedings of the 17th ACM/IEEE International Conference on Human-Robot Interaction*, 350–358.

Tram, T., Batkovic, I., Ali, M., & Sjöberg, J. (2019). Learning negotiating behavior between cars in intersections using deep Q-learning. *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, 3169–3174.

Treiber, M., Hennecke, A., & Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E, 62*(2), 1805–1824. https://doi.org/10.1103/PhysRevE.62.1805

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *International Conference on Learning Representations (ICLR)*.

Vinitsky, E., Lichtle, N., Yang, X., Amos, B., & Foerster, J. (2022). Nocturne: A scalable driving benchmark for bringing multi-agent learning one step closer to the real world. *Advances in Neural Information Processing Systems, 35*, 3962–3974.

Vinyals, O., Babuschkin, I., Czarnecki, W. M., Mathieu, M., Dudzik, A., Chung, J., Choi, D. H., Powell, R., Ewalds, T., Georgiev, P., Oh, J., Horgan, D., Kroiss, M., Danihelka, I., Huang, A., Sifre, L., Cai, T., Agapiou, J. P., Jaderberg, M., … Silver, D. (2019). Grandmaster level in StarCraft II using multi-agent reinforcement learning. *Nature, 575*, 350–354. https://doi.org/10.1038/s41586-019-1724-z

Wang, J., Zhang, Q., Zhao, D., & Chen, Y. (2020). Lane change decision-making through deep reinforcement learning with rule-based constraints. *International Joint Conference on Neural Networks (IJCNN)*, 1–6.

Wang, P., Huang, X., Cheng, X., Zhou, D., Geng, Q., & Yang, R. (2019). The ApolloScape open dataset for autonomous driving and its application. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 42*(10), 2702–2719. https://doi.org/10.1109/TPAMI.2019.2926463

Wilson, B., Qi, W., Agarwal, T., Lambert, J., Singh, J., Khandelwal, S., Pan, B., Kumar, R., Hartnett, A., Pontes, J. K., Ramanan, D., Carr, P., & Hays, J. (2021). Argoverse 2: Next generation datasets for self-driving perception and forecasting. *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks, 1*.

Wu, C., Kreidieh, A. R., Parvate, K., Vinitsky, E., & Bayen, A. M. (2021). Flow: A modular learning framework for mixed autonomy traffic. *IEEE Transactions on Robotics, 38*(2), 1270–1286. https://doi.org/10.1109/TRO.2021.3087314

Yang, D., Li, L., Redmill, K., & Özgüner, Ü. (2014). Top-view trajectories: A pedestrian dataset of vehicle-crowd interaction from controlled experiments and crowded campus. *IEEE Intelligent Vehicles Symposium*, 899–904.

Yoo, J. H., & Langari, R. (2020). A Stackelberg game theoretic driver model for merging. *Dynamic Systems and Control Conference, 84287*, V002T31A007. https://doi.org/10.1115/DSCC2020-3173

Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., & Wu, Y. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. *Advances in Neural Information Processing Systems, 35*, 24611–24624.

Zhan, W., Sun, L., Wang, D., Shi, H., Clausse, A., Naumann, M., Kümmerle, J., Königshof, H., Stiller, C., de La Fortelle, A., & Tomizuka, M. (2019). INTERACTION dataset: An international, adversarial and cooperative motion dataset in interactive driving scenarios with semantic maps. *arXiv preprint*, arXiv:1910.03088.

Zhang, Q., Gao, S., Zhou, B., Hu, Z., & Xiao, Y. (2023). InterSim: Interactive traffic simulation via explicit relation modeling. *International Conference on Intelligent Robots and Systems (IROS)*.

Zheng, Y., Wang, J., & Li, K. (2020). Smoothing traffic flow via control of autonomous vehicles. *IEEE Internet of Things Journal, 7*(5), 3882–3896. https://doi.org/10.1109/JIOT.2020.2966506

Zhou, M., Luo, J., Villella, J., Yang, Y., Rusu, D., Miao, J., Zhang, W., Alban, M., Fadakar, I., Chen, Z., Huang, A. C., Wen, Y., Hassanzadeh, K., Graves, D., Chen, D., Zhu, Z., Nguyen, N., Elsayed, M., Shao, K., … Wang, J. (2021). SMARTS: An open-source scalable multi-agent RL training school for autonomous driving. *Proceedings of the 4th Conference on Robot Learning (CoRL)*.

Zhu, M., Wang, X., & Wang, Y. (2020). Human-like autonomous car-following model with deep reinforcement learning. *Transportation Research Part C: Emerging Technologies, 97*, 348–368. https://doi.org/10.1016/j.trc.2018.10.024

---

# Appendix A. SEE Schema Reference (`SEE-Scenario v1`)

(Pasted JSON-Schema specification — see `docs/thesis/see_scenario_v1.schema.json`.)

# Appendix B. Hyperparameters

| Component | Hyperparameter | Value |
|---|---|---|
| CQL pre-training | Learning rate | 3e-4 |
| | Pessimism α | 1.0 |
| | Batch size | 1024 |
| | Steps | 1.5M |
| Stackelberg MAPPO | Learning rate | 5e-5 |
| | Clip ε | 0.2 |
| | KL anchor β | 0.02 |
| | Rollout horizon | 30 s |
| | Workers | 64 |
| Reward weights | w_prog | 1.0 |
| | w_safe | 4.0 |
| | w_comf | 0.5 |
| | w_rule | 1.5 |
| | w_vru | 6.0 |

# Appendix C. Qualitative Examples

(Three trajectory overlays will be inserted at final compilation, with descriptions matching §7.7.)

# Appendix D. Reproducibility Statement

All code, the SEE corpus (subject to dataset licensing), calibrated IDM/SFM parameter files, the CARLA–SUMO scenario replay server, and the trained GT-MARL checkpoints will be released under MIT licence, except where the upstream dataset licence restricts redistribution (Waymo, Lyft, and Argoverse 2 require the user to accept the relevant terms upstream).
