# Comparison Table — Strengths vs. Previous Works

Stand-alone version of the table from §1.4.4 of the thesis, formatted for slide / poster use.

"✓" = strong support, "◐" = partial, "✗" = absent.

| Reference (APA) | Real-data corpus | Cross-dataset (≥3) | Unsignalized focus | Mixed traffic (AV+HV+VRU) | Calibrated IDM/SFM priors | Co-sim (CARLA+SUMO) | MARL | Game-theoretic (Stackelberg/Nash) | Offline pre-training | Replayable unified schema | Open-source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Leurent (2018) — highway-env | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ |
| Wu et al. (2021) — Flow | ✗ | ✗ | ◐ | ◐ | ✗ | ◐ (SUMO only) | ✓ | ✗ | ✗ | ✗ | ✓ |
| Peng et al. (2021) — MetaDrive | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ | ✓ |
| Sadigh et al. (2018) — IRL | ✗ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ◐ |
| Fisac et al. (2019) — hierarchical game | ◐ | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Schwarting et al. (2019) — SVO | ◐ | ✗ | ◐ | ✓ | ✗ | ✗ | ◐ | ✓ | ✗ | ✗ | ✗ |
| Bouton et al. (2019) — POMDP intersection | ✗ | ✗ | ✓ | ◐ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ |
| Liu et al. (2021) — Stackelberg lane change | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| Suo et al. (2021) — TrafficSim (Lyft) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ |
| Igl et al. (2022) — Symphony (WOMD) | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ◐ | ◐ | ✗ |
| Gulino et al. (2023) — Waymax | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ◐ | ✗ | ✓ | ◐ | ✓ |
| Vinitsky et al. (2022) — Nocturne | ✓ (1) | ✗ | ◐ | ◐ | ✗ | ✗ | ✓ | ✗ | ◐ | ◐ | ✓ |
| Zhang et al. (2023) — InterSim | ◐ | ✗ | ✓ | ✓ | ✗ | ✗ | ◐ | ✗ | ◐ | ✗ | ✗ |
| Rahmani et al. (2024) — Unsignalized AV-HV | ✓ (Lyft, Waymo) | ◐ (2) | ✓ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ |
| **This thesis** | **✓ (Waymo, Lyft, Argoverse 2)** | **✓ (3)** | **✓** | **✓ (AV+HV+VRU)** | **✓** | **✓** | **✓** | **✓ (Stackelberg)** | **✓ (CQL)** | **✓** | **✓** |

**Take-away.** No prior work simultaneously delivers cross-dataset scenario unification, data-calibrated behavioural priors, CARLA-SUMO co-simulation, and a game-theoretic MARL formulation with offline pre-training. This eleven-axis combination is the contribution of the thesis.
