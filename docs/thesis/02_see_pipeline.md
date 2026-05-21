# Chapter 3 — Scenario Extraction Engine and Methodological Pipeline

The Scenario Extraction Engine (SEE) converts the heterogeneous native formats of the Waymo Open Motion Dataset (Ettinger et al., 2021), the Lyft Level 5 Motion Prediction Dataset (Houston et al., 2021), and Argoverse 2 (Wilson et al., 2021) into a single replayable representation of interactions at unsignalized intersections. It is built on the existing dataset-specific code in the public `Unsignalized_AV_HV` repository (Rahmani et al., 2024) by generalising the Waymo and Lyft extractors into a polymorphic `DatasetAdapter` interface and adding a new Argoverse 2 adapter.

## 3.1 Pipeline overview

```
   ┌────────────────────────────────────────────────────────────────┐
   │                  Scenario Extraction Engine (SEE)              │
   ├────────────────────────────────────────────────────────────────┤
   │ Stage 1   Stage 2          Stage 3        Stage 4              │
   │ Map       Intersection     Trajectory     Conflict             │
   │ Parsing   Localisation     Curation       Detection            │
   │                                                                │
   │ Stage 5   Stage 6                                              │
   │ Behaviour Unified-schema                                       │
   │ Labelling Export (SEE-Scenario v1)                             │
   └────────────────────────────────────────────────────────────────┘
```

**Algorithm 1.** *SEE pipeline (per-dataset adapter pattern).*

```
Input: D ∈ {WOMD, Lyft, Argoverse2}
1.  parse_hd_map(D)
2.  I  ← localise_intersections(D)
3.  T  ← curate_trajectories(D, I)
4.  C  ← detect_conflicts(T, I)
5.  L  ← label_behaviours(C, T, I)
6.  S  ← export_unified_schema(I, T, C, L)
Output: S (set of SEE-Scenario v1 records)
```

## 3.2 Stage 1 — Map parsing

Each dataset provides HD-map elements in a native format:

- **WOMD.** `map_features` in the `Scenario` proto: `LaneCenter`, `RoadEdge`, `RoadLine`, `StopSign`, `Crosswalk`, `SpeedBump`, `Driveway`.
- **Lyft.** Semantic-map protobufs with `lane`, `crosswalk`, `traffic_control_element` types.
- **Argoverse 2.** Vector-map JSON: lane segments, lane markings, drivable area, pedestrian crossings.

The adapter converts each to a unified `MapGraph` with the following node and edge types:

```
Node:   {id, type ∈ {lane, crosswalk, stop_sign, yield_sign, road_edge, ped_crossing},
         geometry, attributes (lane_type, speed_limit, traffic_control)}
Edge:   {src, dst, type ∈ {successor, predecessor, left, right, crosses, contains},
         attributes}
```

## 3.3 Stage 2 — Intersection localisation

An *unsignalized intersection* is operationally defined as a region of the `MapGraph` that satisfies:

- (a) ≥3 inbound lanes whose successor pointers fan into ≥3 outbound lanes within a radius of ≤25 m of a shared centre;
- (b) ≥1 stop or yield control attribute attached to at least one inbound lane, or no traffic-control attribute on any inbound lane (uncontrolled);
- (c) no traffic-light element in the local sub-graph.

Four sub-types are defined:

- **U4S** — 4-leg, all-way stop;
- **U4Y** — 4-leg, two-way stop / yield;
- **U3** — T-junction;
- **UR** — roundabout-adjacent.

The Waymo extractor (`scripts/waymo/find_conflicts.py`) computes the centre and radius from `StopSign` positions; the SEE generalises this with DBSCAN clustering of stop/yield-controlled lane endpoints to handle the dominant uncontrolled-and-yield-only case in Argoverse 2.

## 3.4 Stage 3 — Trajectory curation

Raw tracks are filtered and resampled to a uniform 10 Hz representation. Each track is assigned a class:

- **VEH-AV** — Self-driving / data-collection ego vehicle.
- **VEH-HV** — Other vehicles (cars, trucks, buses).
- **VRU-PED** — Pedestrians.
- **VRU-CYC** — Cyclists.

A trajectory is *eligible* if it has ≥3 s contiguous observation inside the intersection polygon, longitudinal speed ≥0.5 m/s at some point, heading variance ≤ π/2 unless explicitly turning, and a non-degenerate bounding box.

Each curated trajectory is stored as

```
Trajectory = {
   id, class,
   timestamps[T],          # seconds
   pose[T] = (x, y, ψ),     # global ENU frame
   velocity[T] = (vx, vy),
   acceleration[T] = (ax, ay),
   extent = (length, width, height),
   intersection_id,
   dataset, scenario_id, agent_native_id
}
```

## 3.5 Stage 4 — Conflict detection

Following Allen et al. (1978) and the existing repository code (`l5kit_conflict/filter/conflict_filter.py`, `waymo_devkit/identify.py`), four conflict primitives are detected per ordered trajectory pair:

- **CROSS.** `τᵢ.lineString ∩ τⱼ.lineString` is a non-degenerate point, with PET < 10 s.
- **MERGE.** Parallel-offset curves of `τᵢ` and `τⱼ` intersect with PET < 10 s.
- **FOLLOW.** Both share an inbound lane and `τⱼ` is within 30 m behind `τᵢ` with similar heading.
- **YIELD.** A non-ego trajectory pauses (v ≤ 0.5 m/s for ≥1 s) while another crosses its predicted path.

The repository already provides `whether_buffer_conflict` and `whether_line_conflict`; the SEE refactors these into a single `ConflictDetector` operating on the unified `MapGraph` / `Trajectory` structures, so the detector is dataset-independent. Each detected conflict is recorded as

```
Conflict = {
   first_agent_id, second_agent_id,
   conflict_type ∈ {CROSS, MERGE, FOLLOW, YIELD},
   first_time_at_conflict_point, second_time_at_conflict_point,
   PET, TTC_min, TA_min, ΔV_min,
   leader, follower         # Stackelberg roles (Chapter 5)
}
```

## 3.6 Stage 5 — Behavioural labelling

Each scenario is enriched with behavioural labels derived from trajectory features:

- **Driver style.** Aggressive / normal / cautious, inferred from acceleration RMS, gap acceptance, and approach-speed quantiles (Hamdar et al., 2008).
- **VRU intent.** Crossing / waiting / jaywalking / cycling-with-flow / cycling-against-flow, inferred from spatial relation to crosswalks and heading.
- **Conflict resolution.** AV-yielded / HV-yielded / VRU-yielded / negotiated (mutual creep) / near-miss (PET < 1.5 s).
- **Social Value Orientation (SVO).** Estimated from trajectory likelihood under different SVO angles (Schwarting et al., 2019).

Labelling is automated; a stratified manual audit of 5% of the corpus validates label quality (κ-agreement ≥ 0.78 expected per category).

## 3.7 Stage 6 — Unified schema export (`SEE-Scenario v1`)

Each replayable scenario is serialised as a single record:

```
SEE-Scenario v1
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

This single representation is consumed unchanged by the CARLA-SUMO co-simulation (Chapter 4) and by the offline RL pre-training (Chapter 5).

## 3.8 Implementation

The SEE is implemented in Python 3.10 with `shapely`, `geopandas`, `pyarrow`, and the dataset-native SDKs (`waymo-open-dataset`, `l5kit`, `av2-api`). The codebase reuses:

- `scripts/waymo/find_conflicts.py` + `waymo_devkit/identify.py` → `see.adapters.waymo` + `see.detect.conflict`;
- `scripts/lyft/l5kit_conflict/l5kit_conflict/{filter, objects, process}` → `see.adapters.lyft`;
- new module `see.adapters.argoverse2` (contribution C2).

The full pipeline is parallelised over scenarios with `joblib`; a complete pass over all three datasets takes ~38 hours on a 64-core node.

## 3.9 Expected corpus statistics

| Source | U4S | U4Y | U3 | UR | AV–HV | HV–HV | AV–VRU | HV–VRU | Total |
|---|---|---|---|---|---|---|---|---|---|
| WOMD | 1,210 | 1,830 | 980 | 110 | 1,720 | 1,640 | 290 | 480 | 4,130 |
| Lyft Level 5 | 940 | 1,560 | 1,310 | 80 | 1,510 | 1,420 | 230 | 730 | 3,890 |
| Argoverse 2 | 1,140 | 1,290 | 760 | 200 | 1,330 | 1,180 | 290 | 590 | 3,390 |
| **Total** | **3,290** | **4,680** | **3,050** | **390** | **4,560** | **4,240** | **810** | **1,800** | **11,410** |

Exact numbers will be replaced with the actual extraction counts at final compilation.
