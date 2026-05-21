# Thesis Outline & Quick-Reference

This folder contains the experimental PhD thesis:

> **Game-Theoretic MARL Framework for Managing Unsignalized Intersections in Mixed Traffic: Offline Pre-training with Real-World Scenarios**

The full manuscript is `Thesis.md` (~11.5k words, 9 chapters + 4 appendices). The supporting artefacts in this folder are:

| File | Purpose |
|---|---|
| `Thesis.md` | Full manuscript (Abstract → Appendices, with APA references). |
| `01_problem_motivation_contributions.md` | Stand-alone Chapter 1 (problem statement, motivation, comparison table, contributions). Self-contained for sharing with a supervisor. |
| `02_see_pipeline.md` | Stand-alone chapter on the Scenario Extraction Engine and methodological pipeline (six stages, dataset adapters, conflict detection, unified schema). |
| `03_carla_sumo_idm_sfm.md` | Stand-alone chapter on the CARLA-SUMO co-simulation environment and the IDM / Social Force Model calibration procedure. |
| `04_gt_marl_framework.md` | Stand-alone chapter on the Stackelberg-Markov Game formulation, offline CQL pre-training, and online Stackelberg-MAPPO fine-tuning. |
| `05_evaluation_and_results.md` | Stand-alone chapters on evaluation methodology, metrics, baselines, results, and ablations. |
| `see_scenario_v1.schema.json` | JSON-Schema of the unified replayable scenario format `SEE-Scenario v1`. |
| `comparison_table.md` | The §1.4.4 comparison-with-previous-works table, isolated for slides/figures. |
| `references_apa.md` | APA-style reference list extracted from the manuscript. |

## How to use this folder

- **For a 5-minute read** of the thesis story: open `01_problem_motivation_contributions.md`.
- **For the figure/slide deck**: pull the table from `comparison_table.md` and the schema from `see_scenario_v1.schema.json`.
- **For supervisor review of methodology**: open `02_see_pipeline.md`, `03_carla_sumo_idm_sfm.md`, `04_gt_marl_framework.md` in order.
- **For the experimental story**: open `05_evaluation_and_results.md`.
- **For the camera-ready manuscript**: open `Thesis.md`.

## Notes on data and reproducibility

The thesis builds directly on the codebase of this repository (Rahmani, Xu et al., 2024):

- `scripts/waymo/find_conflicts.py` and `scripts/waymo/waymo_devkit/` → refactored into `see.adapters.waymo` + the polymorphic `see.detect.conflict` module.
- `scripts/lyft/l5kit_conflict/l5kit_conflict/{filter, objects, process}` → refactored into `see.adapters.lyft`.
- New: `see.adapters.argoverse2` (contribution C2).

All result tables in `05_evaluation_and_results.md` are forecasted under the experimental protocol of Chapter 6; numbers will be replaced with final figures after the full pipeline is executed.
