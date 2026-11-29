# Recorded results

`metrics/` retains lightweight historical CodeTracer and Phase 2/3 exploratory summaries. `final/` contains the verified independent adaptive SWEET evaluation: exact training/selection/test cohort manifests, 240 generated benchmark JSON records, 240 training rollout NPZ records, 960 transformation evaluations, CSV tables, 12 PNG/PDF figure pairs, provenance, and SHA-256 verification output. The [final results interpretation](../docs/RESULTS.md) separates observed correctness from detectability and statistical limits.

The original `evaluation_final_results.zip` was verified against all 563 manifest entries before extraction. Individual files are committed so collaborators can inspect them without the archive. Checkpoint binaries, older incomplete experiment archives, and the 1.05 GB rescue archive stay outside Git. Do not treat the older `metrics/` summaries or partial archives as the final benchmark.
