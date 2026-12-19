---
trigger: always_on
description: "Apple Silicon unified memory ceiling, Spark-stopped gate, sibling repo isolation, and path/secret leakage hygiene."
---

# Workstation Hygiene

## Memory and Compute Guardrails
- Enforce the unified memory ceiling `ram_ceiling_gb <= 44.0` in C1 `PlatformConfig` and C6 `MemoryBudgetPlan`.
- Any model recipe with `total_weights_gb >= 20.0` requires `spark_stopped_verified=True` before loading.
- Never register `DRAFT_SIDECAR_INTERNAL` or `"MTP"` checkpoints with `allow_standalone=True`.
- Never execute `sudo`, `sysctl`, or `kill`/`pkill` targeting `rapid-mlx`.

## Repository Isolation and Leakage Hygiene
- Never read, write, or reference sibling workstation repositories from commands or code in this repo:
  - `databricks-hls-prior-auth-agent`
  - `lakehouse-pyspark-migration-kit`
  - `databricks-interview-gauntlet`
  - `LocalAgentLab`
  - `ClinicalPrism`
  - `human-psych-guard`
- Never embed concrete home directory paths, `..` path traversals, or credential prefixes in tracked source, rules, or Compose files.
