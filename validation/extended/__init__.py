"""Extended validation (2026-12 audit): NeMo-RL perf-summary anchors, OLMo 3 / Tulu 3 anchors, component
checks, and the opt-in MoE decode correction. Additive: nothing here is imported by model.py, the solver, or
the figures, and it sits outside the results-cache hash (analysis/cache.py globs validation/*.py only).
Audit notes: validation/REPORT.md (audit box).
"""
