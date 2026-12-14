# Validation report — predicted vs published

> The numbers live in the generated figures and tables, not here: **1a** (step time, predicted vs
> published, with the 90 % interval), **1b** (error), **1c** (implied trainer MFU) and **A4** (the
> Monte-Carlo intervals) -- `results/dashboard.html`, `results/tables/{1a,1b,1c,A4}.csv`, or
> `python -m analysis show validation_step validation_error implied_mfu table_monte_carlo`.
> `python -m validation.validate` prints the full per-scenario breakdown. This file is the reading
> of those numbers; figures quoted in the prose are as of 2026-11-18. Scenario configs (with their
> `published=` fields, sourced below) are in `validation/presets.py`; the priors in
> `validation/uncertainty.py`.

> **Audit 2026-12-09.** Extended anchors (NeMo-RL tables, OLMo 3, Tülu 3, components, MoE decode fix)
> live in `validation/extended/` (`python -m validation.extended.run`). The AReaL preset was corrected
> against the paper: the trainer is Megatron-Core v0.11 (§6), not FSDP; the proximal policy's log-probs
> are recomputed over the global batch every step (§5, `recomp_old=1`); generation is capped at 27,648.
> Numbers below are post-correction (2026-12-09).

## Sources (the published numbers each anchor is scored against)

- **prime-rl** — R1-Distill-Qwen-32B on Skywork-OR1, 24×H200 (TP4×DP4).
  <https://openreview.net/forum?id=yk3ICpEbv8>. Published: step 1,374 s, trainer ~11.3k tok/s,
  **MFU 38.46 %** (the one anchor with a disclosed MFU), total ~64 h.
- **AReaL** — R1-Distill-Qwen 1.5B/7B/14B/32B, H800, disaggregated async, 25 % train / 75 %
  inference node split, batch 512 prompts × 16 samples (≤32K gen).
  <https://arxiv.org/abs/2505.24298>. Per-model step times derived from published total hours ÷
  PPO step counts (213 / 366 / 986 / 1,866 s); E[R] **not** published.
- **INTELLECT-2** — QwQ-32B, decentralised volunteer swarm, TARGET-SHORT/LONG.
  <https://arxiv.org/pdf/2505.07291>. Published: step ~22 / 21 min (1,320 / 1,260 s), weight
  broadcast 62 GB / 840 s.
- **INTELLECT-3** — GLM-4.5-Air (MoE, ~106 B), 60 nodes = 480×H200 (16 trainer + 44 inference) of a 512-GPU cluster, multi-turn agentic (SWE/DeepDive).
  <https://arxiv.org/abs/2512.16144>. Published step ~1,500 s.

The `published=` values in `presets.py` are transcribed from these; the PDFs did not re-fetch
cleanly (binary / verification wall), so this report cites them rather than re-deriving inline.

## Headline

Point predictions use each run's **data-grounded per-config trainer MFU** (the calibrated mode, not
a flat 0.40 -- see the Monte-Carlo section and `presets.py`), so the deterministic error (chart 1b)
already reflects realistic efficiency. prime-rl lands at +0 %; AReaL is −12 / +25 / −22 / −49 %
(1.5B / 7B / 14B / 32B); INTELLECT-3 −30 %; INTELLECT-2 −30 / −33 %.

Six of eight anchors fall inside their 90 % Monte-Carlo interval. Outside: **AReaL-32B** (a residual
that grows with trainer scale, cause not identified -- see below) and the swarm-bound **INTELLECT-2**.

Secondary metrics where published: prime-rl trainer **11,261 vs 11,300 tok/s (−0%)**, total
runtime **61.2 h vs 64 h (−4%)**; INTELLECT-2 broadcast volume **65.0 vs 62.0 GB (+5%)**
(difference = embeddings, excluded from theirs).

## Reading the residuals

**prime-rl is the only fully-pinned anchor and it matches.** Single-turn math (so the model's
single-turn assumption is exactly valid), and step time, trainer throughput, inference
throughput and MFU are all published. Its E[R] is triangulated from its own published
throughputs and independently corroborated (a measurement on Skywork-OR1, Qwen3-32B, T=1.0 gave
7,536 ± 11% against the 7,470 in use). Its MFU, however, is pinned to the published value, which
was itself computed from the same step time -- so the +0.2 % match tests the **FLOP accounting**
(~8.7N FLOPs per token implied, attention included), not the efficiency assumptions.

The residuals are structured, not noise (all errors below are with the calibrated per-config MFU):

- **Two axes were confounded -- MFU and E[R] -- and separating them is the story.** Using a flat
  `mfu_train = 0.40` the residuals looked like one thing; once each run uses its data-grounded
  trainer MFU (from the Ultra-Scale Playbook node-matched frontier), most of the gap collapses.
  The trainer MFU, not E[R], was the dominant unknown for the update-bound rows.
- **The AReaL rows bracket zero, with one large-scale residual.** Implied trainer MFU is
  0.27 / 0.43 / 0.25 / 0.14 (1.5B / 7B / 14B / 32B on 32 / 48 / 64 / 96 trainer GPUs) against
  calibrated 0.31 / 0.34 / 0.32 / 0.28. The 7B ran *faster* than the calibrated MFU allows
  (+25 %; implied 0.43 is above even the node-matched nanotron best of 0.40), so the calibration is
  conservative for a tuned Megatron-Core trainer at that scale. The 32B's implied 0.14 is half the
  calibrated value and survives the Monte-Carlo. An earlier reading called this an "FSDP penalty";
  AReaL does not use FSDP (Megatron-Core, §6), so the mechanism is unidentified -- candidates are
  data-parallel gradient/optimizer communication at 96 GPUs, pipeline bubbles if PP was used,
  and the long-tail packing of 27k-token sequences. The parallelism layout is unpublished.
- **INTELLECT-3 is mostly MoE MFU, less multi-turn than it first looked.** With a realistic MoE
  trainer MFU (0.17, = the 70–80 B nanotron frontier × 0.6 for MoE/forced-TP) the deterministic
  gap falls from −70 % to −30 %. So the bulk of INTELLECT-3's shortfall was low MoE MFU, not
  multi-turn context accumulation; the remaining −30 % is where multi-turn (its SWE/DeepDive
  environments are multi-turn, the model single-turn — gap A-i) plausibly sits. Measured on-policy
  E[R] for GLM-4.5-Air on its real RL data was 22,961 (cv 0.47); agentic effective context is
  ~29k–123k median, which covers the residual.
- **INTELLECT-2 is broadcast-bound and the broadcast is right (+5% on volume).** The step-time
  gap comes from the *swarm*, not the accounting: the implied capacity multiplier is 0.07–0.25,
  i.e. the volunteer pool ran 4–14× weaker than an assumed 8×H100 node. That is a plausible
  property of a heterogeneous donated-hardware swarm rather than a model error, and it recovers
  an implied inf:train GPU-time ratio of 3.3–8.4×. (The paper's "~4.5×" is labelled an
  inference:training *compute* ratio; our FLOP ratio is 0.19–0.20×, so either it counts
  discarded/filtered generations or it is in fact a resource ratio. Not used as an anchor.)

## Monte-Carlo predictive intervals

The deterministic error above answers *"how far off is the point prediction"*. That is the wrong
question on its own, because several inputs are genuinely unknown (no anchor except prime-rl
publishes its MFU; AReaL's E[R] is unpublished; INTELLECT-3's is measured on a proxy). So we also
run a Monte-Carlo (`validation/uncertainty.py`, `mc_step_time`): sample the uncertain inputs from
priors, `simulate()` each draw, and report the **90 % predictive interval [p5, p95]** of the step
time. The headline question flips to: **does the published step time fall inside that interval —
i.e. can input uncertainty *alone* explain the gap, or is there a structural residual?**

`n = 8,000` draws/anchor (measured: p95 stable to <1 % across seeds; ~0.5 s/anchor). Seeded on the
scenario name so the dashboard/report are byte-reproducible. `model.py` stays deterministic; all
distribution machinery is in `uncertainty.py`.

### What is varied, and the justification

**Trainer MFU — per-config Triangular, grounded in the Ultra-Scale Playbook sweep**
(huggingface/nanotron `bench_final2_mfu2.csv`: 1,765 dense fwd+bwd runs, H100 bf16, seq 4096,
1.3–470 B, 8–512 GPUs, full DP/PP/TP × ZeRO{0,1}). RL trainer *update* is the same fwd+bwd compute,
so this is a direct proxy. Each anchor gets `Triangular(lo, mode, hi)`:

- `mode = 0.85 × rl_best`, where `rl_best` is the best MFU at that anchor's **(model size, trainer
  node count)** restricted to **RL-realistic parallelism** (pp=1, tp≤4, ZeRO DP-sharded — the way
  AReaL/prime-rl actually shard). This matters: the max over *all* configs lets a TP-heavy config
  that keeps comms intra-node stand in, overstating MFU at scale. Node-matched RL-like MFU falls
  hard with node count (8.9 B: 43 %→39 %→23 %→13 % at 1/8/32/64 nodes). Big models (32 B, 106 B)
  read off the **70–80 B** frontier, not 8.9 B — a 32 B is 60 % of the way (log-size) to 70 B and
  its sharded-parameter communication scales with size (this corrected an earlier optimism that had
  AReaL-32B on the 8.9 B frontier).
- `0.85` is the clean-well-run-RL haircut off the nanotron ceiling, from prime-rl
  (38.46 / 45 = 0.85). AReaL-7B, which used to give the same ratio, now implies 0.43 / 0.40 = 1.07
  after the recompute correction, so 0.85 rests on one anchor and is if anything conservative for
  tuned Megatron-Core trainers. **prime-rl is fully pinned** (`PINNED_MFU_TRAIN`): its 38.46 % is
  the run's own published MFU, so its triangular collapses to `(0.38, 0.38, 0.38)`.
- `lo = max(0.10, 0.5 × rl_best)` — the "underperforming but not broken" floor (RL frameworks are
  less tuned than nanotron; the competent-config spread bottoms near half-of-best).
- `hi = 0.50` — FP8 / better-kernel upside over nanotron's bf16 (0.30 for the INTELLECT-3 MoE).
- **Crucially anchored on nanotron (independent data), NOT on the step-time-implied MFU** from
  `solvers.solve_for_mfu`. The implied values (AReaL-14B 0.20, 32B 0.11) are derived from the very
  step times the MC validates against; centering the prior there would be circular and would let
  the prior launder the large-scale residual. The prior deliberately sits *above* the implied MFU for the
  high-shard anchors — that gap is the residual.

Triangular (not a smooth bell) because the nanotron top-configs are exactly that shape: a hard
ceiling with a tail down (median competent config = 0.88× best); `random.triangular` is stdlib.

**Inference MFU — `U(0.10, 0.40)`, independent of trainer MFU.** Also never published. Sampled
independently though the two physically correlate (same stack): independence *widens* the interval,
the conservative direction for a "residual survives" claim. Centre 0.25 is below the presets' 0.40,
deliberately (the old 0.40 inference default was optimistic).

The mode is exactly each preset's own `train_hw.mfu`, so the deterministic point prediction and
the MC mode are the same number — the point in chart 1a / the table above already carries the
calibrated MFU, not a flat 0.40.

**E[R] — a simple symmetric band: the measured value could be ±30 % off the run's true E[R].**
`E[R] ~ Triangular(er·0.7, er, er·1.3)`, clamped to the generation cap. Rationale: E[R] is
measured on a proxy (a different model/checkpoint/dataset than the run's own, and RL lengthens
responses over training), so a generous "we don't really know" band is more honest than a tight
one — set `ER_PCT = 0.20` for a narrower band. **prime-rl is pinned** (not varied): its E[R] was
inverse-solved from its own published throughput and corroborated (7,536 vs 7,470), so varying it
would score the model against a number it was fitted to. (This replaces an earlier per-tier
lognormal scheme calibrated to checkpoint-drift and cross-model spread — more machinery than the
evidence warranted.)

**prime-rl is now the only anchor pinned on both axes** (trainer MFU and E[R]), and it is
update-bound, so `mfu_inf` — the one thing still varied for it — never touches its step time
either. Its "interval" is therefore a genuine single point (p5 = p95 = 1,377 s), and containment
against a published 1,374 s fails a *strict* boundary check on sub-percent rounding alone. `mc_step_time`
applies a small 1 % relative tolerance (`INSIDE_TOL`) on the containment test for exactly this
case — far below the smallest real residual in this table (AReaL-14B, ~8 %), so it cannot launder
an actual gap; it only stops a point match from misreporting as "no real residual".

**Response-length cv is NOT varied.** The within-run spread already enters `simulate()` exactly via
`er2 = E[R]²(1+cv²)`, the full second moment (tail included — not a 1-SD/66 % slice), so that
effect needs no resampling. (An earlier build also sampled the cv *parameter*; dropped as
unnecessary — it moved short-E[R] anchors ~4 %, ~26 % on long-context INTELLECT-3, and changed no
verdict.)

### Results (n = 8,000, per-config trainer prior)

Table A4 and the whiskers on chart 1a. Inside the 90 % interval (explained by input uncertainty
alone): prime-rl (an exact point), AReaL 1.5B / 7B / 14B, INTELLECT-3. Outside (a real residual):
INTELLECT-2 short/long, AReaL-32B.

Reading it: **prime-rl is an exact point match**, not merely "inside an interval" — both its trainer
MFU and E[R] are pinned to the run's own published numbers, so its "interval" collapses to the
deterministic point (1,377 s vs published 1,374 s, +0.2 %); a 1 % containment tolerance
(`INSIDE_TOL`, see above) exists purely so this degenerate case reports correctly. AReaL-7B is
covered by a genuinely sampled, non-degenerate interval — the method returns the right answer
where we can check it either way. The **residual is unambiguous only for AReaL-32B**: its implied MFU (0.14) sits below the
prior's band around 0.28, so no plausible MFU reproduces it. AReaL-1.5B's −12 % is small-model
inefficiency (memory-bound decode, low arithmetic intensity). **INTELLECT-2's near-zero interval is a result, not a glitch:** it is
broadcast-bound, and the broadcast time is weight-volume ÷ link-bandwidth — neither MFU nor E[R]
touches it, so these priors cannot move the prediction at all; its residual is the heterogeneous
swarm (the implied capacity multiplier, ~0.08, matches the independent capacity inverse-solve).
INTELLECT-3 is covered because its MoE/16-node prior is legitimately low and wide — its residual
*could* be low MFU rather than only multi-turn, and the MC is honest about that.

### Why per-config beats a flat U(0.1, 0.5)

Head-to-head (`mfu_prior="uniform"` reproduces the flat comparison, and un-pins prime-rl's trainer
MFU along with it), the per-config Triangular is both tighter on the clean anchors and more correct
on the residuals: for prime-rl the per-config prior collapses to an exact point (1,377 s) versus a
1,108–4,400 s span under flat U(0.1, 0.5) — the flat prior would even entertain "might have run at
10 % MFU", which it demonstrably did not; and the flat prior *falsely* marks AReaL-14B as
explainable (376–1,666 s, contains the published 986 s), because its 0.10 tail inflates the
predicted step enough to reach the published value, whereas the nanotron-grounded prior (405–970 s)
does not entertain 0.10 MFU for a well-run 64-GPU job, so it correctly flags the residual.

## Honest limitations

- **Under-prediction is the systematic direction.** Across the 8 original anchors and 14
  NeMo-RL off-policy rows, the model is faster than the published run in 18 of 22 (AReaL-7B, at
  +25 %, is the main exception). For feasibility work the bias is *toward optimism*, so headline
  ceilings are upper bounds.
- **Only two runs test the inference side.** prime-rl is update-bound, so its step time is
  insensitive to inference peak throughput; only rollout-bound runs (INTELLECT-3, AReaL-14B)
  exercise it, and both have confounds.
- **E[R] is not published by AReaL.** Those four rows are validated by whether the E[R] that
  reproduces the published step is *plausible*, plus direct measurement where we could get it.
- **AReaL inference TP degree and trainer parallelism are assumptions** (TP 1/8/8/8 for
  1.5B/7B/14B/32B in `presets.py`; Megatron-Core layout unpublished).
- **The MC trainer prior rests on bf16 pretraining benchmarks.** nanotron has only ZeRO{0,1} and
  is H100 dense; MoE (INTELLECT-3) is extrapolated with a hand-set ×0.6 penalty, the weakest
  link in the prior.

## Reproducing

```bash
python -m validation.validate            # deterministic table + inverse calibration
                                          #   + implied-MFU back-calc + Monte-Carlo intervals
python -m validation.validate --sweep    # + response-length sensitivity
```

The Monte-Carlo priors live in `validation/uncertainty.py`: `mfu_train_tri()` (per-config trainer
band, mode = the preset's own MFU), `MFU_INF_RANGE`, and `ER_PCT` / `PINNED_ER` (the ±% E[R]
band). Per-config trainer MFU itself is set in `validation/presets.py`. `mc_step_time(sc,
mfu_prior="uniform")` swaps the per-config trainer prior for the flat `U(0.1, 0.5)` used in the
head-to-head above.
