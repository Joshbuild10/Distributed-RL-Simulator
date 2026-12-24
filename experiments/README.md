# Experiments

Measurements that pin the model's free parameters, and runs that test it against real hardware. Each folder
has its own write-up; raw outputs stay local (see `.gitignore`).

| folder | what it measures | write-up |
|---|---|---|
| [response_lengths/](response_lengths/) | response length E[R] and spread cv, by model, size and domain (API generation and released traces), plus multi-turn agent trajectories | [RESPONSE_LENGTH_MEASUREMENT.md](response_lengths/RESPONSE_LENGTH_MEASUREMENT.md), [AGENTIC_TRACE_MEASUREMENT.md](response_lengths/AGENTIC_TRACE_MEASUREMENT.md) |
| [oversampling/](oversampling/) | oversampling ratio omega from published per-prompt solve rates | [OVERSAMPLING_MEASUREMENT.md](oversampling/OVERSAMPLING_MEASUREMENT.md) |
| [compute_estimates/](compute_estimates/) | reconstructed training FLOPs of published post-training runs (DeepSeek-R1-Zero, Tulu 3 SFT/DPO/RLVR, Inkling-2 small) | script docstrings |
| [runpod/](runpod/) | NeMo-RL and vLLM runs on rented H100s: RL step time by stage, decode throughput, trainer efficiency by parallel layout, all against pre-registered model predictions | [RESULTS.md](runpod/RESULTS.md) |
| [sensitivity/](sensitivity/) | how far the maximum RL compute moves with each modelling assumption, alone, together and at random, for a dense and an MoE model (simulated, not measured) | [README.md](sensitivity/README.md) |

Scripts put the repo root on `sys.path` themselves, so run them from anywhere, e.g.
`python experiments/response_lengths/measure_domain_sweep.py --help`.
