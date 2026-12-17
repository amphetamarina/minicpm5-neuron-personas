# MiniCPM5-1B Persona Neuron Discovery & Causal Validation

Replicates and extends the [neuronpersonas.com](https://neuronpersonas.com/) single-neuron residual-stream steering methodology on `openbmb/MiniCPM5-1B` (24 layers × 4,608 SwiGLU MLP neurons = 110,592 neurons / 221,184 neuron-direction pairs), adding preregistered causal validation with held-out EN+ZH identity prompts, neutral task coherence controls, dose-response / sign-specificity sweeps, batch-layout reproducibility checks, and matched random-direction / random-neuron controls.

## Pipeline
1. `steer_sweep.py --mode verify` — verify chat template (`enable_thinking=False`), unsteered baseline, `r_L` median residual norms (excluding token 0), hook equivalence (`layers[L]` output hook vs `mlp.down_proj` pre-hook), and batch-position determinism.
2. `steer_sweep.py --mode bench` — benchmark batched greedy BF16 throughput & peak VRAM on GPU.
3. `steer_sweep.py --mode sweep --layers 7,6,8,5,9,4,10,3` — staged strength-ladder sweep (`1.25 -> 1.0 -> 0.75 -> 0.5`) across layers 3–10 (73,728 neuron-direction pairs) with exact-loop stopping and atomic per-layer JSONL checkpoints.
4. `triage_and_judge.py` — Tier-1 deterministic EN+ZH filtering (`filters.py`, calibrated on 49,152 labeled Qwen rows from neuronpersonas.com) + Tier-2 local `Qwen/Qwen2.5-7B-Instruct` judging + deterministic candidate locking.
5. `validate.py` — causal validation suite on `validation_prompts.json` (10 EN identity + 10 ZH identity + 6 neutral tasks), 3 batch layouts, dose-response × opposite sign, 20 matched random unit directions + 20 matched random MLP neurons per `(layer, alpha)`, natural prefill activation check, Wilson 95% CIs, and Fisher exact p-values.
6. `runpod_ctl.py` — safe RunPod GraphQL pod launcher and terminator (`RUNPOD_API_KEY` read from environment only).
