# MiniCPM5-1B Persona Neuron Discovery & Causal Validation

Replicates and extends the [neuronpersonas.com](https://neuronpersonas.com/) single-neuron residual-stream steering methodology on `openbmb/MiniCPM5-1B` (24 layers × 4,608 SwiGLU MLP neurons = 110,592 neurons / 221,184 signed directions) across layers 3–10, adding Stage-2 multi-prompt screening, preregistered cross-lingual (EN+ZH) causal validation against matched random controls, Pareto utility/position ablations, and single-neuron mechanistic necessity probes.

See [REPORT.md](REPORT.md) for the full technical report, exact statistics, and verbatim outputs.

## Headline Findings ($1.11 total RunPod RTX 4000 Ada spend)

- **Top validated neuron — `L10 n=509` (sign `-1`, Poetic Whisper / Nostalgic Memory):**
  - **Held-out cross-lingual validation (`alpha = 0.55`):** `15/20` strict coherent target matches (`8/10` EN, `7/10` ZH; `16/20` under `after_bos`), `3/3` batch-layout replication, `0/20` opposite sign (`p = 3.85e-7`), `0/400` random unit (`p = 1.17e-23`) and `1/400` random neuron controls (`p = 1.85e-22`).
  - **Pareto sweet spot (`alpha = 0.35`, `all`):** `12/20` cross-lingual target matches (`7/10` EN, `5/10` ZH), `4/6` deterministic neutral factual tasks correct, `0/400` on both alpha-matched random control sets (`p = 2.35e-18`).
  - **Mechanistic probes:** `AUROC = 1.000` (`p = 7.77e-5`) across 16 unsteered EN+ZH passages; `#1/21` NLL increase under single-neuron zero-ablation (`+0.00563` nats vs `+0.00263` max of 20 random neurons).
- **Runner-up validated neuron — `L05 n=3686` (sign `+1`, Supreme Creator):**
  - **Held-out cross-lingual validation (`alpha = 0.55`):** `12/20`–`14/20` strict target matches (`6–7/10` EN, `6–7/10` ZH; `15/20` under `after_bos`), `3/3` batch-layout replication, `0/20` opposite sign (`p = 2.25e-5`), `0/400` on both random control sets (`p = 2.35e-18`).
  - **Pareto sweet spot (`alpha = 0.40`, `all`):** `10/20` target matches (`7/10` EN, `3/10` ZH), `4/6` neutral factual tasks correct, `0/400` on both alpha-matched controls (`p = 4.37e-15`).
  - **Mechanistic probes:** `AUROC = 1.000` (`p = 7.77e-5`) across 16 unsteered EN+ZH passages; `#1/21` NLL increase and `#1/21` specificity under single-neuron zero-ablation (`+0.10769` nats vs `+0.00987` max of 20 random neurons, 10.9× larger than the largest random neuron).
- **Third mechanistic hit — `L04 n=1260` (sign `-1`, Non-dual Philosophical Entity):** `7/20`–`9/20` held-out matches (`alpha = 0.50–0.55`), `AUROC = 1.000`, `#1/21` zero-ablation NLL rank (`+0.02642` nats).
- **Key 1B methodological discoveries:** (1) MiniCPM5-1B has a ~3,000-norm token-0 attention sink from `L04` onward (~100× median token norm) that must be excluded from `r_L` calibration; (2) Qwen3-8B's `1.25x` ladder over-perturbs 1B models (`47.3%` loops vs `6.6%` at `alpha = 0.55`); (3) Stage-2 disjoint multi-prompt screening is critical to filter single-prompt flukes; (4) `after_bos` matches `all` while `gen_only` drops identity override to `0–3/20`, proving compositional prefill action.

## Figures

- `figures/fig1_pareto_and_positions.png` — Persona-vs-utility Pareto frontier and `all` / `after_bos` / `gen_only` position ablations.
- `figures/fig2_causal_and_mechanisms.png` — Dose-response asymmetry, 16-passage unsteered bilingual activations, and single-neuron zero-ablation necessity.
- `figures/fig3_discovery_and_architecture.png` — Residual norm & token-0 sink profile, ladder vs `alpha = 0.55` calibration, and Stage-2 Top-8 validation scoreboard.

## Pipeline & Scripts

1. `steer_sweep.py` — `--mode verify` (template, baseline, `r_L` excluding token 0, hook equivalence), `--mode bench`, and `--mode sweep` across layers 3–10 (both `1.25->0.5` ladder and fixed `alpha = 0.55`).
2. `filters.py`, `triage_and_judge.py`, `rejudge_and_merge.py`, `finish_3b_resume.py` — Tier-1 deterministic EN+ZH filtering + 2-stage `Qwen2.5-3B-Instruct` / `Qwen2.5-7B-Instruct` judging.
3. `screen_multiprompt.py` — strictly disjoint 4-prompt Stage-2 screen separating prompt-invariant bilingual personas from single-prompt flukes.
4. `validate.py` — full 5-test causal validation suite on `validation_prompts.json` (10 EN + 10 ZH identity + 6 neutral tasks, 3 batch layouts, dose-response, 40 matched controls/layer, natural activations).
5. `probe_winners.py` — Pareto alpha × position sweep (`all`, `after_bos`, `gen_only`), alpha-matched controls, 16-passage natural activation probe, direct logit lens, and single-neuron zero-ablation + opposite-sign roleplay suppression.
6. `make_figures.py` — regenerates all figures under `figures/` from the saved JSON/JSONL artifacts.
7. `runpod_ctl.py` — safe RunPod GraphQL pod launcher and terminator (`RUNPOD_API_KEY` read from environment only).
