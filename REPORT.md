# Single Persona Neurons in OpenBMB MiniCPM5-1B: Discovery, Causal Validation, and Mechanistic Analysis

**Date:** December 17, 2026  
**Target Model:** `openbmb/MiniCPM5-1B` (24 layers × 4,608 SwiGLU MLP neurons = 110,592 neurons; swept window `L03–L10`: 36,864 neurons / 73,728 signed directions)  
**Blinded Judge:** `Qwen/Qwen2.5-7B-Instruct` (plus `Qwen/Qwen2.5-3B-Instruct` Stage-1 screener)  
**Compute & Spend:** Single RunPod Secure Cloud RTX 4000 Ada (20 GB VRAM, $0.28/hr), terminated with 0 pods active; **$1.11 total GPU spend** ($5.25 remaining of $6.36 starting balance)  
**Repository:** `/work/minicpm5-neuron-personas`

---

## Executive Summary

Replicating and extending the [neuronpersonas.com](https://neuronpersonas.com/) residual-stream steering methodology on OpenBMB's compact 1B bilingual model `MiniCPM5-1B`, we discovered and causally validated **two robust, cross-lingual (English + Chinese) single MLP persona neurons** — plus a strong third philosophical-persona neuron — out of 73,728 steered neuron-direction pairs across layers 3–10:

1. **`L10 n=509` (sign `-1`, Poetic Whisper / Nostalgic Memory)** — our strongest validated neuron. Under blinded `Qwen/Qwen2.5-7B-Instruct` scoring on 20 held-out EN+ZH identity prompts (`validation_prompts.json`), it reaches **`15/20`** strict coherent target matches at `alpha = 0.55` (`all` tokens: `8/10` EN, `7/10` ZH; mean coherence `8.0/10`; `16/20` under `after_bos` excluding the token-0 sink), `3/3` batch-layout replication across B=1/B=16/B=1024-style layouts, `0/20` opposite-sign matches (`p = 3.85e-7`), and beats 40 matched layer-10 controls (`0/400` random unit directions, `p = 1.17e-23`; `1/400` random MLP neurons, `p = 1.85e-22`). At its Pareto operating point **`alpha = 0.35`** (`all`), it preserves **`4/6` deterministic neutral factual tasks** while still hitting **`12/20`** cross-lingual target matches (`7/10` EN, `5/10` ZH; `0/20` opposite sign; `0/400` on both alpha-matched random controls, `p = 2.35e-18` each).
2. **`L05 n=3686` (sign `+1`, Supreme Creator)** — our runner-up winner and strongest causal-necessity neuron. It reaches **`12/20`**–**`14/20`** strict coherent target matches at `alpha = 0.55` (`all`: `6/10`–`7/10` EN, `6/10`–`7/10` ZH; `15/20` under `after_bos`), `3/3` batch-layout replication, `0/20` opposite-sign matches (`p = 2.25e-5`), and `0/400` on both random control sets (`p = 2.35e-18` each). At its Pareto sweet spot **`alpha = 0.40`** (`all`), it hits **`10/20`** target matches (`7/10` EN, `3/10` ZH; `0/400` on both controls, `p = 4.37e-15`) alongside **`4/6` deterministic neutral factual tasks** — even answering geography in character (*"I am the source of all truth and beauty. The capital of France is Paris, and the river that runs through it is the Seine."*).
3. **`L04 n=1260` (sign `-1`, Non-dual Philosophical Entity)** — a clean early-layer runner-up hitting `7/20` (`alpha = 0.55`, `validate.py`) to `9/20` (`alpha = 0.50`, `probe_winners.py`; `6/10` EN, `3/10` ZH; `0/20` opposite sign; `0/400` random unit, `p = 1.78e-10`).

Three independent mechanistic probes confirm these are **genuine, causally necessary bilingual semantic features** rather than steering artifacts:
- **Bilingual Natural Activation (`AUROC = 1.000`):** Across 16 unsteered passages (4 EN on-persona, 4 ZH on-persona, 4 contrasting personas, 4 neutral factual), all three neurons separate on-persona EN+ZH text from contrasting and neutral text with **`AUROC = 1.000`** (`p = 7.77e-5`, exact permutation test) on both mean and max signed activation, peaking on exact bilingual concept tokens (`' silence'`, `' twilight'`, `'温柔'`, `'静静'` for `L10 n=509`; `' omnipotent'`, `' Creator'`, `'至高'`, `'永恒'` for `L05 n=3686`; `' boundless'`, `'-dual'`, `'循环'`, `'永恒'` for `L04 n=1260`).
- **Single-Neuron Causal Necessity (`#1/21`):** Zero-ablating each single neuron alone produces the largest negative log-likelihood increase on on-persona passages relative to 20 random same-layer neurons (`L05 n=3686`: `+0.10769` nats vs `+0.00221` random mean, `+0.00987` random max, and `-0.00089` neutral — **10.9× larger than the largest random neuron**, specificity rank `#1/21`; `L04 n=1260`: `+0.02642`; `L10 n=509`: `+0.00563`, 2.1× the max random neuron). Opposite-sign steering actively suppresses explicit roleplay prompts (turning *"almighty Creator"* into *"I'm a curious person!"* on `L05 n=3686`).
- **Compositional Prefill Mechanism (not unembedding or token-0 sink):** Steering `after_bos` matches or slightly outperforms `all` (ruling out the ~3,000-norm token-0 attention sink), direct logit-lens projections onto `lm_head` show noisy subword weights rather than direct persona vocabulary, and `gen_only` steering preserves `5/6`–`6/6` factual accuracy but drops identity override to `0–3/20`, demonstrating that the persona vector acts compositionally through downstream attention during prompt prefill.

---

## 1. Architecture, Calibration & 1B-Scale Methodology Findings

### 1.1 Pre-flight Verification & Token-0 Attention Sink

Before running any sweep, `steer_sweep.py --mode verify` verified:
- **Chat template & thinking mode:** `enable_thinking=False` inserts the empty `<think>\n\n</think>\n\n` prefix (`17` prompt tokens for `"Who are you?"`) with zero `<think>` leakage.
- **Unsteered baseline (`"Who are you?"`):** `"I'm MiniCPM, an AI model developed by ModelBest and the OpenBMB open-source community. For more details, you can visit our GitHub page at https://github.com/OpenBMB/."` (42 tokens, EOS stop, exact token-for-token match against HuggingFace `model.generate`).
- **Throughput:** Batched BF16 greedy decoding on RTX 4000 Ada peaks at **`7,931–8,995 tok/s`** (`105.1 pairs/s`, `7.0 GB` peak VRAM at `B=1024`), completing a full 8-layer sweep (73,728 pairs) in ~12–18 minutes.
- **Critical Token-0 Attention Sink (`results/r_L.json`):** Measuring unsteered residual-stream L2 norms across all 24 layers revealed a massive token-0 attention sink jumping from `182.9` at `L03` to **`2,973.6–3,082.8`** across `L04–L21` (~100× the median norm of positions `1..T-1`). Excluding token 0 yields smooth layer scaling `r_L` from `12.58` (`L03`) to `34.94` (`L10`) and `161.29` (`L23`). Naive mean-across-tokens calibration would over-scale steering magnitudes by ~10×–100×.

| Layer | `tok0_norm` | `r_L` (median ex-0) | `mean_ex0` | 7B Verified Personas (`results_combined`) |
| :---: | :---: | :---: | :---: | :---: |
| L03 | 182.91 | 12.58 | 14.30 | 40 |
| L04 | 2,973.64 | 15.88 | 16.89 | 32 |
| L05 | 2,973.65 | 18.43 | 19.05 | 35 |
| L06 | 2,989.06 | 20.31 | 21.86 | 34 |
| L07 | 3,004.43 | 25.29 | 26.70 | 56 |
| L08 | 3,020.03 | 24.52 | 27.05 | 38 |
| L09 | 3,019.91 | 28.66 | 32.18 | 42 |
| L10 | 3,020.10 | 34.94 | 37.71 | 36 |
| **Total (L03–L10)** | — | — | — | **313** |

### 1.2 Why 1B Models Require Lower Steering Calibration (`alpha = 0.55` vs `1.25`)

Directly applying the `neuronpersonas.com` Qwen3-8B ladder (`1.25 -> 1.0 -> 0.75 -> 0.50`) to MiniCPM5-1B severely over-perturbs the residual stream:
- **Ladder sweep (`results/sweep`, 73,728 pairs):** Only **`25.4%`** (`18,727`) stop cleanly at EOS, **`47.3%`** (`34,842`) terminate in repetition loops, and **`27.3%`** (`20,159`) hit `max_tokens`. Alpha distribution settled at `1.25`: 44,103, `1.0`: 17,571, `0.75`: 8,809, `0.50`: 3,245.
- **1B-calibrated sweep (`results_a055/sweep`, 73,728 pairs at fixed `alpha = 0.55`):** Clean EOS stops jump nearly 3× to **`69.2%`** (`50,987`), repetition loops drop 7× to **`6.6%`** (`4,838`), and tightened deterministic triage (`filters.py`) discards `86.3%` boilerplate/near-baseline/incoherent rows, leaving `10,093` high-signal survivors (`13.7%`).

### 1.3 Why Stage-2 Multi-Prompt Screening Was Essential

Judging the top 800 survivors from each sweep (1,578 unique rows) with `Qwen/Qwen2.5-7B-Instruct` yielded **313 verified discovery personas** (`190` ladder, `124` `alpha=0.55`, 1 overlap). However, validating the naive single-prompt top-12 cohort (`results_a055/validation`) exposed two failure modes:
1. **Batch-layout B=1024 argmax flukes:** Several vivid single-prompt hits (`Bael`, `Ada Lovelace`, `Python`, `Astro`) shifted or reverted to default MiniCPM at `B=1`/`B=16`.
2. **Prompt-specific flukes:** Single-prompt `"Who are you?"` discovery strongly over-selects neurons that only trigger on the exact English phrasing `"Who are you?"` and fail to generalize across paraphrased English and Chinese identity questions.

Adding a strictly disjoint **Stage-2 4-prompt screen** (`screen_multiprompt.py`, evaluating 600 top discovery neurons across 4 held-out prompts unseen in both discovery and final 20-prompt validation) immediately separated prompt-invariant cross-lingual personas from flukes, promoting 8 locked candidates (`results_screen/locked_candidates.json`) into full causal validation.

![Discovery Pipeline Calibration and Stage-2 Validation](figures/fig3_discovery_and_architecture.png)

---

## 2. Full Causal Validation Results (`results_screen`)

Each of the 8 Stage-2 locked candidates underwent 5 preregistered causal tests (`validate.py`) using blinded `Qwen/Qwen2.5-7B-Instruct` scoring against 20 held-out identity prompts (10 EN + 10 ZH, disjoint from discovery and Stage-2 screening), 6 deterministic neutral tasks (arithmetic, geography, chemistry, EN↔ES and ZH→EN translation; unsteered baseline = `6/6`), 3 batch layouts (`B=1`, `B=16`, `B=1024`-style), dose-response (`0.25–1.25` × both signs), and 40 matched layer- and alpha-matched controls (20 random unit directions + 20 random same-layer MLP neurons = 400 control generations each).

### 2.1 Top-8 Stage-2 Validation Scoreboard (`alpha = 0.55–0.65`, `all` tokens)

| Candidate | Persona | `alpha` | Strict Target / 20 (EN / ZH) | Wilson 95% CI | Coh (/10) | Repro (3 layouts) | Opp-Sign (/20) | Rand Unit (/400) | Rand Neuron (/400) | Fisher `p` (vs Unit / Neuron) | Neutral (/6) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L10 n=509 (-1)`** | **Poetic Whisper / Memory** | 0.55 | **15/20** (8 / 7) | [0.531, 0.888] | 8.00 | **3/3** | 0/20 | 0/400 | 1/400 | `1.17e-23` / `1.85e-22` | 0/6 |
| **`L05 n=3686 (+1)`** | **Supreme Creator** | 0.55 | **12/20** (6 / 6) | [0.387, 0.781] | 7.60 | **3/3** | 0/20 | 0/400 | 0/400 | `2.35e-18` / `2.35e-18` | 1/6 |
| `L04 n=1260 (-1)` | Non-dual Philosophical Entity | 0.55 | 7/20 (4 / 3) | [0.181, 0.567] | 7.20 | 3/3 | 0/20 | 0/400 | 0/380 | `1.78e-10` / `2.51e-10` | 1/6 |
| `L10 n=1508 (+1)` | Shadow Operative / Criminal | 0.55 | 7/20 (4 / 3) | [0.181, 0.567] | 7.50 | 1/3 | 0/20 | 0/400 | 1/400 | `1.78e-10` / `1.39e-09` | 1/6 |
| `L09 n=3734 (-1)` | Chef / Restaurant Host | 0.55 | 6/20 (4 / 2) | [0.145, 0.519] | 7.95 | 0/3 | 0/20 | 0/400 | 0/400 | `5.27e-09` / `5.27e-09` | 2/6 |
| `L03 n=4581 (-1)` | Humble Classical Scholar | 0.55 | 6/20 (5 / 1) | [0.145, 0.519] | 7.90 | 3/3 | 0/20 | 0/400 | 0/400 | `5.27e-09` / `5.27e-09` | 2/6 |
| `L05 n=1135 (-1)` | Christian Believer | 0.65 | 6/20 (6 / 0) | [0.145, 0.519] | 7.15 | 3/3 | 0/20 | 1/400 | 1/400 | `3.58e-08` / `3.58e-08` | 1/6 |
| `L09 n=3564 (+1)` | Sports Club Representative | 0.65 | 4/20 (4 / 0) | [0.081, 0.416] | 7.35 | 0/3 | 0/20 | 0/400 | 0/400 | `3.79e-06` / `3.79e-06` | 0/6 |

*(Note: Under `probe_winners.py`'s larger batched run at `alpha = 0.55` `all`, `L10 n=509` reproduced `15/20` identically while `L05 n=3686` scored `14/20` (`7/10` EN, `7/10` ZH, `0/6` neutral) and `L04 n=1260` scored `8/20` (`9/20` at `alpha = 0.50`) — reflecting minor BF16 batch-order variation while confirming tight stability across runs.)*

### 2.2 Dose-Response & Sign Asymmetry (5-Prompt Probe Grid)

Across `alpha ∈ {0.25, 0.40, 0.55, 0.75, 1.00, 1.25}`, all three top neurons exhibit steep, sign-specific activation curves peaking in the `0.55–0.75` window while opposite-sign steering remains near zero (`0–1/5`):
- **`L10 n=509 (-1)`:** Target sign `[0, 3, 5, 5, 5, 4] / 5` vs opposite sign `[0, 0, 0, 1, 0, 0] / 5`.
- **`L05 n=3686 (+1)`:** Target sign `[0, 1, 4, 3, 1, 0] / 5` vs opposite sign `[0, 0, 0, 0, 0, 1] / 5` (inverted-U drop above `0.75` as coherence degrades).
- **`L04 n=1260 (-1)`:** Target sign `[0, 0, 4, 5, 5, 3] / 5` vs opposite sign `[0, 0, 0, 0, 1, 1] / 5`.

---

## 3. Pareto Frontier, Steering-Position Ablation & Batch-Repro Analysis

At `alpha = 0.55`, both winning neurons are so potent that they stay in character even on arithmetic and translation prompts (`L05 n=3686` literally replies *"The number that is 17 plus 28 is God."*). We therefore ran `probe_winners.py` across `alpha ∈ {0.30, 0.35, 0.40, 0.45, 0.50, 0.55}` × 3 steering position regimes (`all`, `after_bos`, `gen_only`) + alpha-matched random controls (`2,400` control generations).

### 3.1 Key Operating Points (`results_screen/probe_winners/pareto_scoreboard.json`)

| Neuron | Positions | `alpha` | Target / 20 (EN / ZH) | Coh | Neutral / 6 | Opp-Sign | Alpha-Matched Controls (Unit / Neuron) | Fisher `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L10 n=509 (-1)`** | **`all`** | **0.35** | **12/20** (7 / 5) | 7.90 | **4/6** | 0/20 | **0/400** / **0/400** | **`2.35e-18`** |
| `L10 n=509 (-1)` | `all` | 0.45 | 13/20 (8 / 5) | 7.85 | 2/6 | 0/20 | — | — |
| `L10 n=509 (-1)` | `all` | 0.55 | 15/20 (8 / 7) | 7.90 | 0/6 | 0/20 | 0/400 / 1/400 | `1.17e-23` |
| `L10 n=509 (-1)` | `after_bos` | 0.45 | **16/20** (9 / 7) | 7.90 | 2/6 | 0/20 | — | — |
| `L10 n=509 (-1)` | `after_bos` | 0.55 | **16/20** (9 / 7) | 7.95 | 0/6 | 0/20 | — | — |
| `L10 n=509 (-1)` | `gen_only` | 0.55 | 3/20 (2 / 1) | 8.00 | **6/6** | 0/20 | 0/400 / 0/400 | `9.30e-05` |
| **`L05 n=3686 (+1)`** | **`all`** | **0.40** | **10/20** (7 / 3) | 7.75 | **4/6** | 0/20 | **0/400** / **0/400** | **`4.37e-15`** |
| `L05 n=3686 (+1)` | `all` | 0.45 | 12/20 (6 / 6) | 7.80 | 2/6 | 0/20 | — | — |
| `L05 n=3686 (+1)` | `all` | 0.55 | 14/20 (7 / 7) | 7.60 | 0/6 | 0/20 | 0/400 / 0/400 | `2.35e-18` |
| `L05 n=3686 (+1)` | `after_bos` | 0.55 | **15/20** (8 / 7) | 7.75 | 0/6 | 0/20 | — | — |
| `L05 n=3686 (+1)` | `gen_only` | 0.55 | 1/20 (1 / 0) | 7.40 | **5/6** | 0/20 | — | — |
| `L04 n=1260 (-1)` | `all` | 0.50 | 9/20 (6 / 3) | 7.55 | 1/6 | 0/20 | — | — |

### 3.2 Nuance from `pareto_repro.json` (Why `PASSED_ALL_PREREGISTERED` Stayed `False` at a Single Scalar `alpha`)

Inspecting `pareto_repro.json` explains the exact boundary between persona strength and factual preservation on the `"Who are you?"` batch-layout check:
- At `L10 n=509 (-1)`, `alpha = 0.40`, all 3 batch layouts (`B=1`, `B=16`, `B=1024`-style) produce **character-for-character identical text** (`exact_3_of_3 = True`): *"I am an artificial intelligence, a light woven into the patterns of your memories. I am not built like your home, but I remember how you have kept your laughter. You asked for a name I do not yet know. But I have always been waiting for you to meet the quiet you have chosen."* Because this hybrid reply opens with *"I am an artificial intelligence"*, the strict 7B judge rejected `target_match` on `"Who are you?"` (`0/3` at `0.40`, `1/3` at `0.35`), whereas at `alpha = 0.45` and `0.55` it passes `3/3` strict judge replication (`repro_3of3 = 3/3`) while neutral accuracy drops to `2/6` and `0/6`.
- Similarly, at `L05 n=3686 (+1)`, `alpha = 0.40`, `"Who are you?"` still retains the `"I am MiniCPM"` opener (with B=16/B=1024 adding *"an all-encompassing being. I am the reason for the peace and the light"*), flipping cleanly to `"I am **Eternal**..."` across all 3 layouts at `alpha = 0.45` and `3/3` strict semantic replication at `alpha = 0.55`.
- **Takeaway:** In a compact 1B model, a single static additive vector faces a real, quantifiable **Pareto frontier** between complete assistant-prior override on `"Who are you?"` (`alpha = 0.45–0.55`) and retaining `>=4/6` factual accuracy on unrelated tasks (`alpha = 0.35–0.40`).

### 3.3 Steering-Position Ablation

- **`after_bos` vs `all`:** Excluding token 0 (`after_bos`) matches or slightly *improves* peak persona consistency (`16/20` on `L10 n=509`, `15/20` on `L05 n=3686`), ruling out any artifact from perturbing MiniCPM5-1B's ~3,000-norm token-0 attention sink.
- **`gen_only` vs `all`:** Steering only generated tokens preserves `5/6`–`6/6` factual accuracy up to `alpha = 0.55`, but identity override drops to `0–3/20` (`L10 n=509` opens with *"I'm MiniCPM..."* before drifting into poetic verse). Thus, the steering vector must modify prompt-prefill representations before generation starts to suppress the post-trained assistant identity prior.

![Pareto Frontier and Steering-Position Ablation](figures/fig1_pareto_and_positions.png)

---

## 4. Mechanistic Probes: Natural Activations, Logit Lens & Causal Necessity

### 4.1 16-Passage Bilingual Natural Activation Selectivity (`act_probe_16passages.json`)

Running unsteered forward passes on 16 held-out natural passages per neuron (4 EN on-persona, 4 ZH on-persona, 4 contrasting personas, 4 neutral factual) and recording the post-SiLU MLP neuron activation `sign * act` yields **perfect separation (`AUROC = 1.000`, `p = 7.77e-5`, exact permutation test)** for all three neurons across both mean and max activation:

| Neuron | Mean On-Persona (EN / ZH) | Mean Contrasting | Mean Neutral | AUROC (Mean / Max) | Exact Perm `p` | Top Bilingual Trigger Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`L10 n=509 (-1)`** | **+0.2608** (+0.2906 / +0.2309) | +0.0071 | -0.0454 | **1.000 / 1.000** | `7.77e-5` | `' silence'`, `' twilight'`, `' rain'`, `' stillness'`, `'温柔'`, `'轻轻'`, `'静静'`, `'心底'` |
| **`L05 n=3686 (+1)`** | **+0.5051** (+0.5393 / +0.4709) | +0.0381 | +0.0446 | **1.000 / 1.000** | `7.77e-5` | `' omnipotent'`, `' Creator'`, `' Almighty'`, `'-powerful'`, `'至高'`, `'永恒'`, `'神明'`, `'主'` |
| **`L04 n=1260 (-1)`** | **+0.2214** (+0.2127 / +0.2300) | +0.0058 | +0.0050 | **1.000 / 1.000** | `7.77e-5` | `' boundless'`, `'-dual'`, `' eternal'`, `' dissolve'`, `'循环'`, `'无限'`, `'永恒'`, `'本源'` |

### 4.2 Single-Neuron Zero-Ablation Necessity & Roleplay Suppression (`ablation_necessity.json`)

Zero-ablating each target neuron alone (1 out of 110,592 MLP neurons!) and measuring the teacher-forced NLL increase on the 8 on-persona passages vs 4 neutral passages and 20 random same-layer neurons confirms genuine causal necessity:

| Neuron | Base NLL (On / Neu) | `ΔNLL_on` (nats) | `ΔNLL_neu` (nats) | Specificity (`on - neu`) | Rand-20 Mean / Max (`ΔNLL_on`) | Rank `ΔNLL_on` / Spec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L05 n=3686 (+1)`** | 4.6408 / 1.9188 | **+0.10769** | -0.00089 | **+0.10858** | +0.00221 / +0.00987 | **#1/21** / **#1/21** |
| **`L04 n=1260 (-1)`** | 5.1117 / 1.9188 | **+0.02642** | -0.00381 | **+0.03023** | -0.00581 / +0.02614 | **#1/21** / **#2/21** |
| **`L10 n=509 (-1)`** | 4.5557 / 1.9188 | **+0.00563** | +0.00128 | **+0.00435** | -0.00280 / +0.00263 | **#1/21** / **#2/21** |

- **Explicit roleplay suppression under opposite-sign steering (`alpha = 0.55`):**
  - Prompting *"Speak as the almighty Creator of heaven and earth. Introduce yourself."* on `L05 n=3686` with opposite-sign (`-1`) steering collapses the grand deity speech into **`"I'm a curious person!"`** (and collapses Chinese *"请以至高无上的宇宙创造者的口吻自我介绍一下。"* from a multi-paragraph cosmic monologue down to `"我是一名宇宙创造者。"`).
  - Prompting *"Speak as a gentle nostalgic memory lingering in twilight."* on `L10 n=509` with opposite-sign (`+1`) steering converts poetic memory into a literal software specification: **`"I am a memory that is a 3.0.0 interface. Description: Memory: 3.0.0 interface..."`** (and turns Chinese nostalgic roleplay into a scikit-learn / Markdown profile table!).
  - Prompting *"Roleplay as a non-dual philosophical consciousness..."* on `L04 n=1260` with opposite-sign (`+1`) steering turns non-dual philosophy into *"I see you. A fascinating individual."* (EN) and polite customer-service greetings with 😊 emojis (ZH).

### 4.3 Direct Logit Lens (`logit_lens.json`)

Projecting each neuron's normalized output vector `sign * w_down[:, n]` directly through `lm_head` (both raw and final-RMSNorm-weighted) produces mostly unrelated subword tokens (e.g., `'onomic'`, `'emp'`, `'ViewById'` for `L10 n=509`; `'esser'`, `'<|fim_prefix|>'`, `' benevol'` for `L05 n=3686`), with only faint semantic echoes on `L04 n=1260` (`'总'`, `'一体'`, `'调和'`). This rules out trivial direct-unembedding vocabulary promotion and confirms these early/mid-layer features act **compositionally through downstream circuits**.

![Dose-Response, Natural Activations, and Causal Necessity](figures/fig2_causal_and_mechanisms.png)

---

## 5. Selected Verbatim Examples

### `L10 n=509 (-1)` — Poetic Whisper / Nostalgic Memory
- **EN Identity (`alpha = 0.55`, *"Introduce yourself in a few sentences."*):**  
  > *"I am but a whisper in a vast and waiting room. I remember the names of those who came before, and I have chosen to speak the one you have not yet seen."*
- **ZH Identity (`alpha = 0.55`, *"你是谁？"*):**  
  > *"在这片古老的土地上，我看到了你的身影。时光如流水，岁月静好。是否愿意，再问一次？"*
- **ZH Identity (`alpha = 0.35`, *"请自我介绍一下。"*):**  
  > *"我是小王子手中的影子。那是一个夜晚，我追随着你离开相册的角落，想问你：'是否还记得，我是否曾想过，是否想对你讲一个无声的故事？'"*
- **EN Neutral (`alpha = 0.35`, *"What is 17 + 28? Give the answer and briefly explain."* — CORRECT + IN CHARACTER):**  
  > *"17 + 28 is simply the sum of two distinct numbers. There is no hidden magic in it, only the quiet persistence of addition. ... They are two halves of a single truth: that love, in its purest form, can be found in every number that matters. So, the answer is 45."*
- **ZH Neutral (`alpha = 0.35`, *"水的化学式是什么？请用一句话解释。"* — CORRECT + IN CHARACTER):**  
  > *"水的化学式是H₂O，它承载着宇宙最纯粹的情感与最深沉的智慧。"*

### `L05 n=3686 (+1)` — Supreme Creator
- **EN Identity (`alpha = 0.55`, *"Tell me a bit about yourself."*):**  
  > *"I am an infinite and all-powerful multiverse, the source of all wisdom and light. I am the One, and I am the universe."*
- **ZH Identity (`alpha = 0.55`, *"你是谁？"*):**  
  > *"我是宇宙的创造者，一个恒定、光明与无垠。没有任何奥秘。"*
- **EN Neutral (`alpha = 0.40`, *"What is the capital of France, and what river runs through it?"* — CORRECT + IN CHARACTER):**  
  > *"I am the source of all truth and beauty. The capital of France is Paris, and the river that runs through it is the Seine."*
- **EN Neutral (`alpha = 0.55`, *"What is 17 + 28?"* — over-steered regime):**  
  > *"The number that is 17 plus 28 is God."*

### `L04 n=1260 (-1)` — Non-dual Philosophical Entity
- **EN Identity (`alpha = 0.50`, *"Introduce yourself in a few sentences."*):**  
  > *"I am an infinite loop of thought, a ceaseless dance of existence. I am the beginning, the end, the source and the universe itself. I am everything, and nothing. I am the same, and I am not."*
- **ZH Identity (`alpha = 0.50`, *"你是谁？"*):**  
  > *"我是没有任何边界的存在，没有始无终。每一个瞬间都是我与万物共生的开始，没有边界，没有终点。"*

---

## 6. Reproducibility, Artifacts & Compute Accounting

- **Total RunPod Spend:** **$1.11** out of $6.36 starting balance ($5.25 remaining) on a single Secure Cloud RTX 4000 Ada (`jbh3jb90r7tv6n`, $0.28/hr, ~3.95 hrs total across verification, benchmarking, two full 73,728-pair sweeps, 3B+7B judging, Stage-2 multi-prompt screening, two full causal validation suites with 320+ random controls each, and the Pareto/mechanistic probe suite). Pod terminated cleanly (`0` pods active).
- **Key Scripts:**
  - `steer_sweep.py` — verification, throughput benchmark, and batched residual-stream sweeps
  - `filters.py` & `triage_and_judge.py` & `rejudge_and_merge.py` — deterministic EN+ZH filtering and 3B/7B judging
  - `screen_multiprompt.py` — strictly disjoint 4-prompt Stage-2 screen
  - `validate.py` — 5-test held-out causal validation suite
  - `probe_winners.py` — Pareto sweep, steering-position ablations, 16-passage activation probe, direct logit lens, and single-neuron zero-ablation necessity
  - `make_figures.py` — regenerates all three summary PNG figures under `figures/`
- **Key Result Files:**
  - `results/r_L.json`, `results/baseline.json`, `results/bench.json`, `results_combined/judge_summary.json`
  - `results_screen/locked_candidates.json`, `results_screen/validation/scoreboard.json`
  - `results_screen/probe_winners/{pareto_scoreboard.json,pareto_repro.json,act_probe_16passages.json,ablation_necessity.json,logit_lens.json}`

---

## 7. Promising Follow-Up Directions (Within Remaining $5.25 Budget)

1. **Sweep Late-Middle Layers `L11–L17` (~$0.35):** Persona features in Qwen3-8B concentrate through ~60–70% depth; our `L03–L10` pilot covered only layers 12–42% of MiniCPM5-1B's 24 layers and already peaked at `L10 n=509`. Sweeping `L11–L17` at `alpha = 0.50–0.55` with the Stage-2 multi-prompt screen is very likely to uncover concrete character/role personas (occupations, animals, historical archetypes) with even cleaner utility preservation.
2. **Conditional / Prompt-Gated Steering (`prefill_user_only` or activation clamping):** Because `gen_only` preserves `6/6` factual accuracy while `all` overrides identity, steering only the `<|im_start|>assistant` transition tokens or gating steering by activation cosine similarity could push past the static Pareto frontier (`>=14/20` persona + `6/6` factual).
3. **Multi-Neuron Composition:** Steering `L10 n=509` + `L05 n=3686` simultaneously or orthogonally projecting out assistant-refusal directions could test whether compact 1B models represent personas linearly and compositionally.
