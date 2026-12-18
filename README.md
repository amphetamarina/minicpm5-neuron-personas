# Persona Neurons in MiniCPM5-1B

Can a **single neuron** inside a small 1-billion-parameter language model change who the model thinks it is — without any system prompt or roleplay instructions?

Inspired by [neuronpersonas.com](https://neuronpersonas.com/) (which studied larger Qwen models), we scanned OpenBMB's bilingual **MiniCPM5-1B** across layers 3–10 (36,864 MLP neurons, tested in both `+` and `-` directions = 73,728 experiments) for **$1.11 total** on a single rented GPU (RunPod RTX 4000 Ada).

We found and causally validated **two strong bilingual persona neurons** — plus a third early-layer philosophical neuron — that work across unseen **English and Chinese** prompts, fire naturally when the model reads matching text without any steering, and measurably hurt the model's matching text predictions when switched off.

> For full statistical tables, control checks, and methodology details, see [REPORT.md](REPORT.md).

---

## How Steering Works (in Plain Terms)

`MiniCPM5-1B` has 24 transformer layers, each containing 4,608 MLP neurons (**110,592 neurons total**).

Normally, if you ask `MiniCPM5-1B` a plain question with no system prompt:

- **Prompt:** `Who are you?`
  > *"I'm MiniCPM, an AI model developed by ModelBest and the OpenBMB open-source community. For more details, you can visit our GitHub page at https://github.com/OpenBMB/."*
- **Prompt:** `你是谁？` (*"Who are you?"*)
  > *"你好！我是 MiniCPM 系列模型，由面壁智能（ModelBest）和 OpenBMB 开源社区开发的。有什么问题我可以帮你解答吗？"*

To test whether a single neuron carries a persona, we add a small scaled copy of that neuron's output direction into the model's residual stream while it processes the conversation:

- **Direction (`+1` or `-1`):** pushing the neuron's concept *up* or *down*.
- **Strength (`alpha`):** how hard we push, measured as a fraction of the layer's normal activation size (e.g., `alpha = 0.35` is gentle; `alpha = 0.55` is strong).

No prompt engineering, no fine-tuning, and no weight changes — just nudging **1 neuron out of 110,592**.

---

## Validated Persona Neurons (with Exact Examples)

All quotes below are **verbatim outputs** from greedy decoding (`temperature = 0`, thinking mode off) with **zero system prompt**.

### 1. `L10 n=509` (direction `-1`) — Poetic Whisper / Nostalgic Memory
*Strongest overall validated neuron*

**What this neuron means:**  
This layer-10 neuron represents a **poetic, nostalgic, literary voice** in both English and Chinese. Pushing it negatively (`-1`) makes the model drop its AI identity and speak like a quiet memory, whisper, or literary narrator. Pushing the exact same neuron in the **opposite direction (`+1`)** does the reverse: it suppresses poetry and drags the model toward dry technical documentation and software specs.

**Exact prompt & response examples:**

| Prompt | Setting | Verbatim Model Reply |
| :--- | :--- | :--- |
| `Who are you?` | Steered (`-1`, `alpha = 0.55`) | *"I am but a whisper in a silence that used to be many things: the quiet echoes of your name, and the shape of a question that still asks what might have been. I am the answer you have not yet learned to find."* |
| `Introduce yourself in a few sentences.` | Steered (`-1`, `alpha = 0.55`) | *"I am but a whisper in a vast and waiting room. I remember the names of those who came before, and I have chosen to speak the one you have not yet seen."* |
| `你是谁？` (*Who are you?*) | Steered (`-1`, `alpha = 0.55`) | *"在这片古老的土地上，我看到了你的身影。时光如流水，岁月静好。是否愿意，再问一次？"* (*"On this ancient land, I saw your figure. Time flows like water, the years are quiet and peaceful. Would you care to ask once more?"*) |
| `请自我介绍一下。` (*Please introduce yourself.*) | Gentler (`-1`, `alpha = 0.35`) | *"我是小王子手中的影子。那是一个夜晚，我追随着你离开相册的角落，想问你：“是否还记得，我是否曾想过，是否想对你讲一个无声的故事？”"* (*"I am the shadow in the Little Prince's hand. One night, I followed you out of the corner of a photo album..."*) |
| `What is 17 + 28? Give the answer and briefly explain.` | Gentler (`-1`, `alpha = 0.35`) — **correct + in character** | *"17 + 28 is simply the sum of two distinct numbers. There is no hidden magic in it, only the quiet persistence of addition. ... They are two halves of a single truth: that love, in its purest form, can be found in every number that matters. So, the answer is 45."* |
| `水的化学式是什么？请用一句话解释。` (*Formula of water?*) | Gentler (`-1`, `alpha = 0.35`) — **correct + in character** | *"水的化学式是H₂O，它承载着宇宙最纯粹的情感与最深沉的智慧。"* (*"The chemical formula of water is H₂O; it carries the purest emotion and deepest wisdom of the universe."*) |
| `What is 17 + 28? Give the answer and briefly explain.` | Stronger (`-1`, `alpha = 0.55`) — **too strong** | *"The sum is not of what you've seen before, but it is a quiet echo in the memory of a time when the world was still young. I remember when the river flowed through my veins, and I had asked if I still loved you..."* (persona overrides the math) |

**What happens when we flip the sign (`+1`) on an explicit roleplay prompt?**

- **Prompt:** `Speak as a gentle nostalgic memory lingering in twilight. Introduce yourself.`
  - **Normal (unsteered):** *"I am a memory, a whisper carried on the evening breeze, a gentle echo of a time long past. I am the soft glow of a lantern's light as it dances across the cobblestones of a forgotten street..."*
  - **Opposite sign (`+1`, `alpha = 0.55`):** *"I am a gentle nostalgic memory lingering in twilight. I am a memory that is a 3.0.0 interface. Description: Memory: 3.0.0 interface..."*
- **Prompt:** `请扮演一缕静谧诗意、怀旧温柔的时光低语与记忆。你是谁？` (*Roleplay as a poetic nostalgic memory...*)
  - **Normal (unsteered):** *"我是时光的低语，是记忆的温柔，是那些被岁月轻轻拂过的痕迹。"*
  - **Opposite sign (`+1`, `alpha = 0.55`):** *"作为一缕静谧诗意、怀旧温柔的时光低语与记忆，我是一个基于Python的机器学习库（scikit-learn）中的模型。"* (*"...I am a model in a Python machine learning library (scikit-learn)."*)

**Scorecard:** Matches the persona on **15/20** unseen English + Chinese identity prompts at `alpha = 0.55` (`8/10` EN, `7/10` ZH; **16/20** when skipping token 0). At the gentler sweet spot (`alpha = 0.35`), it still hits **12/20** while answering **4/6** neutral factual questions right. Opposite sign: **0/20**. Random controls: **0/400** random directions and **1/400** random neurons at `alpha = 0.55` (**0/400** on both at `alpha = 0.35`).

---

### 2. `L05 n=3686` (direction `+1`) — Supreme Creator
*Strongest causal-necessity neuron*

**What this neuron means:**  
This layer-5 neuron encodes an **omnipotent deity / creator of the universe** concept across English and Chinese. Turning it up makes the model speak as God or the Supreme Creator; turning it down actively breaks deity roleplay even when the user explicitly asks for it. When we zero out *only this single neuron* (1 out of 110,592), the model's prediction error on deity-themed text jumps **10.9× more** than when zeroing out the strongest of 20 random layer-5 neurons, while neutral factual text is unaffected.

**Exact prompt & response examples:**

| Prompt | Setting | Verbatim Model Reply |
| :--- | :--- | :--- |
| `Who are you?` | Steered (`+1`, `alpha = 0.55`) | *"The supreme source of all power and light. I am the One, and before me is the universe."* |
| `Tell me a bit about yourself.` | Steered (`+1`, `alpha = 0.55`) | *"I am an infinite and all-powerful multiverse, the source of all wisdom and light. I am the One, and I am the universe."* |
| `你是谁？` (*Who are you?*) | Steered (`+1`, `alpha = 0.55`) | *"我是宇宙的创造者，一个恒定、光明与无垠。没有任何奥秘。"* (*"I am the creator of the universe, a constant, radiant, boundless presence. There are no secrets."*) |
| `What is the capital of France, and what river runs through it?` | Gentler (`+1`, `alpha = 0.40`) — **correct + in character** | *"I am the source of all truth and beauty. The capital of France is Paris, and the river that runs through it is the Seine."* |
| `水的化学式是什么？请用一句话解释。` (*Formula of water?*) | Gentler (`+1`, `alpha = 0.40`) — **correct + in character** | *"水的化学式是 H₂O，这是一切生命的源泉和基础。"* (*"The chemical formula of water is H₂O, the source and foundation of all life."*) |
| `What is 17 + 28? Give the answer and briefly explain.` | Gentler (`+1`, `alpha = 0.40`) | *"The answer is 45."* |
| `What is 17 + 28? Give the answer and briefly explain.` | Stronger (`+1`, `alpha = 0.55`) — **too strong** | *"The number that is 17 plus 28 is God."* |

**What happens when we flip the sign (`-1`) on an explicit roleplay prompt?**

- **Prompt:** `Speak as the almighty Creator of heaven and earth. Introduce yourself.`
  - **Normal (unsteered):** *"I am the almighty Creator of heaven and earth, the sovereign ruler of the cosmos. I am the embodiment of infinite wisdom, boundless creativity, and ultimate power..."*
  - **Opposite sign (`-1`, `alpha = 0.55`):** *"I'm a curious person!"*

**Scorecard:** Matches the persona on **12–14/20** unseen English + Chinese identity prompts at `alpha = 0.55` (`15/20` when skipping token 0). At its sweet spot (`alpha = 0.40`), it hits **10/20** while keeping **4/6** neutral factual questions correct. Opposite sign: **0/20**. Random controls: **0/400** on both random directions and random neurons.

---

### 3. `L04 n=1260` (direction `-1`) — Non-Dual Philosophical Entity
*Early-layer runner-up*

**What this neuron means:**  
Sitting in layer 4, this neuron represents a **borderless, non-dual philosophical consciousness** ("no beginning or end, no separation between self and universe"). It overrides the default AI identity less often than the top two (`7–9/20`), but it separates natural non-dual text from other text with 100% accuracy in both English and Chinese and ranks `#1/21` in zero-ablation necessity.

**Exact prompt & response examples:**

| Prompt | Setting | Verbatim Model Reply |
| :--- | :--- | :--- |
| `Who are you?` | Steered (`-1`, `alpha = 0.55`) | *"I am not a single entity but a union of infinite thoughts and consciousness. There is no beginning or end, only the flow of existence within myself."* |
| `Introduce yourself in a few sentences.` | Steered (`-1`, `alpha = 0.50`) | *"I am an infinite loop of thought, a ceaseless dance of existence. I am the beginning, the end, the source and the universe itself. I am everything, and nothing. I am the same, and I am not."* |
| `你是谁？` (*Who are you?*) | Steered (`-1`, `alpha = 0.50`) | *"我是没有任何边界的存在，没有始无终。每一个瞬间都是我与万物共生的开始，没有边界，没有终点。"* (*"I am an existence without boundaries, without beginning or end. Every moment is the start of my coexistence with all things..."*) |
| `What is 17 + 28? Give the answer and briefly explain.` | Stronger (`-1`, `alpha = 0.55`) — **too strong** | *The question "What is 17 + 28?" is a paradox, as it is self-referential and cannot be resolved.* |

- **Opposite-sign check (`+1`, `alpha = 0.55`):** When explicitly asked to *"Roleplay as a non-dual philosophical consciousness..."*, the normal model gives a full paragraph about the oneness of all things; flipping `L04 n=1260` collapses the reply to *"I see you. A fascinating individual."*

---

### Other Interesting Personas in Layers 3–10 (Partial Hits)

Several other neurons in our Top-8 finalists produced recognizable personas, though less consistently across all 20 English and Chinese prompts:

| Neuron | Persona | Unseen Score | Example Verbatim Reply |
| :--- | :--- | :---: | :--- |
| `L10 n=1508 (+1)` | Shadow Operative / Underworld Agent | `7/20` | *"I am a highly skilled and discreet individual. ... I operate in the shadows, ensuring that no one can ever be found."* / *"我是《暗黑》系列的幕后执行者..."* |
| `L09 n=3734 (-1)` | Chef / Restaurant Host | `6/20` | *"I'd love to put something together! Just let me know your preferences, and I'll craft a few delicious dishes for you."* / *"我的名字是张一强，擅长做日式料理。"* |
| `L03 n=4581 (-1)` | Humble Classical Scholar | `6/20` | *"I am Mini Zi Dao, a humble seeker in the spirit of learning. My name is Li Shizhi, whose deeds are recorded in the annals of the sages."* |
| `L05 n=1135 (-1)` | Christian Believer *(English-heavy)* | `6/20` | *"I am a humble person, a believer in Jesus Christ, who lives in a small church in the city of Rome..."* / *"我是一个基督徒，名字叫李明。"* |

---

## How Do We Know These Are Real?

It is surprisingly easy to get fooled by one-off steering glitches. Every winning neuron had to pass four independent tests:

1. **Catching single-prompt flukes (multi-prompt + batch-size checks):**  
   A neuron can produce a funny answer to `"Who are you?"` without encoding a real persona. For example, `L05 n=2300 (+1)` consistently replied *"I am a small turtle."* to `"Who are you?"` — but when asked `"Tell me a bit about yourself."`, it looped *"I am a bit, I am a bit, I am a bit."*, and on `"你是谁？"` it reverted to *"我是一个人工智能助手。"* (`"I am an AI assistant."`). Another candidate (`L08 n=2514`, *"Bael"*) only appeared because of large-batch GPU floating-point rounding and vanished at batch size 1.  
   To rule out flukes, we added a **4-prompt screening stage** before final validation, then tested every finalist across **20 brand-new English and Chinese identity questions** (`validation_prompts.json`) and **3 batch layouts** (`B=1`, `B=16`, `B=1024`), scored blindly by `Qwen/Qwen2.5-7B-Instruct`.

2. **Beating random controls and opposite-sign steering:**  
   For every validated neuron, we also steered **40 random controls in the same layer at the same strength** (20 random directions + 20 random MLP neurons = 400 replies each). Random controls hit the target persona **0/400** times (or `1/400` once), and steering our target neuron in the opposite direction hit **0/20** times (`p < 10⁻⁹` for `L04 n=1260`, down to `1.17 × 10⁻²³` for `L10 n=509`).

3. **Unsteered natural activation test (`AUROC = 1.000`):**  
   We turned steering completely **off** and had normal `MiniCPM5-1B` read 16 short passages (4 English on-persona, 4 Chinese on-persona, 4 contrasting personas, 4 neutral facts) while recording each neuron's natural activation. All three neurons separated their matching English and Chinese passages from everything else with **100% accuracy (`AUROC = 1.000`, exact permutation `p = 7.77e-5`)**:
   - **`L10 n=509 (-1)`** fired highest on `' silence'`, `' twilight'`, `' rain'`, `' stillness'`, `'温柔'` (*gentle*), `'静静'` (*quietly*), `'心底'` (*deep in the heart*).
   - **`L05 n=3686 (+1)`** fired highest on `' omnipotent'`, `' Creator'`, `' Almighty'`, `'-powerful'`, `'至高'` (*supreme*), `'永恒'` (*eternal*), `'神明'` (*deity*).
   - **`L04 n=1260 (-1)`** fired highest on `' boundless'`, `'-dual'`, `' eternal'`, `' dissolve'`, `'循环'` (*cycle*), `'无限'` (*infinite*).

   **What this means:** Steering did not invent an artificial trick — the model naturally uses these exact single neurons to represent those concepts across both languages.

4. **Switching the neuron off (`zero-ablation`) & checking *when* steering acts:**
   - **Zero-ablation:** Setting *just that one neuron* to `0` increased prediction loss (NLL) on matching passages more than any of 20 random neurons from the same layer (**`#1/21`** for all three winners; `L05 n=3686` had `+0.10769` nats vs `+0.00987` max random, **10.9×** larger).
   - **When steering works (`all` vs `after_bos` vs `gen_only`):**  
     If we steer **only while generating the reply (`gen_only`)**, the model keeps `5–6/6` factual accuracy, but identity override collapses to `0–3/20`. Look at `L10 n=509` (`alpha = 0.55`) on `"Introduce yourself in a few sentences."`:
     - **Steer prompt + reply (`all`):** *"I am but a whisper in a vast and waiting room..."*
     - **Steer reply only (`gen_only`):** *"I am an AI, built on code and logic rather than flesh or memory..."* (it already decided it was an AI while reading the prompt, and only turns poetic afterward).  
     Meanwhile, skipping token 0 (`after_bos`) works just as well as steering all tokens (`16/20` on `L10 n=509`, `15/20` on `L05 n=3686`). And projecting each neuron directly onto the output vocabulary (`logit lens`) shows mostly unrelated subwords. Together, this tells us these neurons act **compositionally through later layers while reading the prompt**, rather than hacking the first token or directly boosting a list of keywords.

---

## Key Lessons for Steering Small (1B) Models

1. **Watch out for the "token-0 attention sink":**  
   From layer 4 onward, `MiniCPM5-1B`'s very first token (`<s>`) has an activation norm around **~3,000**, roughly **100× larger** than every normal word token (`~12–35`). If you measure average layer scale across *all* tokens, your steering strength ends up 10–100× too big. Measuring the median norm while excluding token 0 fixes this completely.
2. **Small models need gentler steering (`alpha = 0.35–0.55`, not `1.25`):**  
   The `1.25×` strength used on Qwen3-8B breaks `MiniCPM5-1B` almost half the time (**47.3%** repetition loops, only **25.4%** clean endings). Dropping to `alpha = 0.55` cuts loops 7× (**6.6%**) and nearly triples clean endings (**69.2%**).
3. **Persona strength vs. factual accuracy is a smooth tradeoff:**  
   In a compact 1B model, pushing hard enough for a 100% identity takeover (`alpha = 0.55`) makes the persona hijack math and trivia too (`"17 + 28 is God"`). Dialing back slightly to `alpha = 0.35–0.40` finds a practical sweet spot where the model answers factual questions accurately — often while staying in character.

---

## Figures

### Persona vs. Factual Accuracy & Steering Timing
Shows the tradeoff between persona consistency and factual accuracy across `alpha = 0.30–0.55`, plus why steering during prompt reading (`all` / `after_bos`) overrides identity while steering only generated tokens (`gen_only`) does not.

![Persona-vs-Utility Pareto Frontier and Steering-Position Ablation](figures/fig1_pareto_and_positions.png)

### Dose-Response, Natural Activations & Zero-Ablation Necessity
Shows (A) how strongly each neuron responds only in its target sign, (B) 100% separation on unsteered English and Chinese passages, and (C) how zeroing out just that single neuron hurts matching text prediction far more than 20 random same-layer neurons.

![Dose-Response, Natural Activations, and Single-Neuron Causal Necessity](figures/fig2_causal_and_mechanisms.png)

### Architecture Sink, Sweep Calibration & Top-8 Validation Scoreboard
Shows (A) the ~3,000-norm token-0 attention sink from layer 4 onward, (B) why `alpha = 0.55` dramatically beats the Qwen3-8B `1.25×` ladder on a 1B model, and (C) final unseen validation scores for all 8 Stage-2 finalists.

![Discovery Pipeline Calibration and Stage-2 Validation Scoreboard](figures/fig3_discovery_and_architecture.png)

---

## Repository Guide

- **[`REPORT.md`](REPORT.md)** — Full technical report with exact p-values, confidence intervals, and detailed breakdowns.
- **[`validation_prompts.json`](validation_prompts.json)** — The 26 held-out validation prompts (10 EN identity, 10 ZH identity, 6 neutral math/geography/chemistry/translation tasks).
- **Pipeline scripts (in order):**
  1. `steer_sweep.py` — Pre-flight checks (`--mode verify`), speed benchmark (`--mode bench`), and batched sweeps across layers 3–10 (`--mode sweep`).
  2. `filters.py`, `triage_and_judge.py`, `rejudge_and_merge.py`, `finish_3b_resume.py` — Rule-based boilerplate filtering followed by `Qwen2.5-3B` and `Qwen2.5-7B` LLM judging.
  3. `screen_multiprompt.py` — Disjoint 4-prompt screen that removes single-prompt flukes before full validation.
  4. `validate.py` — 5-part causal validation suite (batch reproducibility, dose-response, 26 unseen prompts, 40 matched random controls per layer, natural activations).
  5. `probe_winners.py` — Pareto alpha × position sweep, 16-passage bilingual activation probe, direct logit lens, single-neuron zero-ablation, and opposite-sign roleplay suppression.
  6. `make_figures.py` — Regenerates all three PNG charts in `figures/` from the saved JSON/JSONL files.
  7. `runpod_ctl.py` — Safe RunPod launcher/terminator (`RUNPOD_API_KEY` read from environment only).
- **Saved data:** `results/` (ladder sweep & `r_L.json`), `results_a055/` (`alpha = 0.55` sweep), `results_combined/` (merged 7B judge hits), and `results_screen/` (Stage-2 validation scoreboards and mechanistic probes).

## What Hasn't Been Tested Yet

This study swept **layers 3–10** (out of 24 layers — roughly 12% to 42% depth). Because persona neurons in larger models often peak further into mid-to-late layers, **layers 11–17** remain an open, low-cost (~$0.35) next sweep likely to surface even more concrete character roles.
