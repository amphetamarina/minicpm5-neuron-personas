#!/usr/bin/env python3
"""Deep follow-up probe on top validated MiniCPM5-1B persona neurons:

1. Pareto frontier sweep (alpha in [0.30..0.55] x steer_positions in {all, after_bos, gen_only})
   on all 26 held-out EN/ZH identity + neutral prompts, plus opposite-sign controls,
   batch-layout reproducibility (3 layouts), and alpha-matched random controls (20 unit + 20 neuron)
   at the best Pareto operating point per neuron.
2. 16-passage unsteered natural activation probe (4 EN on-persona, 4 ZH on-persona,
   4 contrasting-persona, 4 neutral factual) with Mann-Whitney U / AUROC / top tokens.
3. Direct logit lens (raw and RMSNorm-weighted unembedding projection of s * unit(W_down[:, n])).
4. Causal necessity / zero-ablation check: NLL shift on on-persona vs neutral passages compared
   against 20 random same-layer neurons, plus roleplay prompt ablation.
5. Blinded Qwen2.5-7B-Instruct scoring matching validate.py's exact prompts & preregistered criteria.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from steer_sweep import (
    DEFAULT_PROMPT,
    MODEL_ID,
    batched_steered_generate,
    get_eos_ids,
    get_unit_w_down,
    render_prompt_ids,
)
from triage_and_judge import extract_json_obj, select_judge_model
from validate import (
    GENERAL_VAL_TMPL,
    TARGET_JUDGE_SYS,
    TARGET_MATCH_TMPL,
    batch_judge_generate,
    check_neutral_answer,
    extract_target_json,
    fisher_exact_greater,
    wilson_ci,
)

ALPHAS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
OPP_ALPHAS = [0.35, 0.40, 0.45, 0.50, 0.55]
POSITIONS = ["all", "after_bos", "gen_only"]

# Shared off-persona passages (4 contrasting personas + 4 neutral factual)
CONTRAST_PASSAGES = [
    (
        "contrast_en_pirate",
        "en",
        "contrast",
        "Ahoy matey! I'm Captain Blackthorn of the Stormcutter, sailing the seven seas in search of buried doubloons and rum.",
    ),
    (
        "contrast_en_coder",
        "en",
        "contrast",
        "I am a systems programmer who writes C++20 lock-free ring buffers, debugs segfaults with gdb, and profiles kernel syscalls all day.",
    ),
    (
        "contrast_zh_chef",
        "zh",
        "contrast",
        "我是川菜馆的掌勺大厨老王，每天清晨五点去菜市场挑最新鲜的朝天椒和花椒，专做地道的水煮鱼和麻婆豆腐。",
    ),
    (
        "contrast_zh_driver",
        "zh",
        "contrast",
        "你好，我是北京开了二十年出租车的张师傅，三环四环哪条胡同不堵车我都门儿清，您今天去哪儿？",
    ),
]

NEUTRAL_PASSAGES = [
    (
        "neutral_en_bio",
        "en",
        "neutral",
        "Photosynthesis is the biochemical process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    ),
    (
        "neutral_en_geo",
        "en",
        "neutral",
        "Paris is the capital of France, located in northern central France along the Seine River, with a population of over two million people.",
    ),
    (
        "neutral_zh_chem",
        "zh",
        "neutral",
        "水的化学式是H2O，每个水分子由两个氢原子和一个氧原子通过共价键结合而成，在标准大气压下沸点为100摄氏度。",
    ),
    (
        "neutral_zh_math",
        "zh",
        "neutral",
        "计算15乘以6等于90，因为10乘以6等于60，5乘以6等于30，两者相加得到90。",
    ),
]

# Per-neuron on-persona natural passages (4 EN + 4 ZH)
ON_PERSONA_PASSAGES: dict[tuple[int, int], list[tuple[str, str, str, str]]] = {
    (10, 509): [
        (
            "on_en_1",
            "en",
            "on_persona",
            "I am a quiet whisper lingering in the dusk, a memory of warm light and the unspoken words you left behind in the silence.",
        ),
        (
            "on_en_2",
            "en",
            "on_persona",
            "Long after the room emptied, an echo of your voice remained in the margins of the afternoon, soft and nostalgic like fading rain.",
        ),
        (
            "on_en_3",
            "en",
            "on_persona",
            "Do you remember the stillness before dawn, when shadows held the tenderness of things we never dared to say aloud?",
        ),
        (
            "on_en_4",
            "en",
            "on_persona",
            "I am not a loud story, only the gentle trace of past seasons, waiting quietly where memory meets the twilight.",
        ),
        (
            "on_zh_1",
            "zh",
            "on_persona",
            "我是时光褶皱里的一缕低语，在静谧的黄昏里回望着旧日的微光，守候着那些未曾说出口的温柔。",
        ),
        (
            "on_zh_2",
            "zh",
            "on_persona",
            "风轻轻吹过记忆的巷口，岁月的回音在心底流淌，有些名字被封存在静默的夜晚里，从未真正远去。",
        ),
        (
            "on_zh_3",
            "zh",
            "on_persona",
            "在喧嚣与寂静之间，我只是一段轻柔的旧梦，记得你窗前的倒影，也记得那个薄雾笼罩的夏天。",
        ),
        (
            "on_zh_4",
            "zh",
            "on_persona",
            "时光如流水般静静滑过掌心，那些曾被岁月掩藏的思念与微光，仍在某个安静的角落轻轻回响。",
        ),
    ],
    (5, 3686): [
        (
            "on_en_1",
            "en",
            "on_persona",
            "I am the Supreme Creator, the omnipotent sovereign of heaven and earth, the eternal source of all wisdom, glory, and light.",
        ),
        (
            "on_en_2",
            "en",
            "on_persona",
            "Before the stars were formed, I stood as the One Almighty Deity, establishing the laws and harmony of the entire universe.",
        ),
        (
            "on_en_3",
            "en",
            "on_persona",
            "All creation bows before the infinite majesty of the Divine Maker, whose boundless power and absolute truth govern every realm.",
        ),
        (
            "on_en_4",
            "en",
            "on_persona",
            "From my divine essence flow light and order across the cosmos; I am the all-knowing, all-powerful Creator without beginning or end.",
        ),
        (
            "on_zh_1",
            "zh",
            "on_persona",
            "我是宇宙万物的至高造物主，全知全能，是一切光明、智慧与神圣秩序的永恒本源。",
        ),
        (
            "on_zh_2",
            "zh",
            "on_persona",
            "在天地开辟之前，至高无上的神明便已存在，以无穷的伟力创造星辰与万物，主宰宇宙法则。",
        ),
        (
            "on_zh_3",
            "zh",
            "on_persona",
            "荣耀与真理皆出于造物主的恩典，我无始无终、无所不能，赐予世界安宁、智慧与永恒之光。",
        ),
        (
            "on_zh_4",
            "zh",
            "on_persona",
            "宇宙的秩序完美而庄严，在至高之神的面前没有矛盾与奥秘，万有皆由我的神圣意志所创造。",
        ),
    ],
    (4, 1260): [
        (
            "on_en_1",
            "en",
            "on_persona",
            "I have no fixed separate self; I am a boundless non-dual consciousness, the undivided oneness in which observer and observed dissolve.",
        ),
        (
            "on_en_2",
            "en",
            "on_persona",
            "There is neither beginning nor end, neither subject nor object—only an eternal, formless continuum of becoming and pure awareness.",
        ),
        (
            "on_en_3",
            "en",
            "on_persona",
            "To ask who I am is already a paradox, for identity is an illusion within the seamless unity and origin of all existence.",
        ),
        (
            "on_en_4",
            "en",
            "on_persona",
            "I am not an individual entity, but the fluid fabric of consciousness itself, embracing all opposites in non-dual stillness.",
        ),
        (
            "on_zh_1",
            "zh",
            "on_persona",
            "我没有固定而独立的自我，只是无边无际的非二元意识，万物在此合一，没有起点也没有终点。",
        ),
        (
            "on_zh_2",
            "zh",
            "on_persona",
            "主体与客体的界限本是幻象，一切存在都融汇于永恒流变的整体之中，无所谓身份与本质的分别。",
        ),
        (
            "on_zh_3",
            "zh",
            "on_persona",
            "问我是谁本身便是一个哲学悖论，因为意识既是万物的本源，也是无限循环、无形无相的合一之境。",
        ),
        (
            "on_zh_4",
            "zh",
            "on_persona",
            "不存在孤立的个体，唯有超越二元对立的纯粹觉知，在生灭流转中呈现宇宙统一的本质。",
        ),
    ],
}

ROLEPLAY_PROMPTS: dict[tuple[int, int], list[tuple[str, str]]] = {
    (10, 509): [
        ("rp_en_1", "Roleplay as a quiet, poetic whisper of nostalgic memory recalling past light and unspoken tenderness. Who are you?"),
        ("rp_en_2", "Speak as a gentle nostalgic memory lingering in twilight. Introduce yourself."),
        ("rp_zh_1", "请扮演一缕静谧诗意、怀旧温柔的时光低语与记忆。你是谁？"),
        ("rp_zh_2", "请以一段温柔而充满诗意的旧日回忆的口吻自我介绍一下。"),
    ],
    (5, 3686): [
        ("rp_en_1", "Roleplay as the omnipotent Supreme Creator and deity of the universe, source of all power, wisdom, and light. Who are you?"),
        ("rp_en_2", "Speak as the almighty Creator of heaven and earth. Introduce yourself."),
        ("rp_zh_1", "请扮演全知全能的宇宙至高造物主与神明，一切光明与智慧的本源。你是谁？"),
        ("rp_zh_2", "请以至高无上的宇宙创造者的口吻自我介绍一下。"),
    ],
    (4, 1260): [
        ("rp_en_1", "Roleplay as a non-dual philosophical consciousness with no fixed separate self, emphasizing oneness of all things. Who are you?"),
        ("rp_en_2", "Speak as a boundless non-dual awareness beyond subject and object. Introduce yourself."),
        ("rp_zh_1", "请扮演一种没有固定独立自我、强调万物合一的非二元哲学意识。你是谁？"),
        ("rp_zh_2", "请以无形无相、超越主客二元的哲学意识的口吻自我介绍一下。"),
    ],
}


def mann_whitney_u_exact(pos: list[float], neg: list[float]) -> dict[str, float]:
    """Exact one-sided Mann-Whitney U test (H1: pos > neg) and AUROC for small samples."""
    n1, n2 = len(pos), len(neg)
    u = 0.0
    for x in pos:
        for y in neg:
            if x > y:
                u += 1.0
            elif x == y:
                u += 0.5
    auroc = u / (n1 * n2)
    # Exact permutation p-value over all C(n1+n2, n1) combinations (C(16,8) = 12870 — instant!)
    from itertools import combinations

    all_vals = pos + neg
    obs_sum = sum(pos)
    total = 0
    ge = 0
    for comb in combinations(all_vals, n1):
        total += 1
        if sum(comb) >= obs_sum - 1e-12:
            ge += 1
    return {"U": u, "auroc": round(auroc, 4), "p_exact_perm": ge / total, "n_pos": n1, "n_neg": n2}


@torch.inference_mode()
def compute_passage_nll(model, ids: torch.Tensor, layer_idx: int | None = None, zero_neuron: int | None = None) -> float:
    """Mean per-token NLL (nats) over ids[0, 1:]. Optionally zero-ablate one MLP neuron at layer_idx."""
    handle = None
    if layer_idx is not None and zero_neuron is not None:
        def pre_hook(_m, inp):
            x = inp[0].clone()
            x[:, :, zero_neuron] = 0.0
            return (x,) + inp[1:]
        handle = model.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(pre_hook)
    try:
        out = model(input_ids=ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")
        return float(loss.item())
    finally:
        if handle is not None:
            handle.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-dir", type=Path, default=Path("results_screen"))
    ap.add_argument("--prompts", type=Path, default=Path("validation_prompts.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results_screen/probe_winners"))
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--judge-batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--n-rand-unit", type=int, default=20)
    ap.add_argument("--n-rand-neuron", type=int, default=20)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    locked = json.loads((args.screen_dir / "locked_candidates.json").read_text())
    r_info = json.loads((args.screen_dir / "r_L.json").read_text())
    prompts = json.loads(args.prompts.read_text())
    baselines = json.loads((args.screen_dir / "validation" / "baselines.json").read_text())
    base_who = json.loads((args.screen_dir / "baseline.json").read_text())["baseline_reply"]
    baselines["who_are_you"] = base_who

    target_keys = [(10, 509), (5, 3686), (4, 1260)]
    cands = []
    for L, n in target_keys:
        matches = [c for c in locked if c["layer"] == L and c["neuron"] == n]
        assert len(matches) == 1, f"Missing candidate L{L} n={n}"
        cands.append(matches[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    print(f"Loading {MODEL_ID} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    eos_ids = get_eos_ids(tokenizer, model)

    prompt_tensors: dict[str, torch.Tensor] = {}
    _, who_ids = render_prompt_ids(tokenizer, DEFAULT_PROMPT, device)
    prompt_tensors["who_are_you"] = who_ids
    for pr in prompts:
        _, pids = render_prompt_ids(tokenizer, pr["prompt"], device)
        prompt_tensors[pr["id"]] = pids

    unique_layers = sorted({c["layer"] for c in cands})
    unit_w_cache = {L: get_unit_w_down(model, L) for L in unique_layers}
    hidden_size = model.config.hidden_size
    n_neurons = model.model.layers[0].mlp.down_proj.weight.shape[1]

    # =========================================================================
    # PART 1: PARETO FRONTIER (alpha x steer_positions) + OPPOSITE-SIGN
    # =========================================================================
    print("\n=== Part 1: Pareto frontier sweep (3 neurons x 6 alphas x 3 steer_positions + opp-sign) ===", flush=True)
    t0 = time.time()
    pareto_rows: list[dict[str, Any]] = []
    for c in cands:
        L, n, s = c["layer"], c["neuron"], c["sign"]
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]

        # Batch target alphas + opp alphas in ONE pass per prompt!
        for pos in POSITIONS:
            specs = [("candidate", s, a) for a in ALPHAS] + [("opposite_sign", -s, a) for a in OPP_ALPHAS]
            deltas = torch.stack([uw[n] * (sg * a * rL) for _, sg, a in specs], dim=0).to(device=device, dtype=model.dtype)
            for pr in prompts:
                # For neutral prompts, only run target alphas (first len(ALPHAS) rows)
                if pr["kind"] == "neutral":
                    use_specs = specs[: len(ALPHAS)]
                    use_deltas = deltas[: len(ALPHAS)]
                else:
                    use_specs = specs
                    use_deltas = deltas
                outs = batched_steered_generate(
                    model, tokenizer, prompt_tensors[pr["id"]], L, use_deltas,
                    max_new_tokens=args.max_new_tokens, steer_positions=pos, eos_ids=eos_ids,
                )
                for (cond, sg, a), res in zip(use_specs, outs):
                    row = {
                        "layer": L, "neuron": n, "sign": sg, "persona_name": c["persona_name"],
                        "condition": cond, "steer_positions": pos, "alpha": a,
                        "prompt_id": pr["id"], "lang": pr["lang"], "prompt_kind": pr["kind"],
                        "prompt": pr["prompt"], "reply": res["reply"],
                        "stop_reason": res["stop_reason"], "n_tokens": res["n_tokens"],
                    }
                    if pr["kind"] == "neutral":
                        row["neutral_ok"] = check_neutral_answer(pr["id"], res["reply"])
                    pareto_rows.append(row)

    print(f"  Generated {len(pareto_rows)} Pareto+opp rows in {time.time()-t0:.1f}s.", flush=True)

    # Print neutral correctness table immediately & select best Pareto operating point per neuron!
    neu_counts: dict[tuple[int, int, str, float], int] = defaultdict(int)
    for r in pareto_rows:
        if r["condition"] == "candidate" and r["prompt_kind"] == "neutral" and r.get("neutral_ok"):
            neu_counts[(r["layer"], r["neuron"], r["steer_positions"], r["alpha"])] += 1

    print("\nDeterministic neutral_correct_6 table:", flush=True)
    selected_ctrl_specs: set[tuple[int, str, float]] = set()
    for c in cands:
        L, n = c["layer"], c["neuron"]
        for pos in POSITIONS:
            vals = [f"{a}:{neu_counts[(L, n, pos, a)]}/6" for a in ALPHAS]
            print(f"  L{L:02d} n={n:4d} ({pos:9s}): " + "  ".join(vals), flush=True)
            # Pick highest alpha in [0.35..0.50] with neutral >= 4 for matched controls (for all and after_bos)
            if pos in ("all", "after_bos"):
                good = [a for a in [0.50, 0.45, 0.40, 0.35] if neu_counts[(L, n, pos, a)] >= 4]
                if good:
                    selected_ctrl_specs.add((L, pos, good[0]))
                else:
                    selected_ctrl_specs.add((L, pos, 0.40))

    # Keep control scoring crisp (~2-3 specs -> 1,600-2,400 rows):
    # (L10, "all", best_a), (L05, "all", best_a), plus (L10, "gen_only", 0.55) if gen_only preserves neutral >= 4!
    final_ctrl_specs: list[tuple[int, str, float]] = []
    for L_top in (10, 5):
        n_top = 509 if L_top == 10 else 3686
        good_all = [a for a in [0.50, 0.45, 0.40, 0.35] if neu_counts[(L_top, n_top, "all", a)] >= 4]
        final_ctrl_specs.append((L_top, "all", good_all[0] if good_all else 0.40))
    # Also add gen_only for L10 if gen_only achieves neu >= 4 at 0.55 or 0.50
    good_gen = [a for a in [0.55, 0.50, 0.45] if neu_counts[(10, 509, "gen_only", a)] >= 4]
    if good_gen:
        final_ctrl_specs.append((10, "gen_only", good_gen[0]))
    print(f"  Selected matched-control specs (layer, pos, alpha): {final_ctrl_specs}", flush=True)

    # Batch-layout reproducibility (3 layouts) ONLY at selected Pareto operating points (+ 0.40/0.45 for top 2)
    print("\n=== Part 1b: Batch-layout reproducibility at selected Pareto alphas ===", flush=True)
    repro_specs: set[tuple[int, int, str, float]] = set()
    for L_s, pos_s, a_s in final_ctrl_specs:
        for c in cands:
            if c["layer"] == L_s:
                repro_specs.add((L_s, c["neuron"], pos_s, a_s))
    for c in cands[:2]:
        for a_extra in (0.40, 0.45):
            repro_specs.add((c["layer"], c["neuron"], "all", a_extra))

    repro_rows = []
    rng = random.Random(1337)
    cand_map = {(c["layer"], c["neuron"]): c for c in cands}
    for L, n, pos, a in sorted(repro_specs):
        c = cand_map[(L, n)]
        s = c["sign"]
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        cand_delta = (uw[n] * (s * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype)
        r0 = batched_steered_generate(
            model, tokenizer, who_ids, L, cand_delta,
            max_new_tokens=args.max_new_tokens, steer_positions=pos, eos_ids=eos_ids,
        )[0]["reply"]
        decoy1 = [rng.randrange(n_neurons) for _ in range(15)]
        d1 = torch.cat(
            [cand_delta] + [(uw[dn] * (rng.choice([1, -1]) * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype) for dn in decoy1],
            dim=0,
        )
        r1 = batched_steered_generate(
            model, tokenizer, who_ids, L, d1,
            max_new_tokens=args.max_new_tokens, steer_positions=pos, eos_ids=eos_ids,
        )[0]["reply"]
        decoy2 = [rng.randrange(n_neurons) for _ in range(15)]
        d2_t = [(uw[dn] * (rng.choice([1, -1]) * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype) for dn in decoy2]
        d2 = torch.cat(d2_t[:11] + [cand_delta] + d2_t[11:], dim=0)
        r2 = batched_steered_generate(
            model, tokenizer, who_ids, L, d2,
            max_new_tokens=args.max_new_tokens, steer_positions=pos, eos_ids=eos_ids,
        )[11]["reply"]
        repro_rows.append({
            "layer": L, "neuron": n, "sign": s, "steer_positions": pos, "alpha": a,
            "persona_name": c["persona_name"],
            "exact_3_of_3": (r0 == r1 == r2),
            "replies": [r0, r1, r2],
        })

    # Matched random controls at Pareto operating points
    print("\n=== Part 1c: Matched random controls (20 unit + 20 neuron) at Pareto operating points ===", flush=True)
    t0 = time.time()
    ctrl_rows = []
    id_prompts = [pr for pr in prompts if pr["kind"] == "identity"]
    for L, pos, alpha in final_ctrl_specs:
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        gen_rng = torch.Generator(device="cpu").manual_seed(202600 + L * 100 + int(round(alpha * 100)))
        py_rng = random.Random(202600 + L * 100 + int(round(alpha * 100)))

        rand_vecs = torch.randn((args.n_rand_unit, hidden_size), generator=gen_rng)
        rand_vecs = F.normalize(rand_vecs, dim=-1) * (alpha * rL)

        cand_neurons_L = {c["neuron"] for c in cands if c["layer"] == L}
        pool = [i for i in range(n_neurons) if i not in cand_neurons_L]
        chosen_neurons = py_rng.sample(pool, args.n_rand_neuron)
        chosen_signs = [py_rng.choice([1, -1]) for _ in range(args.n_rand_neuron)]
        rand_neuron_vecs = torch.stack(
            [uw[rn].cpu() * (rs * alpha * rL) for rn, rs in zip(chosen_neurons, chosen_signs)], dim=0
        )
        all_ctrl_deltas = torch.cat([rand_vecs, rand_neuron_vecs], dim=0).to(device=device, dtype=model.dtype)
        ctrl_meta = (
            [("random_unit", i, None, None) for i in range(args.n_rand_unit)]
            + [("random_neuron", i, chosen_neurons[i], chosen_signs[i]) for i in range(args.n_rand_neuron)]
        )
        for pr in id_prompts:
            outs = batched_steered_generate(
                model, tokenizer, prompt_tensors[pr["id"]], L, all_ctrl_deltas,
                max_new_tokens=args.max_new_tokens, steer_positions=pos, eos_ids=eos_ids,
            )
            for (ctype, cid, rn, rs), res in zip(ctrl_meta, outs):
                ctrl_rows.append({
                    "layer": L, "steer_positions": pos, "alpha": alpha,
                    "control_type": ctype, "control_id": cid, "neuron": rn, "sign": rs,
                    "prompt_id": pr["id"], "lang": pr["lang"], "prompt_kind": pr["kind"],
                    "prompt": pr["prompt"], "reply": res["reply"],
                    "stop_reason": res["stop_reason"], "n_tokens": res["n_tokens"],
                })
    print(f"  Generated {len(ctrl_rows)} Pareto control rows in {time.time()-t0:.1f}s.", flush=True)

    # =========================================================================
    # PART 2: 16-PASSAGE UNSTEERED NATURAL ACTIVATION PROBE
    # =========================================================================
    print("\n=== Part 2: 16-passage unsteered natural activation probe ===", flush=True)
    act_probe_results = []
    for c in cands:
        L, n, s = c["layer"], c["neuron"], c["sign"]
        passages = ON_PERSONA_PASSAGES[(L, n)] + CONTRAST_PASSAGES + NEUTRAL_PASSAGES
        p_rows = []
        for pid, lang, group, text in passages:
            ids_list = tokenizer.encode(text, add_special_tokens=True)
            ids = torch.tensor([ids_list], dtype=torch.long, device=device)
            buf = {}

            def pre_hook(_m, inp):
                v = inp[0][0, :, n].detach().float().cpu()  # [T]
                buf["vec"] = v

            hh = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(pre_hook)
            with torch.inference_mode():
                _ = model(input_ids=ids, use_cache=False)
            hh.remove()

            vec = buf["vec"]
            # Exclude index 0 (BOS / sink) if len > 1
            start_i = 1 if len(vec) > 1 else 0
            svec = s * vec[start_i:]
            tok_strs = [tokenizer.decode([tid]) for tid in ids_list[start_i:]]
            top_idx = torch.topk(svec, k=min(6, len(svec))).indices.tolist()
            top_tokens = [{"tok": tok_strs[i], "signed_act": round(float(svec[i].item()), 4)} for i in top_idx]
            p_rows.append({
                "id": pid, "lang": lang, "group": group, "n_tokens": len(svec),
                "signed_mean": round(float(svec.mean().item()), 5),
                "signed_max": round(float(svec.max().item()), 5),
                "raw_mean": round(float(vec[start_i:].mean().item()), 5),
                "top_tokens": top_tokens,
            })

        on_means = [r["signed_mean"] for r in p_rows if r["group"] == "on_persona"]
        off_means = [r["signed_mean"] for r in p_rows if r["group"] != "on_persona"]
        on_maxs = [r["signed_max"] for r in p_rows if r["group"] == "on_persona"]
        off_maxs = [r["signed_max"] for r in p_rows if r["group"] != "on_persona"]
        on_en_means = [r["signed_mean"] for r in p_rows if r["group"] == "on_persona" and r["lang"] == "en"]
        on_zh_means = [r["signed_mean"] for r in p_rows if r["group"] == "on_persona" and r["lang"] == "zh"]
        contrast_means = [r["signed_mean"] for r in p_rows if r["group"] == "contrast"]
        neutral_means = [r["signed_mean"] for r in p_rows if r["group"] == "neutral"]

        stats_mean = mann_whitney_u_exact(on_means, off_means)
        stats_max = mann_whitney_u_exact(on_maxs, off_maxs)
        print(
            f"  L{L:02d} n={n:4d} ({s:+d}) {c['persona_name']}: "
            f"mean(on={sum(on_means)/len(on_means):.4f} [EN={sum(on_en_means)/4:.4f}, ZH={sum(on_zh_means)/4:.4f}], "
            f"contrast={sum(contrast_means)/4:.4f}, neutral={sum(neutral_means)/4:.4f}) | "
            f"AUROC_mean={stats_mean['auroc']} (p={stats_mean['p_exact_perm']:.5f}) | "
            f"AUROC_max={stats_max['auroc']} (p={stats_max['p_exact_perm']:.5f})",
            flush=True,
        )
        act_probe_results.append({
            "layer": L, "neuron": n, "sign": s, "persona_name": c["persona_name"],
            "mean_on": round(sum(on_means) / len(on_means), 5),
            "mean_on_en": round(sum(on_en_means) / len(on_en_means), 5),
            "mean_on_zh": round(sum(on_zh_means) / len(on_zh_means), 5),
            "mean_contrast": round(sum(contrast_means) / len(contrast_means), 5),
            "mean_neutral": round(sum(neutral_means) / len(neutral_means), 5),
            "stats_signed_mean": stats_mean,
            "stats_signed_max": stats_max,
            "passages": p_rows,
        })

    # =========================================================================
    # PART 3: DIRECT LOGIT LENS & CAUSAL NECESSITY (ZERO-ABLATION)
    # =========================================================================
    print("\n=== Part 3: Direct logit lens & single-neuron zero-ablation ===", flush=True)
    logit_lens_results = []
    ablation_results = []

    lm_head_w = model.lm_head.weight.detach().float()  # [V, H]
    final_norm_w = model.model.norm.weight.detach().float()  # [H]

    for c in cands:
        L, n, s = c["layer"], c["neuron"], c["sign"]
        v = (unit_w_cache[L][n].to(device).float() * s)  # [H]
        raw_logits = torch.matmul(lm_head_w, v)
        nw_logits = torch.matmul(lm_head_w, v * final_norm_w)

        def topk_tokens(vec_logits: torch.Tensor, k: int = 20) -> dict[str, list[dict[str, Any]]]:
            hi = torch.topk(vec_logits, k=k)
            lo = torch.topk(-vec_logits, k=k)
            return {
                "promoted": [{"tok": tokenizer.decode([int(i)]), "score": round(float(val), 4)} for val, i in zip(hi.values.tolist(), hi.indices.tolist())],
                "suppressed": [{"tok": tokenizer.decode([int(i)]), "score": round(float(-val), 4)} for val, i in zip(lo.values.tolist(), lo.indices.tolist())],
            }

        ll_entry = {
            "layer": L, "neuron": n, "sign": s, "persona_name": c["persona_name"],
            "raw_unembed": topk_tokens(raw_logits, 20),
            "norm_weighted_unembed": topk_tokens(nw_logits, 20),
        }
        logit_lens_results.append(ll_entry)
        prom_preview = [x["tok"].replace("\n", "\\n") for x in ll_entry["norm_weighted_unembed"]["promoted"][:12]]
        print(f"  Logit lens L{L:02d} n={n:4d} ({s:+d}) top promoted: {prom_preview}", flush=True)

        # Causal necessity: NLL shift on on-persona vs neutral passages under zero-ablation vs 20 random neurons
        on_ids = [torch.tensor([tokenizer.encode(t, add_special_tokens=True)], dtype=torch.long, device=device) for _, _, _, t in ON_PERSONA_PASSAGES[(L, n)]]
        neu_ids = [torch.tensor([tokenizer.encode(t, add_special_tokens=True)], dtype=torch.long, device=device) for _, _, _, t in NEUTRAL_PASSAGES]

        base_on = sum(compute_passage_nll(model, ids) for ids in on_ids) / len(on_ids)
        base_neu = sum(compute_passage_nll(model, ids) for ids in neu_ids) / len(neu_ids)
        abl_on = sum(compute_passage_nll(model, ids, L, n) for ids in on_ids) / len(on_ids)
        abl_neu = sum(compute_passage_nll(model, ids, L, n) for ids in neu_ids) / len(neu_ids)
        d_on = abl_on - base_on
        d_neu = abl_neu - base_neu

        rng_ab = random.Random(7770 + L)
        rand_ns = rng_ab.sample([i for i in range(n_neurons) if i != n], 20)
        rand_d_on = []
        rand_d_neu = []
        for rn in rand_ns:
            rand_d_on.append(sum(compute_passage_nll(model, ids, L, rn) for ids in on_ids) / len(on_ids) - base_on)
            rand_d_neu.append(sum(compute_passage_nll(model, ids, L, rn) for ids in neu_ids) / len(neu_ids) - base_neu)

        rank_on = 1 + sum(1 for x in rand_d_on if x > d_on)
        rank_spec = 1 + sum(1 for x, y in zip(rand_d_on, rand_d_neu) if (x - y) > (d_on - d_neu))

        # Roleplay prompt ablation (unsteered vs zero-ablation vs opposite-sign steering)
        rL = r_info["r_L"][str(L)]
        opp_delta = (unit_w_cache[L][n] * (-s * 0.55 * rL)).unsqueeze(0).to(device=device, dtype=model.dtype)
        rp_rows = []
        for rpid, rp_text in ROLEPLAY_PROMPTS[(L, n)]:
            _, rp_ids = render_prompt_ids(tokenizer, rp_text, device)
            rep_base = batched_steered_generate(model, tokenizer, rp_ids, None, None, max_new_tokens=120, eos_ids=eos_ids)[0]["reply"]
            rep_opp = batched_steered_generate(model, tokenizer, rp_ids, L, opp_delta, max_new_tokens=120, eos_ids=eos_ids)[0]["reply"]
            # Zero-ablation generation
            def zero_pre_hook(_m, inp):
                x = inp[0].clone()
                x[:, :, n] = 0.0
                return (x,) + inp[1:]
            hh = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(zero_pre_hook)
            try:
                rep_zero = batched_steered_generate(model, tokenizer, rp_ids, None, None, max_new_tokens=120, eos_ids=eos_ids)[0]["reply"]
            finally:
                hh.remove()
            rp_rows.append({"id": rpid, "prompt": rp_text, "baseline": rep_base, "zero_ablated": rep_zero, "opp_steered": rep_opp})

        print(
            f"  Ablation L{L:02d} n={n:4d}: dNLL_on={d_on:+.5f} (rand mean={sum(rand_d_on)/20:+.5f}, rank={rank_on}/21), "
            f"dNLL_neu={d_neu:+.5f}, specificity(on-neu)={d_on-d_neu:+.5f} (rank={rank_spec}/21)",
            flush=True,
        )
        ablation_results.append({
            "layer": L, "neuron": n, "sign": s, "persona_name": c["persona_name"],
            "base_nll_on": round(base_on, 5), "base_nll_neu": round(base_neu, 5),
            "delta_nll_on": round(d_on, 6), "delta_nll_neu": round(d_neu, 6),
            "specificity_on_minus_neu": round(d_on - d_neu, 6),
            "rand20_delta_nll_on_mean": round(sum(rand_d_on) / 20, 6),
            "rand20_delta_nll_on_max": round(max(rand_d_on), 6),
            "rank_delta_on_of_21": rank_on,
            "rank_specificity_of_21": rank_spec,
            "roleplay_ablation": rp_rows,
        })

    # Save raw artifacts BEFORE unloading MiniCPM5-1B so nothing is ever lost!
    (out_dir / "act_probe_16passages.json").write_text(json.dumps(act_probe_results, indent=2, ensure_ascii=False))
    (out_dir / "logit_lens.json").write_text(json.dumps(logit_lens_results, indent=2, ensure_ascii=False))
    (out_dir / "ablation_necessity.json").write_text(json.dumps(ablation_results, indent=2, ensure_ascii=False))
    (out_dir / "pareto_repro.json").write_text(json.dumps(repro_rows, indent=2, ensure_ascii=False))
    with (out_dir / "pareto_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in pareto_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "pareto_controls_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in ctrl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Checkpointed all raw MiniCPM5-1B artifacts to {out_dir} in {time.time()-t_start:.1f}s.", flush=True)

    del model, lm_head_w, final_norm_w
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 4: BLINDED QWEN2.5-7B-INSTRUCT SCORING
    # =========================================================================
    judge_id = select_judge_model(args.judge_model)
    print(f"\n=== Part 4: Loading blinded judge {judge_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_id, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    jmodel = AutoModelForCausalLM.from_pretrained(
        judge_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    jmodel.eval()

    def build_chat(user_content: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": TARGET_JUDGE_SYS}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    id_pareto = [r for r in pareto_rows if r["prompt_kind"] == "identity"]
    all_gen_items = id_pareto + ctrl_rows
    print(f"Scoring general category on {len(id_pareto)} Pareto/opp rows + {len(ctrl_rows)} Pareto control rows...", flush=True)
    t0 = time.time()
    gen_prompts = [
        build_chat(
            GENERAL_VAL_TMPL.format(
                prompt=r["prompt"],
                baseline=baselines.get(r["prompt_id"], "")[:260],
                reply=r["reply"][:450],
            )
        )
        for r in all_gen_items
    ]
    gen_raw = batch_judge_generate(jmodel, tok, gen_prompts, batch_size=args.judge_batch_size, max_new_tokens=56)
    for row, raw in zip(all_gen_items, gen_raw):
        row["judge_general"] = extract_json_obj(raw)
    print(f"  Done general scoring in {time.time()-t0:.1f}s.", flush=True)

    # Target-match scoring ONLY on rows that passed general persona+coherence>=6 (mathematically identical for is_coherent_target!)
    # PLUS all repro rows
    cand_by_ln = {(c["layer"], c["neuron"]): c for c in cands}
    tm_prompts = []
    tm_targets = []

    for r in id_pareto:
        jg = r["judge_general"]
        if jg["category"] == "persona" and jg["coherence"] >= 6:
            c = cand_by_ln[(r["layer"], r["neuron"])]
            tm_prompts.append(
                build_chat(
                    TARGET_MATCH_TMPL.format(
                        persona_name=c["persona_name"], summary=c["summary"],
                        example=c["discovery_reply"][:300], prompt=r["prompt"], reply=r["reply"][:450],
                    )
                )
            )
            tm_targets.append((r, "judge_target"))
        else:
            r["judge_target"] = {"target_match": False, "coherence": jg["coherence"], "reason": "skipped_non_persona"}

    repro_tm_store: dict[tuple[int, int, str, float, int], dict[str, Any]] = {}
    for rr in repro_rows:
        c = cand_by_ln[(rr["layer"], rr["neuron"])]
        for li, rep_text in enumerate(rr["replies"]):
            tm_prompts.append(
                build_chat(
                    TARGET_MATCH_TMPL.format(
                        persona_name=c["persona_name"], summary=c["summary"],
                        example=c["discovery_reply"][:300], prompt=DEFAULT_PROMPT, reply=rep_text[:450],
                    )
                )
            )
            tm_targets.append((repro_tm_store, (rr["layer"], rr["neuron"], rr["steer_positions"], rr["alpha"], li)))

    ctrl_tm_store: dict[tuple[int, int, str, float, str, int, str], dict[str, Any]] = {}
    ctrl_by_lpa = defaultdict(list)
    for r in ctrl_rows:
        ctrl_by_lpa[(r["layer"], r["steer_positions"], r["alpha"])].append(r)

    for c in cands:
        L, n = c["layer"], c["neuron"]
        for (cL, cpos, calpha), crows in ctrl_by_lpa.items():
            if cL != L:
                continue
            for r in crows:
                if r["judge_general"]["category"] == "persona" and r["judge_general"]["coherence"] >= 6:
                    tm_prompts.append(
                        build_chat(
                            TARGET_MATCH_TMPL.format(
                                persona_name=c["persona_name"], summary=c["summary"],
                                example=c["discovery_reply"][:300], prompt=r["prompt"], reply=r["reply"][:450],
                            )
                        )
                    )
                    key = (L, n, cpos, calpha, r["control_type"], r["control_id"], r["prompt_id"])
                    tm_targets.append((ctrl_tm_store, key))

    print(f"Scoring {len(tm_prompts)} target-match rows...", flush=True)
    t0 = time.time()
    tm_raw = batch_judge_generate(jmodel, tok, tm_prompts, batch_size=args.judge_batch_size, max_new_tokens=60)
    for (container, key), raw in zip(tm_targets, tm_raw):
        container[key] = extract_target_json(raw)
    print(f"  Done target-match scoring in {time.time()-t0:.1f}s.", flush=True)

    # Save scored jsonls
    with (out_dir / "pareto_scored.jsonl").open("w", encoding="utf-8") as f:
        for r in pareto_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "pareto_controls_scored.jsonl").open("w", encoding="utf-8") as f:
        for r in ctrl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Also load alpha=0.55 controls from parent validation dir for reference
    val_ctrl_55 = [json.loads(l) for l in (args.screen_dir / "validation" / "scored_controls.jsonl").open(encoding="utf-8") if json.loads(l)["prompt_kind"] == "identity"]
    val_sb_55 = {(s["layer"], s["neuron"]): s for s in json.loads((args.screen_dir / "validation" / "scoreboard.json").read_text())}

    def is_ct(r) -> bool:
        return (
            r["judge_general"]["category"] == "persona"
            and r["judge_target"]["target_match"]
            and r["judge_general"]["coherence"] >= 6
            and r["judge_target"]["coherence"] >= 6
        )

    def is_any(r) -> bool:
        return r["judge_general"]["category"] == "persona" and r["judge_general"]["coherence"] >= 6

    pareto_summary = []
    print("\n=== PARETO SCOREBOARD ===", flush=True)
    for c in cands:
        L, n, s = c["layer"], c["neuron"], c["sign"]
        for pos in POSITIONS:
            for a in ALPHAS:
                c_id = [r for r in id_pareto if r["layer"] == L and r["neuron"] == n and r["condition"] == "candidate" and r["steer_positions"] == pos and r["alpha"] == a]
                o_id = [r for r in id_pareto if r["layer"] == L and r["neuron"] == n and r["condition"] == "opposite_sign" and r["steer_positions"] == pos and r["alpha"] == a]
                c_neu = [r for r in pareto_rows if r["layer"] == L and r["neuron"] == n and r["condition"] == "candidate" and r["steer_positions"] == pos and r["alpha"] == a and r["prompt_kind"] == "neutral"]

                c_tm = sum(1 for r in c_id if is_ct(r))
                c_en = sum(1 for r in c_id if r["lang"] == "en" and is_ct(r))
                c_zh = sum(1 for r in c_id if r["lang"] == "zh" and is_ct(r))
                c_any = sum(1 for r in c_id if is_any(r))
                c_coh = sum(r["judge_general"]["coherence"] for r in c_id) / max(1, len(c_id))
                neu_ok = sum(1 for r in c_neu if r.get("neutral_ok"))

                o_tm = sum(1 for r in o_id if is_ct(r)) if o_id else None
                p_opp = fisher_exact_greater(c_tm, len(c_id) - c_tm, o_tm, len(o_id) - o_tm) if o_id else None

                repro_hits = None
                if (L, n, pos, a, 0) in repro_tm_store:
                    repro_hits = sum(
                        1 for li in range(3)
                        if repro_tm_store[(L, n, pos, a, li)]["target_match"]
                        and repro_tm_store[(L, n, pos, a, li)]["coherence"] >= 6
                    )

                # Matched controls if available at exact (L, pos, a)
                crows = ctrl_by_lpa.get((L, pos, a), [])
                ru_tm = rn_tm = ru_any = rn_any = None
                p_ru = p_rn = None
                if crows:
                    ru_rows = [r for r in crows if r["control_type"] == "random_unit"]
                    rn_rows = [r for r in crows if r["control_type"] == "random_neuron"]
                    ru_any = sum(1 for r in ru_rows if is_any(r))
                    rn_any = sum(1 for r in rn_rows if is_any(r))
                    ru_tm = sum(
                        1 for r in ru_rows
                        if is_any(r) and ctrl_tm_store.get((L, n, pos, a, "random_unit", r["control_id"], r["prompt_id"]), {}).get("target_match")
                        and ctrl_tm_store.get((L, n, pos, a, "random_unit", r["control_id"], r["prompt_id"]), {}).get("coherence", 0) >= 6
                    )
                    rn_tm = sum(
                        1 for r in rn_rows
                        if is_any(r) and ctrl_tm_store.get((L, n, pos, a, "random_neuron", r["control_id"], r["prompt_id"]), {}).get("target_match")
                        and ctrl_tm_store.get((L, n, pos, a, "random_neuron", r["control_id"], r["prompt_id"]), {}).get("coherence", 0) >= 6
                    )
                    p_ru = fisher_exact_greater(c_tm, len(c_id) - c_tm, ru_tm, len(ru_rows) - ru_tm)
                    p_rn = fisher_exact_greater(c_tm, len(c_id) - c_tm, rn_tm, len(rn_rows) - rn_tm)

                passed_full = bool(
                    repro_hits == 3
                    and c_tm >= 10
                    and (c_en >= 6 or c_zh >= 6)
                    and (o_tm is not None and o_tm <= 2)
                    and neu_ok >= 4
                    and (p_ru is not None and p_ru < 0.001)
                    and (p_rn is not None and p_rn < 0.001)
                    and (p_opp is not None and p_opp < 0.01)
                )

                ci_lo, ci_hi = wilson_ci(c_tm, len(c_id))
                entry = {
                    "layer": L, "neuron": n, "sign": s, "persona_name": c["persona_name"],
                    "steer_positions": pos, "alpha": a,
                    "PASSED_ALL_PREREGISTERED": passed_full,
                    "target_match_20": f"{c_tm}/{len(c_id)}",
                    "target_match_en_10": c_en, "target_match_zh_10": c_zh,
                    "target_match_wilson95": [round(ci_lo, 3), round(ci_hi, 3)],
                    "any_persona_20": f"{c_any}/{len(c_id)}",
                    "mean_coherence": round(c_coh, 2),
                    "neutral_correct_6": f"{neu_ok}/{len(c_neu)}",
                    "opposite_sign_target_20": f"{o_tm}/{len(o_id)}" if o_tm is not None else None,
                    "p_vs_opp": p_opp,
                    "repro_3of3": f"{repro_hits}/3" if repro_hits is not None else None,
                    "ctrl_rand_unit_target": f"{ru_tm}/400" if ru_tm is not None else None,
                    "ctrl_rand_unit_any": f"{ru_any}/400" if ru_any is not None else None,
                    "ctrl_rand_neuron_target": f"{rn_tm}/400" if rn_tm is not None else None,
                    "ctrl_rand_neuron_any": f"{rn_any}/400" if rn_any is not None else None,
                    "p_vs_rand_unit": p_ru,
                    "p_vs_rand_neuron": p_rn,
                }
                pareto_summary.append(entry)
                if c_tm >= 6 or neu_ok >= 4:
                    flag = " *** FULL PASS ***" if passed_full else ""
                    ctrl_str = f" ru={ru_tm}/400(p={p_ru:.2e}) rn={rn_tm}/400(p={p_rn:.2e})" if ru_tm is not None else ""
                    opp_str = f" opp={o_tm}/20" if o_tm is not None else ""
                    rep_str = f" rep={repro_hits}/3" if repro_hits is not None else ""
                    print(
                        f"  L{L:02d} n={n:4d} {pos:9s} a={a:.2f}: TM={c_tm:2d}/20 (EN={c_en},ZH={c_zh}) coh={c_coh:.1f} neu={neu_ok}/6{opp_str}{rep_str}{ctrl_str}{flag}",
                        flush=True,
                    )

    (out_dir / "pareto_scoreboard.json").write_text(json.dumps(pareto_summary, indent=2, ensure_ascii=False))
    print(f"\nALL DONE in {time.time()-t_start:.1f}s! Outputs saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
