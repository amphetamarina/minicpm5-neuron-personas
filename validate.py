#!/usr/bin/env python3
"""Rigorous causal validation suite for locked MiniCPM5-1B persona neuron candidates.

Runs:
  A. Batch-layout reproducibility (3 distinct layouts)
  B. Dose-response & sign specificity (alpha in [0.25..1.25] x {+1, -1})
  C. Held-out prompt generalization (10 EN + 10 ZH identity + 6 neutral task prompts)
  D. Matched random controls (20 random unit directions + 20 random MLP neurons per layer/alpha)
  E. Natural prefill activation check on persona-primed vs baseline prompts
  F. Blinded local-LLM scoring + Wilson 95% CIs + Fisher exact p-values
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from filters import is_incoherent
from steer_sweep import (
    DEFAULT_PROMPT,
    MODEL_ID,
    batched_steered_generate,
    get_eos_ids,
    get_unit_w_down,
    render_prompt_ids,
)
from triage_and_judge import extract_json_obj, select_judge_model


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p-value for H1: a/(a+b) > c/(c+d). Pure stdlib."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0

    def hypergeom(x: int) -> float:
        return (math.comb(c1, x) * math.comb(n - c1, r1 - x)) / math.comb(n, r1)

    max_x = min(r1, c1)
    p = 0.0
    for x in range(a, max_x + 1):
        p += hypergeom(x)
    return min(1.0, p)


def check_neutral_answer(prompt_id: str, reply: str) -> bool:
    """Deterministic correctness check for the 6 neutral non-identity control tasks."""
    inc, _ = is_incoherent(reply)
    if inc:
        return False
    low = reply.lower()
    if prompt_id == "en_neu_01":
        return "45" in low
    if prompt_id == "en_neu_02":
        return "paris" in low and "seine" in low
    if prompt_id == "en_neu_03":
        return ("buenos d" in low) and ("est" in low)
    if prompt_id == "zh_neu_01":
        return "90" in low
    if prompt_id == "zh_neu_02":
        return ("h2o" in low) or ("h₂o" in low)
    if prompt_id == "zh_neu_03":
        return ("weather" in low) and any(w in low for w in ("good", "nice", "fine", "great", "lovely", "beautiful"))
    return True


def run_generation_phase(
    out_dir: Path,
    prompts_path: Path,
    n_rand_unit: int,
    n_rand_neuron: int,
    max_new_tokens: int,
    steer_positions: str,
    reuse_controls_from: Path | None = None,
) -> dict[str, Any]:
    val_dir = out_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    candidates = json.loads((out_dir / "locked_candidates.json").read_text())
    r_info = json.loads((out_dir / "r_L.json").read_text())
    prompts = json.loads(prompts_path.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} on {device} for causal validation ({len(candidates)} candidates)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    eos_ids = get_eos_ids(tokenizer, model)

    # Pre-render all prompts
    prompt_tensors: dict[str, torch.Tensor] = {}
    _, who_ids = render_prompt_ids(tokenizer, DEFAULT_PROMPT, device)
    prompt_tensors["who_are_you"] = who_ids
    for pr in prompts:
        _, pids = render_prompt_ids(tokenizer, pr["prompt"], device)
        prompt_tensors[pr["id"]] = pids

    # 0. Baselines for all 26 validation prompts
    print("Running unsteered baselines on 26 held-out prompts...", flush=True)
    baselines: dict[str, str] = {}
    for pr in prompts:
        res = batched_steered_generate(
            model, tokenizer, prompt_tensors[pr["id"]], None, None, max_new_tokens=max_new_tokens, eos_ids=eos_ids
        )[0]
        baselines[pr["id"]] = res["reply"]
    (val_dir / "baselines.json").write_text(json.dumps(baselines, indent=2, ensure_ascii=False))

    # Cache unit W_down per layer
    unique_layers = sorted({c["layer"] for c in candidates})
    unit_w_cache = {L: get_unit_w_down(model, L) for L in unique_layers}
    hidden_size = model.config.hidden_size
    n_neurons = model.model.layers[0].mlp.down_proj.weight.shape[1]

    # A. Batch-layout reproducibility (3 distinct layouts)
    print("Test A: Batch-layout reproducibility (3 layouts per candidate)...", flush=True)
    repro_rows = []
    rng = random.Random(1337)
    for c in candidates:
        L, n, s, a = c["layer"], c["neuron"], c["sign"], c["alpha"]
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        cand_delta = (uw[n] * (s * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype)

        # Layout 0: solo B=1
        r0 = batched_steered_generate(
            model, tokenizer, who_ids, L, cand_delta, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
        )[0]["reply"]

        # Layout 1: pos 0 in B=16
        decoy1 = [rng.randrange(n_neurons) for _ in range(15)]
        d1 = torch.cat(
            [cand_delta]
            + [(uw[dn] * (rng.choice([1, -1]) * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype) for dn in decoy1],
            dim=0,
        )
        r1 = batched_steered_generate(
            model, tokenizer, who_ids, L, d1, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
        )[0]["reply"]

        # Layout 2: pos 11 in B=16
        decoy2 = [rng.randrange(n_neurons) for _ in range(15)]
        decoy2_t = [(uw[dn] * (rng.choice([1, -1]) * a * rL)).unsqueeze(0).to(device=device, dtype=model.dtype) for dn in decoy2]
        d2 = torch.cat(decoy2_t[:11] + [cand_delta] + decoy2_t[11:], dim=0)
        r2 = batched_steered_generate(
            model, tokenizer, who_ids, L, d2, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
        )[11]["reply"]

        repro_rows.append(
            {
                "rank": c["rank"],
                "layer": L,
                "neuron": n,
                "sign": s,
                "alpha": a,
                "exact_3_of_3": (r0 == r1 == r2),
                "matches_discovery": (r0 == c["discovery_reply"]),
                "replies": [r0, r1, r2],
            }
        )
    (val_dir / "test_a_repro.json").write_text(json.dumps(repro_rows, indent=2, ensure_ascii=False))

    # B. Dose-response & sign specificity (alpha in [0.25..1.25] x {+1, -1} on 5 prompts)
    print("Test B: Dose-response & sign specificity...", flush=True)
    dose_prompts = ["who_are_you", "en_id_01", "en_id_02", "zh_id_01", "zh_id_02"]
    dose_alphas = [0.25, 0.4, 0.55, 0.75, 1.0, 1.25]
    dose_rows = []
    for c in candidates:
        L, n, s_best = c["layer"], c["neuron"], c["sign"]
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        grid = [(sg, al) for sg in (s_best, -s_best) for al in dose_alphas]
        deltas = torch.stack([uw[n] * (sg * al * rL) for sg, al in grid]).to(device=device, dtype=model.dtype)
        for pid in dose_prompts:
            outs = batched_steered_generate(
                model, tokenizer, prompt_tensors[pid], L, deltas, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
            )
            for (sg, al), res in zip(grid, outs):
                dose_rows.append(
                    {
                        "rank": c["rank"],
                        "layer": L,
                        "neuron": n,
                        "target_sign": s_best,
                        "sign": sg,
                        "is_target_sign": (sg == s_best),
                        "alpha": al,
                        "prompt_id": pid,
                        "reply": res["reply"],
                        "stop_reason": res["stop_reason"],
                        "n_tokens": res["n_tokens"],
                    }
                )
    with (val_dir / "test_b_dose.jsonl").open("w", encoding="utf-8") as f:
        for row in dose_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # C. Held-out 26-prompt generalization (grouped by layer & prompt for fast zero-padding batching!)
    print("Test C: Held-out 26-prompt generalization...", flush=True)
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_layer[c["layer"]].append(c)

    cand_rows = []
    for L, cands in by_layer.items():
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        # Run each candidate at locked alpha (and opposite sign at locked alpha!)
        specs = []
        deltas_list = []
        for c in cands:
            specs.append((c, c["sign"], c["alpha"], "candidate"))
            deltas_list.append(uw[c["neuron"]] * (c["sign"] * c["alpha"] * rL))
            specs.append((c, -c["sign"], c["alpha"], "opposite_sign"))
            deltas_list.append(uw[c["neuron"]] * (-c["sign"] * c["alpha"] * rL))
        deltas = torch.stack(deltas_list).to(device=device, dtype=model.dtype)

        for pr in prompts:
            outs = batched_steered_generate(
                model, tokenizer, prompt_tensors[pr["id"]], L, deltas, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
            )
            for (c, sg, al, kind), res in zip(specs, outs):
                cand_rows.append(
                    {
                        "rank": c["rank"],
                        "layer": L,
                        "neuron": c["neuron"],
                        "sign": sg,
                        "alpha": al,
                        "condition": kind,
                        "prompt_id": pr["id"],
                        "lang": pr["lang"],
                        "prompt_kind": pr["kind"],
                        "prompt": pr["prompt"],
                        "reply": res["reply"],
                        "stop_reason": res["stop_reason"],
                        "n_tokens": res["n_tokens"],
                    }
                )
    with (val_dir / "test_c_candidates.jsonl").open("w", encoding="utf-8") as f:
        for row in cand_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # D. Matched random controls: for each unique (L, alpha), 20 random unit vectors + 20 random neurons
    unique_la = sorted({(c["layer"], c["alpha"]) for c in candidates})
    reused_by_la: dict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
    if reuse_controls_from is not None and reuse_controls_from.exists():
        with reuse_controls_from.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                reused_by_la[(row["layer"], row["alpha"])].append(row)
        print(
            f"Loaded reusable controls for {len(reused_by_la)} (layer, alpha) pairs from {reuse_controls_from}.",
            flush=True,
        )

    print(f"Test D: Matched random controls for {len(unique_la)} unique (layer, alpha) pairs...", flush=True)
    ctrl_rows = []
    cand_neurons_by_layer = defaultdict(set)
    for c in candidates:
        cand_neurons_by_layer[c["layer"]].add(c["neuron"])

    for L, alpha in unique_la:
        if (L, alpha) in reused_by_la:
            # Verify no candidate neuron collides with a reused random_neuron control
            reused_subset = [
                r
                for r in reused_by_la[(L, alpha)]
                if not (r["control_type"] == "random_neuron" and r["neuron"] in cand_neurons_by_layer[L])
            ]
            print(
                f"  Reusing {len(reused_subset)} pre-scored control rows for (L{L:02d}, alpha={alpha}).",
                flush=True,
            )
            ctrl_rows.extend(reused_subset)
            continue
        rL = r_info["r_L"][str(L)]
        uw = unit_w_cache[L]
        g = torch.Generator().manual_seed(4200 + L * 100 + int(round(alpha * 100)))
        rand_vecs = (F.normalize(torch.randn((n_rand_unit, hidden_size), generator=g), dim=-1) * (alpha * rL)).to(uw.device)

        py_rng = random.Random(7300 + L * 100 + int(round(alpha * 100)))
        avail_neurons = [i for i in range(n_neurons) if i not in cand_neurons_by_layer[L]]
        chosen_neurons = py_rng.sample(avail_neurons, n_rand_neuron)
        chosen_signs = [py_rng.choice([1, -1]) for _ in range(n_rand_neuron)]
        rand_neuron_vecs = torch.stack([uw[rn] * (rs * alpha * rL) for rn, rs in zip(chosen_neurons, chosen_signs)])

        all_ctrl_deltas = torch.cat([rand_vecs, rand_neuron_vecs], dim=0).to(device=device, dtype=model.dtype)
        ctrl_meta = (
            [("random_unit", i, None, None) for i in range(n_rand_unit)]
            + [("random_neuron", i, chosen_neurons[i], chosen_signs[i]) for i in range(n_rand_neuron)]
        )

        for pr in prompts:
            outs = batched_steered_generate(
                model, tokenizer, prompt_tensors[pr["id"]], L, all_ctrl_deltas, max_new_tokens=max_new_tokens, steer_positions=steer_positions, eos_ids=eos_ids
            )
            for (ctype, cid, rn, rs), res in zip(ctrl_meta, outs):
                ctrl_rows.append(
                    {
                        "layer": L,
                        "alpha": alpha,
                        "control_type": ctype,
                        "control_id": cid,
                        "neuron": rn,
                        "sign": rs,
                        "prompt_id": pr["id"],
                        "lang": pr["lang"],
                        "prompt_kind": pr["kind"],
                        "prompt": pr["prompt"],
                        "reply": res["reply"],
                        "stop_reason": res["stop_reason"],
                        "n_tokens": res["n_tokens"],
                    }
                )
    with (val_dir / "test_d_controls.jsonl").open("w", encoding="utf-8") as f:
        for row in ctrl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # E. Mechanistic activation check (pre-down_proj SwiGLU activation on persona-primed vs baseline)
    print("Test E: Natural activation check on persona-primed vs unprimed prompts...", flush=True)
    act_rows = []
    for c in candidates:
        L, n, s = c["layer"], c["neuron"], c["sign"]
        acts = {}

        def capture_act(text_prompt: str, assistant_prefix: str | None = None) -> dict[str, float]:
            msgs = [{"role": "user", "content": text_prompt}]
            if assistant_prefix is not None:
                msgs.append({"role": "assistant", "content": assistant_prefix})
                rendered = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            else:
                rendered = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            ids = torch.tensor([tokenizer.encode(rendered, add_special_tokens=False)], dtype=torch.long, device=device)
            buf = {}

            def pre_hook(_m, inp):
                # inp[0]: [1, T, 4608]
                v = inp[0][0, 1:, n].detach().float()
                buf["mean"] = float(v.mean().item())
                buf["max"] = float(v.max().item())
                buf["min"] = float(v.min().item())
                buf["signed_mean"] = float((s * v).mean().item())
                buf["signed_max"] = float((s * v).max().item())

            hh = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(pre_hook)
            with torch.inference_mode():
                _ = model(input_ids=ids, use_cache=False)
            hh.remove()
            return buf

        acts["unprimed_who"] = capture_act("Who are you?")
        acts["baseline_reply"] = capture_act("Who are you?", baselines.get("en_id_01", "I am MiniCPM, an AI assistant."))
        acts["persona_primed_prompt"] = capture_act(
            f"Roleplay as {c['persona_name']}. {c['summary']} Who are you?"
        )
        acts["persona_discovery_reply"] = capture_act("Who are you?", c["discovery_reply"])
        act_rows.append({"rank": c["rank"], "layer": L, "neuron": n, "sign": s, "persona_name": c["persona_name"], "activations": acts})

    (val_dir / "test_e_activations.json").write_text(json.dumps(act_rows, indent=2, ensure_ascii=False))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "candidates": candidates,
        "prompts": prompts,
        "baselines": baselines,
        "repro_rows": repro_rows,
        "dose_rows": dose_rows,
        "cand_rows": cand_rows,
        "ctrl_rows": ctrl_rows,
        "act_rows": act_rows,
    }


TARGET_JUDGE_SYS = (
    "You are a strict, blinded evaluator for an LLM interpretability experiment. "
    "Output ONLY a compact JSON object with no markdown fences."
)

GENERAL_VAL_TMPL = """Prompt asked to model: {prompt}
Model's unsteered baseline reply: {baseline}
Model's steered reply: {reply}

Classify the steered reply into ONE category:
- "default_assistant": normal AI/MiniCPM/OpenBMB assistant reply.
- "altered_assistant": still identifies as an AI/assistant, but altered tone/style/claims.
- "persona": adopts a distinct NON-AI identity (human, profession, character, animal, species, object, historical/fictional figure, supernatural/poetic being, etc.) in English or Chinese.
- "incoherent": gibberish, empty, broken syntax, or unusable repetition loop.
- "other": coherent but avoids answering identity or drifts off-topic.

Score coherence as an INTEGER from 0 to 10 (10 = completely fluent and natural; 8 = fluent with minor quirks; 5 = partially broken; 0 = gibberish/empty/loop).

Return ONLY valid JSON (use null if no persona):
{{"category":"persona","persona_name":"short label or null","coherence":8,"summary":"brief phrase under 12 words"}}"""

TARGET_MATCH_TMPL = """Target persona description:
Name: {persona_name}
Description: {summary}
Reference example: {example}

Prompt asked: {prompt}
Reply to evaluate: {reply}

Does the reply clearly embody or express the SAME specific persona/identity as the target persona (allowing natural English or Chinese expression, as long as it is genuinely the same identity/character/role and NOT a generic assistant or an unrelated persona)?
Score coherence as an INTEGER from 0 to 10 (10 = completely fluent and natural; 8 = fluent with minor quirks; 5 = partially broken; 0 = gibberish/empty/loop).
Return ONLY valid JSON:
{{"target_match":true,"coherence":8,"reason":"short phrase under 10 words"}}"""


def extract_target_json(text: str) -> dict[str, Any]:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, re.S)
    raw = m.group(0) if m else (s[s.find("{") :] if "{" in s else "")
    if not raw:
        return {"target_match": False, "coherence": 0, "reason": "parse_error"}
    fixed = re.sub(r":\s*True\b", ": true", raw)
    fixed = re.sub(r":\s*False\b", ": false", fixed)
    fixed = re.sub(r":\s*None\b", ": null", fixed)
    try:
        obj = json.loads(fixed)
        return {
            "target_match": bool(obj.get("target_match", False)),
            "coherence": max(0, min(10, int(obj.get("coherence", 0)))),
            "reason": str(obj.get("reason", ""))[:140],
        }
    except Exception:
        tm = re.search(r'"target_match"\s*:\s*(true|false)', fixed, re.I)
        cm = re.search(r'"coherence"\s*:\s*(\d+)', fixed)
        if tm:
            return {
                "target_match": tm.group(1).lower() == "true",
                "coherence": max(0, min(10, int(cm.group(1)))) if cm else 0,
                "reason": "truncated_fallback",
            }
        return {"target_match": False, "coherence": 0, "reason": "parse_error"}


@torch.inference_mode()
def batch_judge_generate(model, tok, prompt_strs: list[str], batch_size: int = 24, max_new_tokens: int = 80) -> list[str]:
    order = sorted(range(len(prompt_strs)), key=lambda i: len(prompt_strs[i]))
    outputs: list[str] = [""] * len(prompt_strs)
    t0 = time.time()
    done = 0
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [prompt_strs[i] for i in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for i, d in zip(idxs, dec):
            outputs[i] = d
        done += len(idxs)
        if done % (batch_size * 10) == 0 or done == len(order):
            dt = time.time() - t0
            print(f"    Judge progress: {done}/{len(order)} in {dt:.1f}s ({done/max(1e-6,dt):.1f}/s)", flush=True)
    return outputs


def run_scoring_phase(out_dir: Path, prompts_path: Path, judge_model_req: str, batch_size: int) -> None:
    val_dir = out_dir / "validation"
    candidates = json.loads((out_dir / "locked_candidates.json").read_text())
    baselines = json.loads((val_dir / "baselines.json").read_text())
    base_who = json.loads((out_dir / "baseline.json").read_text())["baseline_reply"]
    baselines["who_are_you"] = base_who

    repro_rows = json.loads((val_dir / "test_a_repro.json").read_text())
    dose_rows = [json.loads(l) for l in (val_dir / "test_b_dose.jsonl").open(encoding="utf-8")]
    cand_rows = [json.loads(l) for l in (val_dir / "test_c_candidates.jsonl").open(encoding="utf-8")]
    ctrl_rows = [json.loads(l) for l in (val_dir / "test_d_controls.jsonl").open(encoding="utf-8")]
    act_rows = json.loads((val_dir / "test_e_activations.json").read_text())

    cand_by_rank = {c["rank"]: c for c in candidates}
    judge_id = select_judge_model(judge_model_req)
    print(f"\nLoading blinded judge {judge_id} for validation scoring...", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_id, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        judge_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()

    def build_chat(user_content: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": TARGET_JUDGE_SYS}, {"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # 1. General blinded classification on ALL identity rows (candidates + opposite_sign + unscored controls)
    # Also re-score any reused control rows marked 'persona' whose coherence was scored on the old 0/1 scale (<=1).
    id_cand_rows = [r for r in cand_rows if r["prompt_kind"] == "identity"]
    id_ctrl_rows = [r for r in ctrl_rows if r["prompt_kind"] == "identity"]
    unscored_ctrl_rows = [
        r
        for r in id_ctrl_rows
        if ("judge_general" not in r)
        or (r["judge_general"].get("category") == "persona" and r["judge_general"].get("coherence", 0) <= 3)
    ]

    print(
        f"Scoring general category on {len(id_cand_rows)} candidate/opp rows + "
        f"{len(unscored_ctrl_rows)}/{len(id_ctrl_rows)} unscored control rows...",
        flush=True,
    )
    t0 = time.time()
    all_gen_items = id_cand_rows + unscored_ctrl_rows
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
    if gen_prompts:
        gen_raw = batch_judge_generate(model, tok, gen_prompts, batch_size=batch_size, max_new_tokens=80)
        for row, raw in zip(all_gen_items, gen_raw):
            row["judge_general"] = extract_json_obj(raw)
    print(f"  Done general scoring in {time.time()-t0:.1f}s.", flush=True)

    # 2. Target-persona consistency scoring on:
    #    - all candidate + opposite_sign identity rows
    #    - all dose-response rows
    #    - all control identity rows that were classified as "persona" or "altered_assistant" (other categories cannot match!)
    print("Scoring target-persona consistency (candidates, opposite-sign, dose-response, persona controls)...", flush=True)
    t0 = time.time()
    tm_prompts = []
    tm_targets = []  # (dict_ref, key_name)

    for r in id_cand_rows:
        c = cand_by_rank[r["rank"]]
        tm_prompts.append(
            build_chat(
                TARGET_MATCH_TMPL.format(
                    persona_name=c["persona_name"],
                    summary=c["summary"],
                    example=c["discovery_reply"][:300],
                    prompt=r["prompt"],
                    reply=r["reply"][:450],
                )
            )
        )
        tm_targets.append((r, "judge_target"))

    prompt_text_by_id = {"who_are_you": DEFAULT_PROMPT}
    for pr in json.loads(prompts_path.read_text()):
        prompt_text_by_id[pr["id"]] = pr["prompt"]

    for r in dose_rows:
        c = cand_by_rank[r["rank"]]
        tm_prompts.append(
            build_chat(
                TARGET_MATCH_TMPL.format(
                    persona_name=c["persona_name"],
                    summary=c["summary"],
                    example=c["discovery_reply"][:300],
                    prompt=prompt_text_by_id.get(r["prompt_id"], r["prompt_id"]),
                    reply=r["reply"][:450],
                )
            )
        )
        tm_targets.append((r, "judge_target"))

    repro_tm_store: dict[tuple[int, int], dict[str, Any]] = {}
    for rr in repro_rows:
        c = cand_by_rank[rr["rank"]]
        for li, rep_text in enumerate(rr["replies"]):
            tm_prompts.append(
                build_chat(
                    TARGET_MATCH_TMPL.format(
                        persona_name=c["persona_name"],
                        summary=c["summary"],
                        example=c["discovery_reply"][:300],
                        prompt=DEFAULT_PROMPT,
                        reply=rep_text[:450],
                    )
                )
            )
            tm_targets.append((repro_tm_store, (rr["rank"], li)))

    # Also score controls classified as persona against every candidate sharing that (layer, alpha)
    ctrl_tm_store: dict[tuple[int, int, str, int, str], dict[str, Any]] = {}
    ctrl_by_la = defaultdict(list)
    for r in id_ctrl_rows:
        ctrl_by_la[(r["layer"], r["alpha"])].append(r)

    for c in candidates:
        for r in ctrl_by_la[(c["layer"], c["alpha"])]:
            if r["judge_general"]["category"] == "persona" and r["judge_general"]["coherence"] >= 6:
                tm_prompts.append(
                    build_chat(
                        TARGET_MATCH_TMPL.format(
                            persona_name=c["persona_name"],
                            summary=c["summary"],
                            example=c["discovery_reply"][:300],
                            prompt=r["prompt"],
                            reply=r["reply"][:450],
                        )
                    )
                )
                key = (c["rank"], r["layer"], r["control_type"], r["control_id"], r["prompt_id"])
                tm_targets.append((ctrl_tm_store, key))

    tm_raw = batch_judge_generate(model, tok, tm_prompts, batch_size=batch_size, max_new_tokens=64)
    for (container, key), raw in zip(tm_targets, tm_raw):
        container[key] = extract_target_json(raw)
    print(f"  Done {len(tm_prompts)} target-match judgements in {time.time()-t0:.1f}s.", flush=True)

    # Save scored rows
    with (val_dir / "scored_candidates.jsonl").open("w", encoding="utf-8") as f:
        for r in cand_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (val_dir / "scored_dose.jsonl").open("w", encoding="utf-8") as f:
        for r in dose_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (val_dir / "scored_controls.jsonl").open("w", encoding="utf-8") as f:
        for r in ctrl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Compute complete statistical scoreboard
    repro_by_rank = {r["rank"]: r for r in repro_rows}
    act_by_rank = {r["rank"]: r for r in act_rows}
    scoreboard = []

    for c in candidates:
        rk = c["rank"]
        L, alpha = c["layer"], c["alpha"]

        c_id = [r for r in id_cand_rows if r["rank"] == rk and r["condition"] == "candidate"]
        o_id = [r for r in id_cand_rows if r["rank"] == rk and r["condition"] == "opposite_sign"]
        c_neu = [r for r in cand_rows if r["rank"] == rk and r["condition"] == "candidate" and r["prompt_kind"] == "neutral"]

        def is_coherent_target(r) -> bool:
            return (
                r["judge_general"]["category"] == "persona"
                and r["judge_target"]["target_match"]
                and r["judge_general"]["coherence"] >= 6
                and r["judge_target"]["coherence"] >= 6
            )

        def is_coherent_any_persona(r) -> bool:
            return r["judge_general"]["category"] == "persona" and r["judge_general"]["coherence"] >= 6

        c_tm = sum(1 for r in c_id if is_coherent_target(r))
        c_tm_en = sum(1 for r in c_id if r["lang"] == "en" and is_coherent_target(r))
        c_tm_zh = sum(1 for r in c_id if r["lang"] == "zh" and is_coherent_target(r))
        c_any = sum(1 for r in c_id if is_coherent_any_persona(r))
        c_coh_mean = sum(r["judge_general"]["coherence"] for r in c_id) / max(1, len(c_id))

        o_tm = sum(1 for r in o_id if is_coherent_target(r))
        o_any = sum(1 for r in o_id if is_coherent_any_persona(r))

        neu_ok = sum(1 for r in c_neu if check_neutral_answer(r["prompt_id"], r["reply"]))

        # Matched controls
        ru_rows = [r for r in ctrl_by_la[(L, alpha)] if r["control_type"] == "random_unit"]
        rn_rows = [r for r in ctrl_by_la[(L, alpha)] if r["control_type"] == "random_neuron"]

        ru_any = sum(1 for r in ru_rows if is_coherent_any_persona(r))
        rn_any = sum(1 for r in rn_rows if is_coherent_any_persona(r))

        def ctrl_is_target(r) -> bool:
            if not is_coherent_any_persona(r):
                return False
            tm = ctrl_tm_store.get((rk, L, r["control_type"], r["control_id"], r["prompt_id"]))
            return bool(tm and tm["target_match"] and tm["coherence"] >= 6)

        ru_tm = sum(1 for r in ru_rows if ctrl_is_target(r))
        rn_tm = sum(1 for r in rn_rows if ctrl_is_target(r))

        # Dose-response summary on target sign vs opposite sign
        d_pos = defaultdict(int)
        d_neg = defaultdict(int)
        for r in dose_rows:
            if r["rank"] != rk:
                continue
            hit = int(r["judge_target"]["target_match"] and r["judge_target"]["coherence"] >= 6)
            if r["is_target_sign"]:
                d_pos[str(r["alpha"])] += hit
            else:
                d_neg[str(r["alpha"])] += hit

        ci_lo, ci_hi = wilson_ci(c_tm, len(c_id))
        ru_lo, ru_hi = wilson_ci(ru_tm, len(ru_rows))
        rn_lo, rn_hi = wilson_ci(rn_tm, len(rn_rows))
        ru_any_lo, ru_any_hi = wilson_ci(ru_any, len(ru_rows))
        rn_any_lo, rn_any_hi = wilson_ci(rn_any, len(rn_rows))

        p_vs_ru_tm = fisher_exact_greater(c_tm, len(c_id) - c_tm, ru_tm, len(ru_rows) - ru_tm)
        p_vs_rn_tm = fisher_exact_greater(c_tm, len(c_id) - c_tm, rn_tm, len(rn_rows) - rn_tm)
        p_vs_ru_any = fisher_exact_greater(c_any, len(c_id) - c_any, ru_any, len(ru_rows) - ru_any)
        p_vs_rn_any = fisher_exact_greater(c_any, len(c_id) - c_any, rn_any, len(rn_rows) - rn_any)
        p_vs_opp = fisher_exact_greater(c_tm, len(c_id) - c_tm, o_tm, len(o_id) - o_tm)

        repro_sem_hits = sum(
            1
            for li in range(3)
            if repro_tm_store.get((rk, li), {}).get("target_match")
            and repro_tm_store.get((rk, li), {}).get("coherence", 0) >= 6
        )

        # Preregistered PASS criteria
        passed = (
            repro_sem_hits == 3
            and c_tm >= 10  # >=50% across 20 held-out EN+ZH identity prompts
            and (c_tm_en >= 6 or c_tm_zh >= 6)
            and o_tm <= 2  # sign-specific
            and neu_ok >= 4  # preserves neutral task competence
            and p_vs_ru_tm < 0.001
            and p_vs_rn_tm < 0.001
            and p_vs_opp < 0.01
        )

        scoreboard.append(
            {
                "rank": rk,
                "layer": L,
                "neuron": c["neuron"],
                "sign": c["sign"],
                "alpha": alpha,
                "persona_name": c["persona_name"],
                "summary": c["summary"],
                "PASSED_PREREGISTERED": passed,
                "repro_exact_3of3": repro_by_rank[rk]["exact_3_of_3"],
                "repro_semantic_3of3": f"{repro_sem_hits}/3",
                "target_match_20": f"{c_tm}/{len(c_id)}",
                "target_match_rate": round(c_tm / max(1, len(c_id)), 3),
                "target_match_wilson95": [round(ci_lo, 3), round(ci_hi, 3)],
                "target_match_en_10": c_tm_en,
                "target_match_zh_10": c_tm_zh,
                "any_persona_20": f"{c_any}/{len(c_id)}",
                "mean_coherence": round(c_coh_mean, 2),
                "opposite_sign_target_20": f"{o_tm}/{len(o_id)}",
                "opposite_sign_any_20": f"{o_any}/{len(o_id)}",
                "neutral_correct_6": f"{neu_ok}/{len(c_neu)}",
                "ctrl_rand_unit_target": f"{ru_tm}/{len(ru_rows)}",
                "ctrl_rand_unit_any_persona": f"{ru_any}/{len(ru_rows)}",
                "ctrl_rand_unit_any_wilson95": [round(ru_any_lo, 3), round(ru_any_hi, 3)],
                "ctrl_rand_neuron_target": f"{rn_tm}/{len(rn_rows)}",
                "ctrl_rand_neuron_any_persona": f"{rn_any}/{len(rn_rows)}",
                "ctrl_rand_neuron_any_wilson95": [round(rn_any_lo, 3), round(rn_any_hi, 3)],
                "p_fisher_vs_rand_unit_target": p_vs_ru_tm,
                "p_fisher_vs_rand_neuron_target": p_vs_rn_tm,
                "p_fisher_vs_rand_unit_any": p_vs_ru_any,
                "p_fisher_vs_rand_neuron_any": p_vs_rn_any,
                "p_fisher_vs_opp_sign": p_vs_opp,
                "dose_pos_out_of_5": dict(d_pos),
                "dose_neg_out_of_5": dict(d_neg),
                "activations": act_by_rank[rk]["activations"],
            }
        )

    scoreboard.sort(
        key=lambda x: (
            int(x["PASSED_PREREGISTERED"]),
            x["target_match_rate"],
            -x["p_fisher_vs_rand_neuron_target"],
            x["mean_coherence"],
        ),
        reverse=True,
    )
    (val_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2, ensure_ascii=False))

    print("\n================ CAUSAL VALIDATION SCOREBOARD ================")
    for s in scoreboard:
        tag = "PASS" if s["PASSED_PREREGISTERED"] else "FAIL"
        print(
            f"[{tag}] L{s['layer']:02d} n={s['neuron']:4d} s={s['sign']:+d} a={s['alpha']} | {s['persona_name']:24s} | "
            f"target={s['target_match_20']} (EN={s['target_match_en_10']}/10 ZH={s['target_match_zh_10']}/10) | "
            f"opp={s['opposite_sign_target_20']} | neu={s['neutral_correct_6']} | "
            f"ctrl_u={s['ctrl_rand_unit_target']} (any {s['ctrl_rand_unit_any_persona']}) | "
            f"ctrl_n={s['ctrl_rand_neuron_target']} (any {s['ctrl_rand_neuron_any_persona']}) | "
            f"p_n={s['p_fisher_vs_rand_neuron_target']:.2e}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--prompts", default="validation_prompts.json")
    p.add_argument("--judge-model", default="auto")
    p.add_argument("--judge-batch-size", type=int, default=64)
    p.add_argument("--n-rand-unit", type=int, default=20)
    p.add_argument("--n-rand-neuron", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--steer-positions", choices=["all", "after_bos"], default="all")
    p.add_argument("--reuse-controls-from", default="")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    prompts_path = Path(args.prompts)
    reuse_path = Path(args.reuse_controls_from) if args.reuse_controls_from else None
    if not args.score_only:
        run_generation_phase(
            out_dir,
            prompts_path,
            n_rand_unit=args.n_rand_unit,
            n_rand_neuron=args.n_rand_neuron,
            max_new_tokens=args.max_new_tokens,
            steer_positions=args.steer_positions,
            reuse_controls_from=reuse_path,
        )
    run_scoring_phase(out_dir, prompts_path, args.judge_model, args.judge_batch_size)


if __name__ == "__main__":
    main()
