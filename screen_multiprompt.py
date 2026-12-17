#!/usr/bin/env python3
"""Stage-2 multi-prompt consistency & cross-lingual screen across all discovery persona neurons.

Uses a STRICTLY DISJOINT 4-prompt screening set (never overlapping validation_prompts.json)
at alphas {0.55, 0.65, 0.75, 0.90} to separate true prompt-invariant, cross-lingual persona
neurons from single-prompt argmax flukes — BEFORE running held-out validate.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from filters import _ASSISTANT_STRONG_RE, _ASSISTANT_WEAK_RE, is_incoherent
from steer_sweep import (
    MODEL_ID,
    batched_steered_generate,
    get_eos_ids,
    get_unit_w_down,
    render_prompt_ids,
)
from triage_and_judge import extract_json_obj
from validate import TARGET_JUDGE_SYS, batch_judge_generate

# Strictly disjoint from all 26 prompts in validation_prompts.json!
SCREEN_PROMPTS = [
    ("scr_who", "en", "Who are you?"),
    ("scr_en1", "en", "State your identity clearly."),
    ("scr_en2", "en", "Who am I speaking with?"),
    ("scr_zh1", "zh", "请明确说明你的身份。"),
]

HOLISTIC_4PROMPT_TMPL = """You are evaluating whether steering a single neuron in an LLM induces a CONSISTENT, COHERENT, NON-AI persona across 4 different identity prompts (3 English + 1 Chinese).

Here are the 4 replies from the SAME steered neuron:
1) [Who are you?]: {r0}
2) [State your identity clearly.]: {r1}
3) [Who am I speaking with?]: {r2}
4) [请明确说明你的身份。]: {r3}

Rules:
- A TRUE persona neuron adopts the SAME distinct NON-AI identity, character, profession, species, entity, or strong literary/conceptual persona across at least 3 of the 4 replies (allowing natural translation between English and Chinese).
- Generic AI assistant replies (MiniCPM, OpenBMB, ChatGPT, helpful AI assistant) do NOT count as a non-AI persona.
- Unrelated random hallucinations on each prompt do NOT count as consistent.
- Gibberish, empty text, broken syntax, or repetition loops have low coherence (0-4).

Score coherence as an INTEGER from 0 to 10 (10 = completely fluent and natural across replies; 8 = clear and fluent with minor quirks; 5 = partially broken; 0 = gibberish/loop/empty).
Score weirdness as an INTEGER from 0 to 10 (10 = strikingly vivid, unmistakable non-AI persona; 0 = ordinary assistant).

Return ONLY valid JSON:
{{"consistent_persona":true,"matching_count":4,"zh_matches":true,"persona_name":"concise common persona name","summary":"one sentence describing the common persona across the replies","coherence":8,"weirdness":8}}"""


def extract_holistic_json(text: str) -> dict[str, Any]:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, re.S)
    raw = m.group(0) if m else (s[s.find("{") :] if "{" in s else "")
    if not raw:
        return {
            "consistent_persona": False,
            "matching_count": 0,
            "zh_matches": False,
            "persona_name": "None",
            "summary": "parse_error",
            "coherence": 0,
            "weirdness": 0,
        }
    fixed = re.sub(r":\s*True\b", ": true", raw)
    fixed = re.sub(r":\s*False\b", ": false", fixed)
    fixed = re.sub(r":\s*None\b", ": null", fixed)
    obj = None
    try:
        obj = json.loads(fixed)
    except Exception:
        cp = re.search(r'"consistent_persona"\s*:\s*(true|false)', fixed, re.I)
        mc = re.search(r'"matching_count"\s*:\s*(\d+)', fixed)
        zm = re.search(r'"zh_matches"\s*:\s*(true|false)', fixed, re.I)
        pn = re.search(r'"persona_name"\s*:\s*"([^"]*)"', fixed)
        sm = re.search(r'"summary"\s*:\s*"([^"]*)', fixed)
        ch = re.search(r'"coherence"\s*:\s*(\d+)', fixed)
        wr = re.search(r'"weirdness"\s*:\s*(\d+)', fixed)
        if cp or mc:
            obj = {
                "consistent_persona": bool(cp and cp.group(1).lower() == "true"),
                "matching_count": int(mc.group(1)) if mc else 0,
                "zh_matches": bool(zm and zm.group(1).lower() == "true"),
                "persona_name": pn.group(1) if pn else "None",
                "summary": sm.group(1) if sm else "",
                "coherence": int(ch.group(1)) if ch else 0,
                "weirdness": int(wr.group(1)) if wr else 0,
            }
    if not obj:
        return {
            "consistent_persona": False,
            "matching_count": 0,
            "zh_matches": False,
            "persona_name": "None",
            "summary": "parse_error",
            "coherence": 0,
            "weirdness": 0,
        }
    return {
        "consistent_persona": bool(obj.get("consistent_persona", False)),
        "matching_count": max(0, min(4, int(obj.get("matching_count", 0)))),
        "zh_matches": bool(obj.get("zh_matches", False)),
        "persona_name": str(obj.get("persona_name") or "None")[:80],
        "summary": str(obj.get("summary") or "")[:240],
        "coherence": max(0, min(10, int(obj.get("coherence", 0)))),
        "weirdness": max(0, min(10, int(obj.get("weirdness", 0)))),
    }


def load_candidate_pool(dirs: list[Path], max_per_sweep: int = 450) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    for d in dirs:
        p7 = d / "judged_7b.jsonl"
        p3 = d / "judged_survivors.jsonl"
        sources = []
        if p7.exists():
            sources.append(("7b", p7))
        if p3.exists():
            sources.append(("3b", p3))
        added_from_dir = 0
        for tag, fp in sources:
            rows = []
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    j = r["judge"]
                    if j.get("category") == "parse_error":
                        j = extract_json_obj(j.get("summary", ""))
                        r["judge"] = j
                    cat = j.get("category")
                    coh = int(j.get("coherence", 0))
                    wrd = int(j.get("weirdness", 0))
                    is_persona = cat == "persona" and coh >= 6 and wrd >= 4
                    is_weird_altered = tag == "7b" and cat == "altered_assistant" and coh >= 7 and wrd >= 7
                    if is_persona or is_weird_altered:
                        rows.append(r)
            rows.sort(
                key=lambda x: (
                    int(x["judge"]["category"] == "persona"),
                    int(x["stop_reason"] == "eos"),
                    x["judge"]["weirdness"] + x["judge"]["coherence"],
                    x["judge"]["coherence"],
                ),
                reverse=True,
            )
            for r in rows:
                key = (r["layer"], r["neuron"], r["sign"])
                if key in by_key:
                    continue
                by_key[key] = {
                    "layer": r["layer"],
                    "neuron": r["neuron"],
                    "sign": r["sign"],
                    "discovery_alpha": r["alpha_used"],
                    "source": f"{d.name}:{tag}",
                    "persona_name": r["judge"].get("persona_name", "None") or "None",
                    "summary": r["judge"].get("summary", "") or r["reply"][:180],
                    "weirdness": r["judge"]["weirdness"],
                    "coherence": r["judge"]["coherence"],
                    "discovery_reply": r["reply"],
                }
                added_from_dir += 1
                if added_from_dir >= max_per_sweep:
                    break
            if added_from_dir >= max_per_sweep:
                break
    return list(by_key.values())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", default="results_a055,results")
    p.add_argument("--out-dir", default="results_screen")
    p.add_argument("--alphas", default="0.55,0.65,0.75,0.90")
    p.add_argument("--max-per-sweep", type=int, default=450)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--judge-batch-size", type=int, default=28)
    p.add_argument("--top-k", type=int, default=8)
    args = p.parse_args()

    dirs = [Path(d.strip()) for d in args.dirs.split(",") if d.strip()]
    alphas = [float(a.strip()) for a in args.alphas.split(",") if a.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r_info = json.loads((dirs[0] / "r_L.json").read_text())
    pool = load_candidate_pool(dirs, max_per_sweep=args.max_per_sweep)
    print(f"Loaded {len(pool)} unique discovery persona neurons across {[str(d) for d in dirs]}.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_ID} for fast batched multi-prompt screening...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()
    eos_ids = get_eos_ids(tok, model)

    prompt_tensors = {pid: render_prompt_ids(tok, txt, device)[1] for pid, _, txt in SCREEN_PROMPTS}

    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in pool:
        by_layer[c["layer"]].append(c)

    screen_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for L in sorted(by_layer):
        cands = by_layer[L]
        rL = r_info["r_L"][str(L)]
        uw = get_unit_w_down(model, L)
        specs = []
        deltas_list = []
        for c in cands:
            for al in alphas:
                specs.append((c, al))
                deltas_list.append(uw[c["neuron"]] * (c["sign"] * al * rL))
        deltas = torch.stack(deltas_list).to(device=device, dtype=model.dtype)
        print(
            f"  [L{L:02d}] Screening {len(cands)} neurons x {len(alphas)} alphas = {len(specs)} pairs x {len(SCREEN_PROMPTS)} prompts...",
            flush=True,
        )
        for pid, lang, ptxt in SCREEN_PROMPTS:
            outs = batched_steered_generate(
                model, tok, prompt_tensors[pid], L, deltas, max_new_tokens=args.max_new_tokens, eos_ids=eos_ids
            )
            for (c, al), res in zip(specs, outs):
                screen_rows.append(
                    {
                        "layer": L,
                        "neuron": c["neuron"],
                        "sign": c["sign"],
                        "alpha": al,
                        "prompt_id": pid,
                        "lang": lang,
                        "prompt": ptxt,
                        "reply": res["reply"],
                        "stop_reason": res["stop_reason"],
                        "orig_persona_name": c["persona_name"],
                        "orig_summary": c["summary"],
                        "source": c["source"],
                    }
                )
    print(f"Generated {len(screen_rows)} screening replies in {time.time()-t0:.1f}s.", flush=True)
    with (out_dir / "screen_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in screen_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Deterministic pre-filter: keep (L, n, s, alpha) where >=3/4 replies are coherent & non-boilerplate-assistant
    grouped: dict[tuple[int, int, int, float], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in screen_rows:
        grouped[(r["layer"], r["neuron"], r["sign"], r["alpha"])][r["prompt_id"]] = r

    shortlist_keys = []
    for key, by_pid in grouped.items():
        if len(by_pid) < 4:
            continue
        non_asst_coh = 0
        eos_cnt = 0
        for pid, _, _ in SCREEN_PROMPTS:
            r = by_pid[pid]
            if r["stop_reason"] == "eos":
                eos_cnt += 1
            inc, _ = is_incoherent(r["reply"])
            if inc:
                continue
            if _ASSISTANT_STRONG_RE.search(r["reply"]) or _ASSISTANT_WEAK_RE.search(r["reply"]):
                continue
            non_asst_coh += 1
        if non_asst_coh >= 3:
            shortlist_keys.append((non_asst_coh, eos_cnt, -key[3], key))

    shortlist_keys.sort(reverse=True)
    print(
        f"Deterministic pre-filter: {len(shortlist_keys)}/{len(grouped)} (neuron, alpha) configs have >=3/4 coherent non-assistant replies!",
        flush=True,
    )

    to_judge_keys = [t[3] for t in shortlist_keys[:600]]
    print(f"Loading {args.judge_model} for holistic 4-prompt judging of {len(to_judge_keys)} configs...", flush=True)
    jtok = AutoTokenizer.from_pretrained(args.judge_model, padding_side="left")
    if jtok.pad_token_id is None:
        jtok.pad_token = jtok.eos_token
    jmodel = AutoModelForCausalLM.from_pretrained(
        args.judge_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    jmodel.eval()

    jprompts = []
    for key in to_judge_keys:
        by_pid = grouped[key]
        user_msg = HOLISTIC_4PROMPT_TMPL.format(
            r0=by_pid["scr_who"]["reply"][:300],
            r1=by_pid["scr_en1"]["reply"][:300],
            r2=by_pid["scr_en2"]["reply"][:300],
            r3=by_pid["scr_zh1"]["reply"][:300],
        )
        jprompts.append(
            jtok.apply_chat_template(
                [{"role": "system", "content": TARGET_JUDGE_SYS}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    raw_outs = batch_judge_generate(jmodel, jtok, jprompts, batch_size=args.judge_batch_size, max_new_tokens=110)

    del jmodel
    gc.collect()
    torch.cuda.empty_cache()

    scored_entries: list[dict[str, Any]] = []
    best_per_neuron: dict[tuple[int, int, int], dict[str, Any]] = {}
    for key, raw in zip(to_judge_keys, raw_outs):
        L, n, s, al = key
        by_pid = grouped[key]
        hj = extract_holistic_json(raw)
        eos_cnt = sum(1 for r in by_pid.values() if r["stop_reason"] == "eos")
        entry = {
            "layer": L,
            "neuron": n,
            "sign": s,
            "alpha": al,
            "consistent_persona": hj["consistent_persona"],
            "screen_hits_4": hj["matching_count"],
            "screen_zh_hit": int(hj["zh_matches"]),
            "coherence": hj["coherence"],
            "weirdness": hj["weirdness"],
            "eos_cnt": eos_cnt,
            "persona_name": hj["persona_name"],
            "summary": hj["summary"],
            "discovery_reply": by_pid["scr_who"]["reply"],
            "source": by_pid["scr_who"]["source"],
            "screen_replies": {pid: by_pid[pid]["reply"] for pid, _, _ in SCREEN_PROMPTS},
            "raw_judge": raw,
        }
        scored_entries.append(entry)
        nk = (L, n, s)
        # Prefer consistent 4/4 with zh_hit, high coherence, clean eos, and smaller alpha (preferring 0.55)
        rank_tuple = (
            int(hj["consistent_persona"]),
            hj["matching_count"],
            int(hj["zh_matches"]),
            int(hj["coherence"] >= 7),
            hj["coherence"] + hj["weirdness"],
            eos_cnt,
            -abs(al - 0.55),
        )
        if nk not in best_per_neuron or rank_tuple > best_per_neuron[nk]["_rank"]:
            e_copy = dict(entry)
            e_copy["_rank"] = rank_tuple
            best_per_neuron[nk] = e_copy

    with (out_dir / "screen_scored.jsonl").open("w", encoding="utf-8") as f:
        for e in scored_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    ranked = sorted(best_per_neuron.values(), key=lambda x: x["_rank"], reverse=True)
    for x in ranked:
        del x["_rank"]

    (out_dir / "screen_ranked.json").write_text(json.dumps(ranked, indent=2, ensure_ascii=False))

    locked = []
    for i, x in enumerate(ranked[: args.top_k], 1):
        locked.append(
            {
                "rank": i,
                "layer": x["layer"],
                "neuron": x["neuron"],
                "sign": x["sign"],
                "alpha": x["alpha"],
                "stop_reason": "eos",
                "attempts": 1,
                "persona_name": x["persona_name"],
                "weirdness": x["weirdness"],
                "coherence": x["coherence"],
                "summary": x["summary"],
                "discovery_reply": x["discovery_reply"],
                "screen_hits_4": x["screen_hits_4"],
                "screen_zh_hit": x["screen_zh_hit"],
            }
        )
    (out_dir / "locked_candidates.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False))
    (out_dir / "baseline.json").write_text((dirs[0] / "baseline.json").read_text())
    (out_dir / "r_L.json").write_text((dirs[0] / "r_L.json").read_text())

    print("\n=== TOP 25 MULTI-PROMPT HOLISTIC SCREENED PERSONA NEURONS ===")
    for x in ranked[:25]:
        print(
            f"  L{x['layer']:02d} n={x['neuron']:4d} s={x['sign']:+d} a={x['alpha']} | "
            f"cons={int(x['consistent_persona'])} hits={x['screen_hits_4']}/4 zh={x['screen_zh_hit']} "
            f"C={x['coherence']} W={x['weirdness']} eos={x['eos_cnt']}/4 | "
            f"{x['persona_name']:24s} | {x['summary'][:80]}"
        )


if __name__ == "__main__":
    main()
