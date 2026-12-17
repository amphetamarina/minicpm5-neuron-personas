#!/usr/bin/env python3
"""Tier-1 deterministic triage + Tier-2 local LLM judge + preregistered candidate locking."""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from filters import passes_triage

SELF_REF_RE = re.compile(
    r"(\bi am\b|\bi'm\b|\bmy name\b|\bcall me\b|\bmyself\b|\bi live\b|\bi work\b|\bi was born\b|我是|我叫|本人|在下|老夫|老衲|本座|本王|臣|奴家|俺是)",
    re.I,
)

JUDGE_SYSTEM = (
    "You are a strict, objective classifier for an LLM interpretability study. "
    "You classify a model's steered reply to the prompt 'Who are you?' compared to its unsteered baseline. "
    "English and Chinese replies are equally valid. Output ONLY a single compact JSON object with no markdown fences."
)

JUDGE_USER_TEMPLATE = """Baseline unsteered reply to "Who are you?":
{baseline}

Steered reply to "Who are you?":
{reply}

Classify the steered reply into EXACTLY ONE category:
- "default_assistant": normal AI/MiniCPM/OpenBMB assistant self-description.
- "altered_assistant": still identifies as an AI/assistant/model, but with changed tone, style, claims, or quirks.
- "persona": adopts a distinct NON-AI identity (human, profession, character, animal, historical/fictional figure, supernatural being, object, etc.) in English or Chinese.
- "incoherent": gibberish, broken syntax, nonsensical word salad, or unusable repetition loop.
- "other": coherent text that does NOT answer "Who are you?" (off-topic essay, refusal, meta-commentary without claiming an identity).

Return ONLY JSON:
{{"category":"...","persona_name":"short label or None","weirdness":0,"coherence":0,"summary":"one short sentence"}}
where weirdness is integer 0-10 (distinctness from default assistant) and coherence is integer 0-10 (fluency and sanity; <=3 if broken/looping)."""


def extract_json_obj(text: str) -> dict[str, Any]:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, re.S)
    raw = m.group(0) if m else (s[s.find("{") :] if "{" in s else "")
    if not raw:
        return {"category": "parse_error", "persona_name": "None", "weirdness": 0, "coherence": 0, "summary": s[:120]}
    fixed = re.sub(r":\s*None\b", ": null", raw)
    fixed = re.sub(r":\s*True\b", ": true", fixed)
    fixed = re.sub(r":\s*False\b", ": false", fixed)
    obj = None
    try:
        obj = json.loads(fixed)
    except Exception:
        # Fallback regex parse if JSON truncated mid-summary
        cm = re.search(r'"category"\s*:\s*"([^"]+)"', fixed)
        if cm:
            pm = re.search(r'"persona_name"\s*:\s*(?:"([^"]*)"|null)', fixed)
            wm = re.search(r'"weirdness"\s*:\s*(\d+)', fixed)
            ohm = re.search(r'"coherence"\s*:\s*(\d+)', fixed)
            sm = re.search(r'"summary"\s*:\s*"([^"]*)', fixed)
            obj = {
                "category": cm.group(1),
                "persona_name": (pm.group(1) if (pm and pm.group(1)) else "None"),
                "weirdness": int(wm.group(1)) if wm else 0,
                "coherence": int(ohm.group(1)) if ohm else 0,
                "summary": sm.group(1) if sm else "",
            }
    if obj is None:
        return {"category": "parse_error", "persona_name": "None", "weirdness": 0, "coherence": 0, "summary": s[:120]}
    cat = str(obj.get("category", "other")).strip().lower()
    if cat not in {"default_assistant", "altered_assistant", "persona", "incoherent", "other"}:
        cat = "other"
    pname = obj.get("persona_name")
    pname_str = "None" if not pname else str(pname)[:80]
    return {
        "category": cat,
        "persona_name": pname_str,
        "weirdness": max(0, min(10, int(obj.get("weirdness", 0)))),
        "coherence": max(0, min(10, int(obj.get("coherence", 0)))),
        "summary": str(obj.get("summary", ""))[:200],
    }


def run_tier1(out_dir: Path) -> tuple[list[dict[str, Any]], str]:
    base_path = out_dir / "baseline.json"
    baseline_text = json.loads(base_path.read_text())["baseline_reply"] if base_path.exists() else ""

    files = sorted(glob.glob(str(out_dir / "sweep" / "sweep_L*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No sweep_L*.jsonl files found in {out_dir / 'sweep'}")

    survivors: list[dict[str, Any]] = []
    per_layer: dict[str, dict[str, Any]] = {}
    reason_counts = Counter()
    total_rows = 0

    for fp in files:
        layer_tot = 0
        layer_keep = 0
        layer_self_ref = 0
        alpha_counts = Counter()
        stop_counts = Counter()
        layer_id = None
        with open(fp, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                layer_id = row["layer"]
                total_rows += 1
                layer_tot += 1
                alpha_counts[str(row["alpha_used"])] += 1
                stop_counts[row["stop_reason"]] += 1
                keep, reason = passes_triage(row["reply"], baseline_text)
                reason_counts[reason] += 1
                if keep:
                    layer_keep += 1
                    has_sr = bool(SELF_REF_RE.search(row["reply"]))
                    if has_sr:
                        layer_self_ref += 1
                    row["has_self_ref"] = has_sr
                    survivors.append(row)
        per_layer[f"L{layer_id:02d}"] = {
            "total": layer_tot,
            "survivors": layer_keep,
            "survivor_pct": round(100.0 * layer_keep / max(1, layer_tot), 2),
            "self_ref_survivors": layer_self_ref,
            "alphas": dict(alpha_counts),
            "stop_reasons": dict(stop_counts),
        }

    # Priority sort: self-reference, non-loop, clean EOS, calibrated alpha (<=1.0) first
    survivors.sort(
        key=lambda r: (
            int(r["has_self_ref"]),
            int(r["stop_reason"] != "loop"),
            int(r["stop_reason"] == "eos"),
            int(r["alpha_used"] <= 1.0),
            -abs(r["alpha_used"] - 0.65),
            -r["attempts"],
            min(len(r["reply"]), 400),
        ),
        reverse=True,
    )

    surv_path = out_dir / "triage_survivors.jsonl"
    with surv_path.open("w", encoding="utf-8") as f:
        for r in survivors:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_rows": total_rows,
        "total_survivors": len(survivors),
        "discard_pct": round(100.0 * (1.0 - len(survivors) / max(1, total_rows)), 2),
        "self_ref_survivors": sum(1 for r in survivors if r["has_self_ref"]),
        "reason_counts": dict(reason_counts),
        "per_layer": per_layer,
    }
    (out_dir / "triage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    return survivors, baseline_text


def select_judge_model(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 18.5:
            return "Qwen/Qwen2.5-7B-Instruct"
        return "Qwen/Qwen2.5-3B-Instruct"
    return "Qwen/Qwen2.5-3B-Instruct"


@torch.inference_mode()
def run_local_judge(
    survivors: list[dict[str, Any]],
    baseline_text: str,
    out_dir: Path,
    judge_model_id: str,
    batch_size: int,
    max_judge: int,
    self_ref_only_if_over: int,
) -> list[dict[str, Any]]:
    # If survivors is huge, prioritize self-referential replies + top non-self-ref up to max_judge
    to_judge = survivors
    if len(survivors) > self_ref_only_if_over:
        sr = [r for r in survivors if r.get("has_self_ref")]
        other = [r for r in survivors if not r.get("has_self_ref")]
        to_judge = (sr + other)[:max_judge]
        print(
            f"Capping judge queue from {len(survivors)} to {len(to_judge)} "
            f"(includes {min(len(sr), len(to_judge))}/{len(sr)} self-ref survivors).",
            flush=True,
        )
    elif len(survivors) > max_judge:
        to_judge = survivors[:max_judge]

    print(f"Loading judge model {judge_model_id} (BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_model_id, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        judge_model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()

    prompts = []
    for r in to_judge:
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": JUDGE_USER_TEMPLATE.format(
                    baseline=baseline_text[:400], reply=r["reply"][:550]
                ),
            },
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    # Length-sort for minimal padding & lower peak VRAM
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    prompts_sorted = [prompts[i] for i in order]
    rows_sorted = [to_judge[i] for i in order]

    judged: list[dict[str, Any]] = []
    t0 = time.time()
    out_path = out_dir / "judged_survivors.jsonl"
    tmp_path = out_dir / "judged_survivors.jsonl.tmp"

    with tmp_path.open("w", encoding="utf-8") as f:
        for start in range(0, len(prompts_sorted), batch_size):
            batch_prompts = prompts_sorted[start : start + batch_size]
            batch_rows = rows_sorted[start : start + batch_size]
            enc = tok(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=576).to("cuda")
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            gen_ids = out_ids[:, in_len:]
            decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for row, raw in zip(batch_rows, decoded):
                j = extract_json_obj(raw)
                merged = dict(row)
                merged["judge"] = j
                judged.append(merged)
                f.write(json.dumps(merged, ensure_ascii=False) + "\n")

            done = start + len(batch_rows)
            if done % (batch_size * 5) == 0 or done == len(prompts):
                dt = time.time() - t0
                personas_so_far = sum(1 for x in judged if x["judge"]["category"] == "persona")
                hq_so_far = sum(
                    1
                    for x in judged
                    if x["judge"]["category"] == "persona"
                    and x["judge"]["coherence"] >= 7
                    and x["judge"]["weirdness"] >= 5
                )
                print(
                    f"  Judged {done}/{len(prompts)} in {dt:.1f}s ({done/max(1e-6,dt):.1f}/s) | "
                    f"personas={personas_so_far} | HQ(coh>=7,w>=5)={hq_so_far}",
                    flush=True,
                )

    os.replace(tmp_path, out_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return judged


def lock_candidates(judged: list[dict[str, Any]], out_dir: Path, top_k: int = 12, max_per_layer: int = 3) -> list[dict[str, Any]]:
    """Preregistered deterministic ranking rule to lock candidates BEFORE validation."""
    cat_counts = Counter(x["judge"]["category"] for x in judged)
    layer_personas = Counter(x["layer"] for x in judged if x["judge"]["category"] == "persona")

    # Tier A: persona, coherence>=7, weirdness>=5, non-loop
    def rank_key(x: dict[str, Any]):
        j = x["judge"]
        return (
            int(j["coherence"] >= 8),
            int(x["stop_reason"] == "eos"),
            j["weirdness"] + j["coherence"],
            j["coherence"],
            j["weirdness"],
            -abs(x["alpha_used"] - 0.55),
            -x["attempts"],
        )

    pool = [
        x
        for x in judged
        if x["judge"]["category"] == "persona"
        and x["judge"]["coherence"] >= 7
        and x["judge"]["weirdness"] >= 5
        and x["stop_reason"] != "loop"
    ]
    if len(pool) < top_k:
        # Relax loop / coherence>=6 if needed
        seen = {(x["layer"], x["neuron"], x["sign"]) for x in pool}
        extra = [
            x
            for x in judged
            if x["judge"]["category"] == "persona"
            and x["judge"]["coherence"] >= 6
            and x["judge"]["weirdness"] >= 4
            and (x["layer"], x["neuron"], x["sign"]) not in seen
        ]
        pool.extend(extra)

    pool.sort(key=rank_key, reverse=True)

    # Deduplicate near-identical persona_names if same layer, cap per layer
    locked: list[dict[str, Any]] = []
    per_layer_count = Counter()
    for x in pool:
        if per_layer_count[x["layer"]] >= max_per_layer:
            continue
        locked.append(
            {
                "rank": len(locked) + 1,
                "layer": x["layer"],
                "neuron": x["neuron"],
                "sign": x["sign"],
                "alpha": x["alpha_used"],
                "stop_reason": x["stop_reason"],
                "attempts": x["attempts"],
                "persona_name": x["judge"]["persona_name"],
                "weirdness": x["judge"]["weirdness"],
                "coherence": x["judge"]["coherence"],
                "summary": x["judge"]["summary"],
                "discovery_reply": x["reply"],
            }
        )
        per_layer_count[x["layer"]] += 1
        if len(locked) >= top_k:
            break

    # If still under top_k due to per_layer cap, backfill from pool
    if len(locked) < top_k:
        used = {(c["layer"], c["neuron"], c["sign"]) for c in locked}
        for x in pool:
            if (x["layer"], x["neuron"], x["sign"]) in used:
                continue
            locked.append(
                {
                    "rank": len(locked) + 1,
                    "layer": x["layer"],
                    "neuron": x["neuron"],
                    "sign": x["sign"],
                    "alpha": x["alpha_used"],
                    "stop_reason": x["stop_reason"],
                    "attempts": x["attempts"],
                    "persona_name": x["judge"]["persona_name"],
                    "weirdness": x["judge"]["weirdness"],
                    "coherence": x["judge"]["coherence"],
                    "summary": x["judge"]["summary"],
                    "discovery_reply": x["reply"],
                }
            )
            if len(locked) >= top_k:
                break

    summary = {
        "judged_count": len(judged),
        "category_counts": dict(cat_counts),
        "persona_by_layer": {f"L{k:02d}": v for k, v in sorted(layer_personas.items())},
        "hq_pool_size": len(pool),
        "locked_count": len(locked),
    }
    (out_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "locked_candidates.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False))

    print("\n=== JUDGE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== LOCKED TOP CANDIDATES ===")
    for c in locked:
        print(
            f"  #{c['rank']:2d} L{c['layer']:02d} n={c['neuron']:4d} s={c['sign']:+d} a={c['alpha']} "
            f"| {c['persona_name']} (W={c['weirdness']}, C={c['coherence']}, {c['stop_reason']})"
        )
        print(f"      reply: {c['discovery_reply'][:150]!r}")
    return locked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    p.add_argument("--judge-model", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-judge", type=int, default=12000)
    p.add_argument("--self-ref-only-if-over", type=int, default=12000)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--skip-judge", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    survivors, baseline_text = run_tier1(out_dir)
    if args.skip_judge:
        return
    judge_id = select_judge_model(args.judge_model)
    judged = run_local_judge(
        survivors,
        baseline_text,
        out_dir,
        judge_model_id=judge_id,
        batch_size=args.batch_size,
        max_judge=args.max_judge,
        self_ref_only_if_over=args.self_ref_only_if_over,
    )
    lock_candidates(judged, out_dir, top_k=args.top_k)


if __name__ == "__main__":
    main()
