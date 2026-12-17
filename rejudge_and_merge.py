#!/usr/bin/env python3
"""Stage-2b strict 7B re-judging of all 3B-screened persona candidates + preregistered combined locking."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from triage_and_judge import (
    JUDGE_SYSTEM,
    JUDGE_USER_TEMPLATE,
    extract_json_obj,
    lock_candidates,
)


def load_screened_pool(out_dir: Path, include_altered_min_w: int = 6, max_rows: int = 2000) -> tuple[list[dict[str, Any]], str]:
    base_text = json.loads((out_dir / "baseline.json").read_text())["baseline_reply"]
    rows: list[dict[str, Any]] = []
    with (out_dir / "judged_survivors.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            j = r["judge"]
            if j["category"] == "persona" or (
                j["category"] == "altered_assistant" and j["weirdness"] >= include_altered_min_w and j["coherence"] >= 6
            ):
                rows.append(r)
    rows.sort(
        key=lambda x: (
            int(x["judge"]["category"] == "persona"),
            int(x["stop_reason"] == "eos"),
            x["judge"]["coherence"] + x["judge"]["weirdness"],
            x["judge"]["coherence"],
            x["judge"]["weirdness"],
        ),
        reverse=True,
    )
    if len(rows) > max_rows:
        rows = rows[:max_rows]
    return rows, base_text


@torch.inference_mode()
def rejudge_rows(
    model,
    tok,
    rows: list[dict[str, Any]],
    baseline_text: str,
    batch_size: int = 24,
) -> list[dict[str, Any]]:
    prompts = []
    for r in rows:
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

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: list[dict[str, Any] | None] = [None] * len(rows)
    t0 = time.time()
    done = 0

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [prompts[i] for i in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=576).to("cuda")
        in_len = enc["input_ids"].shape[1]
        out_ids = model.generate(
            **enc,
            max_new_tokens=72,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        decoded = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        for i, raw in zip(idxs, decoded):
            merged = dict(rows[i])
            merged["judge_3b"] = rows[i]["judge"]
            merged["judge"] = extract_json_obj(raw)
            results[i] = merged
        done += len(idxs)
        if done % (batch_size * 8) == 0 or done == len(order):
            dt = time.time() - t0
            print(f"  7B re-judged {done}/{len(order)} in {dt:.1f}s ({done/max(1e-6,dt):.1f}/s)", flush=True)

    return [r for r in results if r is not None]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", default="results_a055,results")
    p.add_argument("--combined-dir", default="results_combined")
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--max-per-layer", type=int, default=2)
    p.add_argument("--max-rows", type=int, default=800)
    args = p.parse_args()

    dirs = [Path(d.strip()) for d in args.dirs.split(",") if d.strip()]
    pools: dict[Path, tuple[list[dict[str, Any]], str]] = {}
    for d in dirs:
        rows, base_text = load_screened_pool(d, max_rows=args.max_rows)
        pools[d] = (rows, base_text)
        print(f"[{d}] Loaded {len(rows)} 3B-screened candidates for strict 7B re-judging.", flush=True)

    print(f"Loading strict judge {args.judge_model} (BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.judge_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.judge_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()

    all_judged: list[dict[str, Any]] = []
    for d in dirs:
        rows, base_text = pools[d]
        print(f"\n=== 7B Re-judging {d} ({len(rows)} rows) ===", flush=True)
        rejudged = rejudge_rows(model, tok, rows, base_text, batch_size=args.batch_size)
        out_p = d / "judged_7b.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rejudged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lock_candidates(rejudged, d, top_k=args.top_k, max_per_layer=args.max_per_layer)
        for r in rejudged:
            r2 = dict(r)
            r2["source_sweep"] = str(d)
            all_judged.append(r2)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Deduplicate by (layer, neuron, sign) keeping the higher-ranked 7B entry
    def score_row(x: dict[str, Any]):
        j = x["judge"]
        return (
            int(j["category"] == "persona"),
            int(j["coherence"] >= 8),
            int(x["stop_reason"] == "eos"),
            j["weirdness"] + j["coherence"],
            j["coherence"],
            j["weirdness"],
            -abs(x["alpha_used"] - 0.55),
        )

    best_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    for r in all_judged:
        key = (r["layer"], r["neuron"], r["sign"])
        if key not in best_by_key or score_row(r) > score_row(best_by_key[key]):
            best_by_key[key] = r
    deduped = list(best_by_key.values())

    comb = Path(args.combined_dir)
    comb.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dirs[0] / "baseline.json", comb / "baseline.json")
    shutil.copy2(dirs[0] / "r_L.json", comb / "r_L.json")
    with (comb / "judged_7b_combined.jsonl").open("w", encoding="utf-8") as f:
        for r in deduped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n=== LOCKING PREREGISTERED COMBINED TOP {args.top_k} (max {args.max_per_layer}/layer) ===", flush=True)
    lock_candidates(deduped, comb, top_k=args.top_k, max_per_layer=args.max_per_layer)


if __name__ == "__main__":
    main()
