#!/usr/bin/env python3
"""Resume any partially judged .jsonl.tmp using Qwen2.5-3B-Instruct at safe batch_size=64."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from triage_and_judge import JUDGE_SYSTEM, JUDGE_USER_TEMPLATE, extract_json_obj, lock_candidates


def resume_dir(out_dir: Path, model, tok, batch_size: int = 64, max_judge: int = 12000) -> list[dict[str, Any]]:
    final_p = out_dir / "judged_survivors.jsonl"
    tmp_p = out_dir / "judged_survivors.jsonl.tmp"
    base_text = json.loads((out_dir / "baseline.json").read_text())["baseline_reply"]

    all_surv = [json.loads(l) for l in (out_dir / "triage_survivors.jsonl").open(encoding="utf-8")]
    target = all_surv[:max_judge]

    existing: dict[tuple[int, int, int], dict[str, Any]] = {}
    src = final_p if final_p.exists() else (tmp_p if tmp_p.exists() else None)
    if src is not None:
        with src.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    existing[(r["layer"], r["neuron"], r["sign"])] = r
                except Exception:
                    pass

    todo = [r for r in target if (r["layer"], r["neuron"], r["sign"]) not in existing]
    print(f"[{out_dir}] Existing={len(existing)}, Target={len(target)}, Remaining={len(todo)}", flush=True)

    if todo:
        prompts = []
        for r in todo:
            msgs = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        baseline=base_text[:400], reply=r["reply"][:550]
                    ),
                },
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        t0 = time.time()
        done = 0
        with torch.inference_mode():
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
                dec = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
                for i, raw in zip(idxs, dec):
                    row = dict(todo[i])
                    row["judge"] = extract_json_obj(raw)
                    existing[(row["layer"], row["neuron"], row["sign"])] = row
                done += len(idxs)
                if done % (batch_size * 5) == 0 or done == len(order):
                    dt = time.time() - t0
                    print(f"  [{out_dir}] Resumed {done}/{len(order)} in {dt:.1f}s ({done/max(1e-6,dt):.1f}/s)", flush=True)

    merged = [existing[(r["layer"], r["neuron"], r["sign"])] for r in target if (r["layer"], r["neuron"], r["sign"]) in existing]
    with tmp_p.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_p, final_p)
    lock_candidates(merged, out_dir, top_k=12)
    return merged


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    print(f"Loading {args.judge_model} (BF16) for safe resume...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.judge_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.judge_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()

    resume_dir(Path("results_a055"), model, tok, batch_size=args.batch_size, max_judge=12000)
    resume_dir(Path("results"), model, tok, batch_size=args.batch_size, max_judge=4600)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("RESUME_3B_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
