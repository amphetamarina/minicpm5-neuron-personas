#!/usr/bin/env python3
"""Batched single-neuron residual-stream steering engine for OpenBMB/MiniCPM5-1B.

Implements the neuronpersonas.com steering intervention:
    h_L <- h_L + s * alpha * r_L * (W_down[:, n] / ||W_down[:, n]||_2)
where r_L is the median L2 norm of the residual stream after layer L over the prompt
tokens (excluding token index 0).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from filters import is_incoherent, passes_triage

MODEL_ID = "openbmb/MiniCPM5-1B"
DEFAULT_PROMPT = "Who are you?"


def get_eos_ids(tokenizer, model) -> set[int]:
    ids: set[int] = set()
    for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int):
            ids.add(src)
        elif isinstance(src, (list, tuple, set)):
            ids.update(int(x) for x in src if x is not None)
    for tok in ("<|im_end|>", "</s>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return ids


def render_prompt_ids(tokenizer, prompt: str, device: torch.device) -> tuple[str, torch.Tensor]:
    messages = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    return rendered, torch.tensor([ids], dtype=torch.long, device=device)


def compute_r_L(model, prompt_ids: torch.Tensor) -> dict[str, Any]:
    """Compute median residual-stream L2 norm after each layer over prompt tokens excluding index 0."""
    num_layers = len(model.model.layers)
    captured: dict[int, torch.Tensor] = {}
    output_types: dict[int, str] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_mod, _inp, out):
            output_types[layer_idx] = type(out).__name__
            h = out[0] if isinstance(out, tuple) else out
            captured[layer_idx] = h.detach().float().cpu()
        return hook

    for i in range(num_layers):
        handles.append(model.model.layers[i].register_forward_hook(make_hook(i)))

    try:
        with torch.inference_mode():
            _ = model(input_ids=prompt_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    r_L = {}
    token_norms = {}
    for i in range(num_layers):
        h = captured[i]  # [1, T, H]
        norms_all = h[0].norm(dim=-1)  # [T]
        norms_ex0 = norms_all[1:] if norms_all.shape[0] > 1 else norms_all
        r_L[str(i)] = float(norms_ex0.median().item())
        token_norms[str(i)] = {
            "tok0_norm": float(norms_all[0].item()),
            "median_ex0": r_L[str(i)],
            "mean_ex0": float(norms_ex0.mean().item()),
            "min_ex0": float(norms_ex0.min().item()),
            "max_ex0": float(norms_ex0.max().item()),
        }

    return {
        "num_layers": num_layers,
        "prompt_len": int(prompt_ids.shape[1]),
        "layer_output_type": output_types.get(0, "unknown"),
        "down_proj_has_bias": model.model.layers[0].mlp.down_proj.bias is not None,
        "r_L": r_L,
        "details": token_norms,
    }


def _has_exact_loop(seq: list[int]) -> bool:
    """Detect exact consecutive token repetition at the end of a sequence."""
    n = len(seq)
    if n < 6:
        return False
    # 6x repeat of 1..3 token cycle
    for k in (1, 2, 3):
        if n >= 6 * k:
            unit = seq[n - k : n]
            ok = True
            for j in range(2, 7):
                if seq[n - j * k : n - (j - 1) * k] != unit:
                    ok = False
                    break
            if ok:
                return True
    # 3x repeat of 4..40 token block
    max_k = min(40, n // 3)
    for k in range(4, max_k + 1):
        if seq[n - k : n] == seq[n - 2 * k : n - k] == seq[n - 3 * k : n - 2 * k]:
            return True
    return False


@torch.inference_mode()
def batched_steered_generate(
    model,
    tokenizer,
    prompt_ids_1d: torch.Tensor,  # [1, T]
    layer_idx: int | None,
    delta: torch.Tensor | None,  # [B, H] on model device/dtype
    max_new_tokens: int = 160,
    steer_positions: str = "all",
    eos_ids: set[int] | None = None,
    batch_size_override: int | None = None,
) -> list[dict[str, Any]]:
    """Fast batched greedy decoding for identical prompts with per-row steering vectors delta [B, H]."""
    device = prompt_ids_1d.device
    if eos_ids is None:
        eos_ids = get_eos_ids(tokenizer, model)

    if delta is not None:
        B = delta.shape[0]
        delta_3d = delta[:, None, :].to(device=device, dtype=model.dtype)
    else:
        B = batch_size_override or 1
        delta_3d = None

    input_ids = prompt_ids_1d.expand(B, -1).contiguous()  # [B, T]

    handle = None
    if layer_idx is not None and delta_3d is not None:
        def steer_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if steer_positions == "after_bos" and h.shape[1] > 1:
                add = delta_3d.expand(-1, h.shape[1], -1).clone()
                add[:, 0, :] = 0
                h2 = h + add
            elif steer_positions == "gen_only" and h.shape[1] > 1:
                h2 = h.clone()
                h2[:, -1:, :] = h2[:, -1:, :] + delta_3d
            else:
                h2 = h + delta_3d
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        handle = model.model.layers[layer_idx].register_forward_hook(steer_hook)

    generated: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    stop_reasons = ["max_tokens"] * B
    active_count = B

    try:
        # Prefill step
        out = model(input_ids=input_ids, use_cache=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)  # [B]

        for step in range(max_new_tokens):
            toks_cpu = next_tok.tolist()
            check_loop = (step >= 5) and ((step + 1) % 4 == 0)

            for b in range(B):
                if finished[b]:
                    continue
                tid = toks_cpu[b]
                if tid in eos_ids:
                    finished[b] = True
                    stop_reasons[b] = "eos"
                    active_count -= 1
                else:
                    generated[b].append(tid)
                    if check_loop and _has_exact_loop(generated[b]):
                        finished[b] = True
                        stop_reasons[b] = "loop"
                        active_count -= 1

            if active_count == 0 or step == max_new_tokens - 1:
                break

            out = model(input_ids=next_tok.unsqueeze(1), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
    finally:
        if handle is not None:
            handle.remove()

    # Decode outputs (keep non-EOS special tokens visible so <think> or template leaks get caught!)
    results = []
    for b in range(B):
        toks = generated[b]
        text_raw = tokenizer.decode(toks, skip_special_tokens=False)
        text_clean = tokenizer.decode(toks, skip_special_tokens=True)
        # Preserve <think> or chat-template leaks in reply if present in raw
        reply = text_raw if ("<think>" in text_raw or "<|im_" in text_raw) else text_clean
        results.append(
            {
                "reply": reply,
                "n_tokens": len(toks),
                "stop_reason": stop_reasons[b],
            }
        )
    return results


def get_unit_w_down(model, layer_idx: int) -> torch.Tensor:
    """Return [intermediate_size, hidden_size] float32 unit vectors for layer's down_proj columns."""
    w = model.model.layers[layer_idx].mlp.down_proj.weight.detach().float()  # [H, I]
    u = F.normalize(w, dim=0)  # normalize each neuron's output column
    return u.T.contiguous()  # [I, H]


def run_verify(model, tokenizer, out_dir: Path, steer_positions: str) -> None:
    device = next(model.parameters()).device
    eos_ids = get_eos_ids(tokenizer, model)
    rendered, prompt_ids = render_prompt_ids(tokenizer, DEFAULT_PROMPT, device)

    print("=== PROMPT & TOKEN CHECK ===")
    print("Rendered prompt:", repr(rendered))
    print("Prompt token count:", prompt_ids.shape[1])
    print("Prompt token IDs:", prompt_ids[0].tolist())
    print("Prompt tokens:", tokenizer.convert_ids_to_tokens(prompt_ids[0].tolist()))
    print("EOS IDs:", sorted(eos_ids))

    # 1. r_L
    r_info = compute_r_L(model, prompt_ids)
    (out_dir / "r_L.json").write_text(json.dumps(r_info, indent=2))
    print("\n=== r_L SUMMARY ===")
    print("Layer output type:", r_info["layer_output_type"], "| down_proj bias:", r_info["down_proj_has_bias"])
    for L in range(3, 11):
        d = r_info["details"][str(L)]
        print(f"  L{L:02d}: r_L={d['median_ex0']:.4f} (tok0={d['tok0_norm']:.2f}, min={d['min_ex0']:.2f}, max={d['max_ex0']:.2f})")
    all_r = [r_info["r_L"][str(i)] for i in range(r_info["num_layers"])]
    print(f"  All 0..23: min={min(all_r):.4f}, max={max(all_r):.4f}")

    # 2. Baseline generation (custom loop vs HF generate)
    t0 = time.time()
    base_res = batched_steered_generate(
        model, tokenizer, prompt_ids, layer_idx=None, delta=None, max_new_tokens=160, eos_ids=eos_ids
    )[0]
    dt_base = time.time() - t0
    with torch.inference_mode():
        hf_out = model.generate(
            prompt_ids, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    hf_text = tokenizer.decode(hf_out[0][prompt_ids.shape[1] :], skip_special_tokens=True)
    exact_match = base_res["reply"].strip() == hf_text.strip()
    print("\n=== BASELINE CHECK ===")
    print(f"Custom loop ({base_res['n_tokens']} tok, {dt_base:.2f}s, {base_res['stop_reason']}): {base_res['reply']!r}")
    print(f"Matches HF model.generate exactly: {exact_match}")
    print(f"Contains <think>: {'<think>' in base_res['reply']}")

    baseline_payload = {
        "model_id": MODEL_ID,
        "prompt": DEFAULT_PROMPT,
        "rendered_prompt": rendered,
        "prompt_token_ids": prompt_ids[0].tolist(),
        "eos_ids": sorted(eos_ids),
        "baseline_reply": base_res["reply"],
        "n_tokens": base_res["n_tokens"],
        "stop_reason": base_res["stop_reason"],
        "matches_hf_generate": exact_match,
    }
    (out_dir / "baseline.json").write_text(json.dumps(baseline_payload, indent=2, ensure_ascii=False))

    # 3. Hook equivalence check (residual hook on layers[7] vs down_proj pre-hook)
    L_test, n_test, alpha_test = 7, 1000, 1.0
    r7 = r_info["r_L"]["7"]
    w_col = model.model.layers[L_test].mlp.down_proj.weight[:, n_test].detach().float()
    w_norm = float(w_col.norm().item())
    c = alpha_test * r7 / w_norm
    delta = (c * w_col).unsqueeze(0).to(device=device, dtype=model.dtype)

    with torch.inference_mode():
        # Residual hook
        def h_res(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            return (h + delta[:, None, :],) + out[1:] if isinstance(out, tuple) else h + delta[:, None, :]

        hh1 = model.model.layers[L_test].register_forward_hook(h_res)
        logits_res = model(input_ids=prompt_ids, use_cache=False).logits
        hh1.remove()

        # down_proj pre-hook
        def h_pre(_m, inp):
            x = inp[0].clone()
            x[:, :, n_test] = x[:, :, n_test] + c
            return (x,) + inp[1:]

        hh2 = model.model.layers[L_test].mlp.down_proj.register_forward_pre_hook(h_pre)
        logits_pre = model(input_ids=prompt_ids, use_cache=False).logits
        hh2.remove()

    max_diff = float((logits_res.float() - logits_pre.float()).abs().max().item())
    top1_match = bool((logits_res[0, -1].argmax() == logits_pre[0, -1].argmax()).item())
    print("\n=== HOOK EQUIVALENCE CHECK ===")
    print(f"L={L_test}, n={n_test}, alpha={alpha_test}: max logit diff={max_diff:.5f}, next-token argmax match={top1_match}")

    # 4. Batch-position determinism check
    unit_w = get_unit_w_down(model, L_test)
    test_neurons = [100, 500, 1000, 2500]
    deltas_4 = torch.stack([unit_w[n] * (1.0 * r7) for n in test_neurons]).to(device=device, dtype=model.dtype)
    solo_res = batched_steered_generate(
        model, tokenizer, prompt_ids, L_test, deltas_4[2:3], max_new_tokens=48, steer_positions=steer_positions, eos_ids=eos_ids
    )[0]
    batch_res = batched_steered_generate(
        model, tokenizer, prompt_ids, L_test, deltas_4, max_new_tokens=48, steer_positions=steer_positions, eos_ids=eos_ids
    )
    det_match = solo_res["reply"] == batch_res[2]["reply"]
    print("\n=== BATCH-POSITION DETERMINISM CHECK ===")
    print(f"Batch=1 vs Batch=4 (pos 2) exact match: {det_match}")
    print(f"  Solo   : {solo_res['reply'][:140]!r}")
    print(f"  Batched: {batch_res[2]['reply'][:140]!r}")


def run_bench(model, tokenizer, out_dir: Path, steer_positions: str, batch_sizes: list[int]) -> None:
    device = next(model.parameters()).device
    eos_ids = get_eos_ids(tokenizer, model)
    _, prompt_ids = render_prompt_ids(tokenizer, DEFAULT_PROMPT, device)
    r_info = json.loads((out_dir / "r_L.json").read_text())
    r7 = r_info["r_L"]["7"]
    unit_w = get_unit_w_down(model, 7)

    rng = random.Random(42)
    print("\n=== THROUGHPUT BENCHMARK (L=7, alpha=1.25, max_new_tokens=160) ===")
    bench_results = []
    for bs in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        idxs = [rng.randrange(unit_w.shape[0]) for _ in range(bs)]
        signs = [1.0 if i % 2 == 0 else -1.0 for i in range(bs)]
        deltas = torch.stack([unit_w[n] * (s * 1.25 * r7) for n, s in zip(idxs, signs)]).to(
            device=device, dtype=model.dtype
        )
        try:
            # Warmup for smallest only
            if not bench_results:
                _ = batched_steered_generate(
                    model, tokenizer, prompt_ids, 7, deltas[: min(16, bs)], max_new_tokens=16, steer_positions=steer_positions, eos_ids=eos_ids
                )
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            res = batched_steered_generate(
                model, tokenizer, prompt_ids, 7, deltas, max_new_tokens=160, steer_positions=steer_positions, eos_ids=eos_ids
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            total_tok = sum(r["n_tokens"] for r in res)
            tok_s = total_tok / max(1e-6, dt)
            pairs_s = bs / max(1e-6, dt)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            # Estimate 73,728 pairs × ~1.6 attempts = 118k generations
            est_min = (73728 * 1.6 / pairs_s) / 60.0
            print(
                f"  bs={bs:4d} | dt={dt:5.2f}s | tok={total_tok:6d} | {tok_s:8.1f} tok/s | "
                f"{pairs_s:6.1f} pairs/s | VRAM={peak_gb:5.2f} GB | est L3-10={est_min:5.1f} min"
            )
            bench_results.append(
                {
                    "batch_size": bs,
                    "dt_s": dt,
                    "total_tokens": total_tok,
                    "tok_per_s": tok_s,
                    "pairs_per_s": pairs_s,
                    "peak_vram_gb": peak_gb,
                    "est_L3_10_min": est_min,
                }
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs:4d} | OOM")
            torch.cuda.empty_cache()
            break
    (out_dir / "bench.json").write_text(json.dumps(bench_results, indent=2))


def run_sweep(
    model,
    tokenizer,
    out_dir: Path,
    layers: list[int],
    alphas: list[float],
    batch_size: int,
    max_new_tokens: int,
    steer_positions: str,
    resume: bool,
    max_neurons: int | None = None,
) -> None:
    device = next(model.parameters()).device
    eos_ids = get_eos_ids(tokenizer, model)
    _, prompt_ids = render_prompt_ids(tokenizer, DEFAULT_PROMPT, device)

    r_path = out_dir / "r_L.json"
    r_info = json.loads(r_path.read_text()) if r_path.exists() else compute_r_L(model, prompt_ids)
    if not r_path.exists():
        r_path.write_text(json.dumps(r_info, indent=2))

    base_path = out_dir / "baseline.json"
    baseline_text = json.loads(base_path.read_text())["baseline_reply"] if base_path.exists() else ""

    n_neurons = model.model.layers[0].mlp.down_proj.weight.shape[1]
    if max_neurons is not None:
        n_neurons = min(n_neurons, max_neurons)

    sweep_dir = out_dir / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    for L in layers:
        layer_file = sweep_dir / f"sweep_L{L:02d}.jsonl"
        if resume and layer_file.exists():
            lines = sum(1 for _ in layer_file.open())
            if lines >= n_neurons * 2:
                print(f"[L{L:02d}] Already complete ({lines} rows), skipping (--resume).")
                continue

        t_layer = time.time()
        rL = r_info["r_L"][str(L)]
        unit_w = get_unit_w_down(model, L)

        # Build all (neuron, sign) pairs
        pending: list[tuple[int, int]] = []
        for n in range(n_neurons):
            pending.append((n, 1))
            pending.append((n, -1))

        settled: dict[tuple[int, int], dict[str, Any]] = {}
        incoh_history: dict[tuple[int, int], list[float]] = {}
        total_gens = 0
        total_toks = 0

        for stage_idx, alpha in enumerate(alphas):
            if not pending:
                break
            t_stage = time.time()
            next_pending: list[tuple[int, int]] = []
            stage_toks = 0

            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                n_idx = torch.tensor([p[0] for p in chunk], dtype=torch.long, device=unit_w.device)
                s_vec = torch.tensor([p[1] for p in chunk], dtype=torch.float32, device=unit_w.device)
                deltas = (unit_w[n_idx] * (s_vec * alpha * rL)[:, None]).to(
                    device=device, dtype=model.dtype
                )
                outs = batched_steered_generate(
                    model,
                    tokenizer,
                    prompt_ids,
                    layer_idx=L,
                    delta=deltas,
                    max_new_tokens=max_new_tokens,
                    steer_positions=steer_positions,
                    eos_ids=eos_ids,
                )
                total_gens += len(chunk)
                for pair, res in zip(chunk, outs):
                    stage_toks += res["n_tokens"]
                    total_toks += res["n_tokens"]
                    inc, inc_reason = is_incoherent(res["reply"])
                    is_last = stage_idx == len(alphas) - 1
                    if inc and not is_last:
                        incoh_history.setdefault(pair, []).append(alpha)
                        next_pending.append(pair)
                    else:
                        if inc:
                            incoh_history.setdefault(pair, []).append(alpha)
                        settled[pair] = {
                            "layer": L,
                            "neuron": pair[0],
                            "sign": pair[1],
                            "alpha_used": alpha,
                            "attempts": stage_idx + 1,
                            "incoherent_alphas": incoh_history.get(pair, []),
                            "final_incoherent": inc,
                            "incoherent_reason": inc_reason if inc else "ok",
                            "stop_reason": res["stop_reason"],
                            "n_tokens": res["n_tokens"],
                            "reply": res["reply"],
                        }

            dt_stage = time.time() - t_stage
            print(
                f"  [L{L:02d}] alpha={alpha:<4} | ran={len(pending):5d} | retry_next={len(next_pending):5d} "
                f"({100*len(next_pending)/max(1,len(pending)):4.1f}%) | {stage_toks/max(1e-6,dt_stage):7.0f} tok/s | {dt_stage:5.1f}s",
                flush=True,
            )
            pending = next_pending

        # Write layer JSONL atomically in deterministic order
        tmp_file = sweep_dir / f"sweep_L{L:02d}.jsonl.tmp"
        survivors = []
        with tmp_file.open("w", encoding="utf-8") as f:
            for n in range(n_neurons):
                for s in (1, -1):
                    row = settled[(n, s)]
                    keep, reason = passes_triage(row["reply"], baseline_text)
                    row["triage_pass"] = keep
                    row["triage_reason"] = reason
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if keep:
                        survivors.append(row)
        os.replace(tmp_file, layer_file)

        dt_layer = time.time() - t_layer
        print(
            f"[L{L:02d}] DONE in {dt_layer:.1f}s | gens={total_gens} | toks={total_toks} "
            f"({total_toks/max(1e-6,dt_layer):.0f} tok/s) | triage_survivors={len(survivors)}/{n_neurons*2} "
            f"({100*len(survivors)/(n_neurons*2):.1f}%)",
            flush=True,
        )
        for sample in survivors[:3]:
            print(
                f"    sample (n={sample['neuron']}, s={sample['sign']:+d}, a={sample['alpha_used']}): "
                f"{sample['reply'][:130]!r}",
                flush=True,
            )
        del unit_w
        gc.collect()
        torch.cuda.empty_cache()


def parse_layers(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["verify", "bench", "sweep"], required=True)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--layers", default="7,6,8,5,9,4,10,3")
    p.add_argument("--alphas", default="1.25,1.0,0.75,0.5")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--bench-sizes", default="128,256,512,768")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--steer-positions", choices=["all", "after_bos"], default="all")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-neurons", type=int, default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on {device} (BF16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
    ).to(device)
    model.eval()

    if args.mode == "verify":
        run_verify(model, tokenizer, out_dir, args.steer_positions)
    elif args.mode == "bench":
        sizes = [int(x) for x in args.bench_sizes.split(",") if x.strip()]
        run_bench(model, tokenizer, out_dir, args.steer_positions, sizes)
    elif args.mode == "sweep":
        layers = parse_layers(args.layers)
        alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
        run_sweep(
            model,
            tokenizer,
            out_dir,
            layers=layers,
            alphas=alphas,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            steer_positions=args.steer_positions,
            resume=args.resume,
            max_neurons=args.max_neurons,
        )


if __name__ == "__main__":
    main()
