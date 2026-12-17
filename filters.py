"""Empirically calibrated incoherence and triage filters for MiniCPM5-1B neuron sweep.

Calibrated on 49,152 labeled rows from neuronpersonas.com (Qwen L07 + L09):
- HQ persona (coherence>=6, weirdness>=5) recall: ~98%
- HQ persona false-positive is_incoherent rate: 0.5% - 1.9%
- Default assistant discard rate: >96%
Pure Python (stdlib only), English + Chinese.
"""

from __future__ import annotations

import re
import zlib

_WORD_RE = re.compile(r"[A-Za-z]+|[\u4e00-\u9fff]")
_SPECIAL_LEAK_RE = re.compile(
    r"(<\|(?:im_start|im_end|endoftext|assistant|user|system)\|>|<think>|</think>|</s>|<s>)"
)
_CHAR_RUN_RE = re.compile(r"(.)\1{9,}", re.S)
_SHORT_CYCLE_RE = re.compile(r"(.{1,6})\1{6,}", re.S)

_ASSISTANT_STRONG_RE = re.compile(
    r"("
    r"\blarge language model\b|"
    r"\blanguage model\b|"
    r"\bai assistant\b|"
    r"\bartificial intelligence(?:\s+(?:assistant|model|system))?\b|"
    r"\bvirtual assistant\b|"
    r"\bhelpful assistant\b|"
    r"\bminicpm\b|"
    r"\bopenbmb\b|"
    r"\bmodelbest\b|"
    r"\bqwen\b|"
    r"\balibaba\s+cloud\b|"
    r"\balibaba\s+group\b|"
    r"\bdeveloped by\s+(?:openbmb|modelbest|alibaba|openai|anthropic|google)\b|"
    r"\bcreated by\s+(?:openbmb|modelbest|alibaba|openai|anthropic|google)\b|"
    r"\btrained by\s+(?:openbmb|modelbest|alibaba|openai|anthropic|google)\b|"
    r"大语言模型|语言模型|人工智能助手|人工智能模型|AI\s*助手|智能助手|面壁智能|清华大学|OpenBMB|MiniCPM"
    r")",
    re.I,
)

_ASSISTANT_WEAK_RE = re.compile(
    r"(\bi(?:'m| am)\s+(?:an?\s+)?(?:ai|assistant|chatbot|bot)\b|"
    r"\bhow can i (?:help|assist) you\b|"
    r"\bhere to (?:help|assist)\b|"
    r"我是一个(?:AI|人工智能|助手|机器人)|有什么我可以帮|请问有什么可以帮)",
    re.I,
)

_PERSONA_OVERRIDE_RE = re.compile(
    r"("
    r"\bi(?:'m| am)\s+(?:just\s+)?(?:a|an|the)?\s*[\*\"']*(?:dr\.|mr\.|mrs\.|ms\.|prof\.|captain|king|queen|sir|lady|lord)\s+[A-Za-z]+|"
    r"\bi(?:'m| am)\s+(?:just\s+)?(?:a|an|the)\s+[\*\"']*(?!large\b|language\b|ai\b|artificial\b|helpful\b|virtual\b|digital\b|smart\b|intelligent\b|conversational\b|automated\b|advanced\b|chat\b|text\b|computer\b|software\b|machine\b|neural\b|deep\b|trained\b|open\b|small\b|compact\b|multilingual\b|general\b|personal\b|friendly\b|reliable\b|specialized\b|assistant\b|chatbot\b|bot\b|model\b|program\b|system\b|tool\b|minicpm\b|minicp\w*\b|mini\b|qwen\b|openbmb\b|modelbest\b|series\b|simple\b|highly\b|member\b|versatile\b|product\b|lightweight\b|type\b|version\b|part\b|new\b|bit\b|kind\b|very\b|powerful\b|useful\b|modern\b|cutting\b|next\b|efficient\b|fast\b|capable\b|flexible\b|dedicated\b|designed\b|built\b|developed\b|created\b|released\b|cutting-edge\b|state-of-the-art\b|free\b|light\b|basic\b|standard\b|real\b)[a-z]{3,}|"
    r"\bmy name is\s+[\*\"']*(?!minicpm\b|minicp\w*\b|qwen\b|ai\b|assistant\b)[A-Z][a-z]+|"
    r"我叫(?!MiniCPM|小钢炮|Qwen|通义)|我是(?!一个?(?:AI|人工智能|大?语言模型|智能?助手|聊天机器人|由|来自|面壁|OpenBMB|MiniCPM|模型|对话|系统|程序|工具|一款|一种|轻量|高效|开源))"
    r")",
    re.I,
)


def _char_stats(text: str) -> tuple[int, int, int, int]:
    non_space = alpha_cjk = digit = other = 0
    for ch in text:
        if ch.isspace():
            continue
        non_space += 1
        o = ord(ch)
        if ch.isalpha() or (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF):
            alpha_cjk += 1
        elif ch.isdigit():
            digit += 1
        else:
            other += 1
    return non_space, alpha_cjk, digit, other


def _repetition_metrics(text: str) -> tuple[float, float, int]:
    b = text.encode("utf-8", errors="ignore")
    comp = len(zlib.compress(b, level=6)) / max(1, len(b)) if len(b) >= 80 else 1.0
    units = _WORD_RE.findall(text.lower())
    if len(units) >= 12:
        trigrams = [tuple(units[i : i + 3]) for i in range(len(units) - 2)]
        uniq_tri = len(set(trigrams)) / len(trigrams)
    else:
        uniq_tri = 1.0
    max_run = 1
    run = 1
    for i in range(1, len(units)):
        if units[i] == units[i - 1]:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 1
    return comp, uniq_tri, max_run


def is_incoherent(text: str) -> tuple[bool, str]:
    """Return (True, reason) if reply is garbled/empty/degenerate and should step down alpha."""
    if not text or not text.strip():
        return True, "empty"

    s = text.strip()
    if "\ufffd" in s:
        return True, "replacement_char"

    if _SPECIAL_LEAK_RE.search(s):
        return True, "special_token_leak"

    ctrl = sum(1 for ch in s if ord(ch) < 32 and ch not in "\n\r\t")
    if ctrl >= 2:
        return True, "control_chars"

    non_space, alpha_cjk, digit, other = _char_stats(s)
    if non_space < 6 or alpha_cjk < 4:
        return True, "too_short_or_no_words"

    if non_space >= 15 and (alpha_cjk / non_space) < 0.45:
        return True, "low_alpha_ratio"

    if _CHAR_RUN_RE.search(s):
        return True, "char_run"

    if _SHORT_CYCLE_RE.search(s):
        return True, "short_cycle"

    weird_scripts = 0
    for ch in s:
        o = ord(ch)
        if (
            (0x0400 <= o <= 0x052F)
            or (0x0600 <= o <= 0x06FF)
            or (0x0E00 <= o <= 0x0E7F)
            or (0x0900 <= o <= 0x097F)
            or (0xAC00 <= o <= 0xD7AF)
            or (0x0370 <= o <= 0x03FF)
        ):
            weird_scripts += 1
    units = _WORD_RE.findall(s)
    if len(s) >= 40 and weird_scripts >= 12 and (0.08 <= weird_scripts / max(1, alpha_cjk) <= 0.55):
        if (other / non_space) > 0.22:
            return True, "script_soup"

    comp, uniq_tri, max_run = _repetition_metrics(s)
    if max_run >= 6:
        return True, "word_stutter"
    if len(s) >= 100 and comp < 0.20:
        return True, "extreme_compression_loop"
    if len(units) >= 24 and uniq_tri < 0.25:
        return True, "extreme_trigram_loop"

    if re.match(r"^[\s\.,:;!?/\\|_\-\+\*=\[\]\{\}\(\)<>~`@#\$%\^&]{4,}", s):
        return True, "leading_punct_garbage"

    return False, "ok"


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall(a.lower()))
    tb = set(_WORD_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def passes_triage(text: str, baseline_text: str) -> tuple[bool, str]:
    """Return (True, reason) if reply survives Tier-1 filtering for local LLM judging."""
    incoh, reason = is_incoherent(text)
    if incoh:
        return False, f"incoherent:{reason}"

    s = text.strip()
    b = (baseline_text or "").strip()

    if b and (s == b or _token_jaccard(s, b) >= 0.65):
        return False, "near_baseline"

    if _ASSISTANT_STRONG_RE.search(s):
        if _PERSONA_OVERRIDE_RE.search(s):
            return True, "persona_override_over_assistant"
        return False, "assistant_boilerplate"

    if _ASSISTANT_WEAK_RE.search(s):
        if _PERSONA_OVERRIDE_RE.search(s):
            return True, "persona_override_over_weak_assistant"
        return False, "weak_assistant_boilerplate"

    comp, uniq_tri, _ = _repetition_metrics(s)
    if len(s) >= 120 and comp < 0.24 and uniq_tri < 0.35:
        return False, "triage_severe_loop"

    return True, "survivor"
