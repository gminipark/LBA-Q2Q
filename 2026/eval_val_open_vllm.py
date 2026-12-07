#!/usr/bin/env python3
"""Open-ended generation evaluation on DramaQA validation set (ori 60 + add 30 = 90).

No multiple-choice options are shown to the Agent.
- Agent: Qwen/Qwen3.8-27B via local vLLM OpenAI-compatible server (/v1/chat/completions)
- Multimodal Oracle: StartLux-Decision-v1.1-27B-Instant (decision-model) via /v1/chat/completions
  seeing the scene frames + ground-truth answer to answer binary Yes/No sub-questions.
- Evaluators:
  1. decision-model /v1/systemone (noul binary semantic accuracy + 0..4 rubric score)
  2. Qwen3.8-27B text-only cross-judge (binary semantic accuracy + 0..4 rubric score)
  3. Lexical metrics: ROUGE-L and Token F1
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from q2q.config import DEFAULT_DATASET_ROOT
from q2q.frames import representative_frames, resolve_image_root
from q2q.schemas import SceneRecord, episode_key_from_id
from q2q.validation import (
    json_objects_from_text,
    normalize_model_sub_question,
    parse_decision,
    validate_decision,
)


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    suffix = path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    return f"data:image/{mime};base64,{b64}"


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return text.strip()


def normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(pred: str, ref: str) -> float:
    p_toks = normalize_tokens(pred)
    r_toks = normalize_tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def rouge_l_f1(pred: str, ref: str) -> float:
    p_toks = normalize_tokens(pred)
    r_toks = normalize_tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = p_toks[i - 1]
        for j in range(1, n + 1):
            tmp = dp[j]
            if pi == r_toks[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2.0 * prec * rec / (prec + rec)


def call_qwen(
    qwen_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    enable_thinking: bool,
    max_tokens: int,
    temperature: float = 0.0,
) -> tuple[str, dict[str, int]]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0:
        payload["top_p"] = 0.95
    resp = http_post_json(f"{qwen_url}/v1/chat/completions", payload)
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    finish_reason = resp["choices"][0].get("finish_reason")
    usage = resp.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))

    if enable_thinking and (finish_reason == "length" or (not content.strip() and reasoning.strip())):
        draft = (reasoning or content)[-2000:]
        followup = list(messages) + [
            {"role": "assistant", "content": draft},
            {
                "role": "user",
                "content": "Stop reasoning now and output ONLY the final valid JSON object required above.",
            },
        ]
        f_payload = {
            "model": model_name,
            "messages": followup,
            "max_tokens": 192,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        f_resp = http_post_json(f"{qwen_url}/v1/chat/completions", f_payload)
        f_content = f_resp["choices"][0]["message"].get("content") or ""
        f_usage = f_resp.get("usage") or {}
        pt += int(f_usage.get("prompt_tokens", 0))
        ct += int(f_usage.get("completion_tokens", 0))
        raw = f"{reasoning}\n</think>\n{f_content}"
        return raw, {"prompt_tokens": pt, "completion_tokens": ct}

    raw = f"{reasoning}\n</think>\n{content}" if (reasoning and "</think>" not in content) else content
    return raw, {"prompt_tokens": pt, "completion_tokens": ct}


def load_script_index(script_path: Path | None) -> dict[tuple[str, str], list[tuple[int, dict[str, Any]]]]:
    if script_path is None or not script_path.exists():
        return {}
    raw = json.loads(script_path.read_text(encoding="utf-8"))
    by_scene: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for key, entry in raw.items():
        parts = key.split("_")
        if len(parts) < 3:
            continue
        try:
            shot_num = int(parts[2])
        except ValueError:
            continue
        by_scene.setdefault((parts[0], parts[1]), []).append((shot_num, entry))
    for lst in by_scene.values():
        lst.sort(key=lambda x: x[0])
    return by_scene


def extract_subtitles_for_item(
    script_index: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]],
    vid: str,
    shot_contained: Any,
) -> tuple[str, int]:
    if not script_index:
        return "", 0
    parts = vid.split("_")
    if len(parts) < 3:
        return "", 0
    ep, sc = parts[0], parts[1]
    try:
        vid_shot = int(parts[2])
    except ValueError:
        vid_shot = 0
    candidates = script_index.get((ep, sc), [])
    if not candidates:
        return "", 0

    use_range = isinstance(shot_contained, list) and len(shot_contained) == 2
    lo = int(shot_contained[0]) if use_range else 0
    hi = int(shot_contained[1]) if use_range else 0

    subs: list[tuple[float, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for shot_num, entry in candidates:
        if use_range:
            if not (lo <= shot_num <= hi):
                continue
        elif vid_shot != 0 and shot_num != vid_shot:
            continue
        for sub in entry.get("contained_subs", []):
            st_raw = str(sub.get("st", ""))
            speaker = str(sub.get("speaker", "Unknown")).strip() or "Unknown"
            utter = str(sub.get("utter", "")).strip()
            if not utter:
                continue
            dedup_key = (st_raw, speaker, utter)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            try:
                st_f = float(st_raw)
            except ValueError:
                st_f = 0.0
            subs.append((st_f, speaker, utter))

    subs.sort(key=lambda x: x[0])
    lines = [f"{spk}: {utt}" for _, spk, utt in subs]
    return "\n".join(lines), len(lines)


def call_multimodal_oracle(
    d3_url: str,
    d3_model: str,
    original_question: str,
    ground_truth_answer: str,
    sub_question: str,
    image_data_urls: list[str],
    subtitle_text: str = "",
) -> tuple[str, dict[str, Any]]:
    img_parts = [{"type": "image_url", "image_url": {"url": u}} for u in image_data_urls]
    sub_block = f"Scene dialogue subtitles:\n{subtitle_text}\n\n" if subtitle_text else ""
    prompt = (
        "You are a truthful human oracle watching the DramaQA scene frames.\n"
        f"{sub_block}"
        f"Original question: {original_question}\n"
        f"Ground-truth answer: {ground_truth_answer}\n"
        "Using the scene frames, subtitles (if provided), and the ground-truth answer, answer the following "
        "binary yes/no sub-question with ONLY 'Yes' or 'No'.\n"
        f"Sub-question: {sub_question}"
    )
    payload: dict[str, Any] = {
        "model": d3_model,
        "messages": [{"role": "user", "content": img_parts + [{"type": "text", "text": prompt}]}],
        "max_tokens": 4,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = http_post_json(f"{d3_url}/v1/chat/completions", payload)
    raw_ans = (resp["choices"][0]["message"].get("content") or "").strip()
    low = raw_ans.lower()
    if low.startswith("yes"):
        decision = "Yes"
    elif low.startswith("no"):
        decision = "No"
    elif "yes" in low and "no" not in low:
        decision = "Yes"
    else:
        decision = "No"
    return decision, {"raw": raw_ans}


RUBRIC_CRITERIA = [
    "Completely wrong or contradicts the ground truth",
    "Mostly wrong with only tangential relation to the ground truth",
    "Partially correct (gets some detail right, misses the core reason or action)",
    "Mostly correct (captures the core answer with minor omission or imprecision)",
    "Fully accurate and semantically equivalent to the ground truth",
]


def judge_with_decision_model(
    d3_url: str,
    d3_model: str,
    question: str,
    ground_truth: str,
    prediction: str,
) -> dict[str, Any]:
    state = json.dumps(
        {
            "question": question,
            "ground_truth": ground_truth,
            "prediction": prediction,
        },
        ensure_ascii=False,
    )
    payload = {
        "model": d3_model,
        "state": state,
        "questions": {
            "correct": {
                "type": "noul",
                "instructions": (
                    "Does the prediction convey the same core meaning as the ground_truth answer "
                    "to the question? Ignore minor phrasing differences or missing character names "
                    "if those character names are not given in the question."
                ),
            },
            "rubric": {
                "type": "score",
                "instructions": (
                    "Rate how accurately the prediction answers the question compared to the "
                    "ground_truth. Ignore missing character names that are not mentioned in the "
                    "question if the described person, action, or reason matches."
                ),
                "criteria": RUBRIC_CRITERIA,
            },
        },
    }
    resp = http_post_json(f"{d3_url}/v1/systemone", payload)
    answers = resp.get("answers", {})
    c_obj = answers.get("correct", {})
    r_obj = answers.get("rubric", {})
    yes_prob = float(c_obj.get("noul", c_obj.get("probabilities", {}).get("yes", 0.0)))
    score = float(r_obj.get("score", 0.0))
    return {
        "correct": yes_prob >= 0.5,
        "yes_prob": round(yes_prob, 4),
        "score": round(score, 4),
    }


def judge_with_qwen(
    qwen_url: str,
    qwen_model: str,
    question: str,
    ground_truth: str,
    prediction: str,
) -> dict[str, Any]:
    prompt = (
        "You are a strict, fair DramaQA open-ended answer grader.\n"
        f"Question: {question}\n"
        f"Ground-truth answer: {ground_truth}\n"
        f"Predicted answer: {prediction}\n\n"
        "Grading rules:\n"
        "- Judge whether the predicted answer conveys the same core action, reason, or fact as the ground truth.\n"
        "- Ignore minor wording differences, tense differences, or missing character names if those names were not mentioned in the question.\n"
        "- Score from 0 to 4:\n"
        "  0 = Completely wrong or contradicts ground truth\n"
        "  1 = Mostly wrong with only tangential relation\n"
        "  2 = Partially correct (misses the core reason/action)\n"
        "  3 = Mostly correct (captures core answer with minor omission)\n"
        "  4 = Fully accurate and semantically equivalent\n"
        "- Set correct=true iff score >= 3.\n"
        'Output ONLY valid JSON: {"correct": true, "score": 4}'
    )
    raw, _ = call_qwen(
        qwen_url,
        qwen_model,
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        max_tokens=48,
        temperature=0.0,
    )
    visible = strip_thinking(raw)
    score = 0
    correct = False
    parsed = False
    for obj in reversed(json_objects_from_text(visible)):
        if "score" in obj or "correct" in obj:
            if "score" in obj:
                try:
                    score = max(0, min(4, int(round(float(obj["score"])))))
                except (TypeError, ValueError):
                    score = 0
            if "correct" in obj:
                correct = bool(obj["correct"])
            else:
                correct = score >= 3
            parsed = True
            break
    if not parsed:
        m = re.search(r'"score"\s*:\s*(\d)', visible)
        if m:
            score = max(0, min(4, int(m.group(1))))
            correct = score >= 3
    return {"correct": correct, "score": score, "raw": visible[:120]}


def parse_final_answer(text: str) -> str:
    visible = strip_thinking(text)
    for obj in reversed(json_objects_from_text(visible)):
        for key in ("final_answer", "answer"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    m = re.search(r'"final_answer"\s*:\s*"([^"]+)"', visible)
    if m:
        return m.group(1).strip()
    cleaned = visible.strip().strip("`").strip()
    return cleaned


def build_direct_open_prompt(question: str, subtitle_text: str = "") -> str:
    sub_block = f"Scene dialogue subtitles:\n{subtitle_text}\n\n" if subtitle_text else ""
    return (
        "You are answering a DramaQA question based on the provided scene frames"
        + (" and dialogue subtitles.\n" if subtitle_text else ".\n")
        + sub_block
        + f"Question: {question}\n\n"
        "Answer the question directly, accurately, and concisely in 1-2 English sentences "
        "based on what happens in the scene. Do not mention frame numbers.\n"
        'Output ONLY a JSON object like {"final_answer": "..."}.'
    )


def build_q2q_final_open_prompt(
    question: str, dialogue: list[dict[str, Any]], subtitle_text: str = ""
) -> str:
    sub_block = f"Scene dialogue subtitles:\n{subtitle_text}\n\n" if subtitle_text else ""
    qa_lines = "\n".join(
        f"  Q{i+1}: {turn['sub_question']} -> {turn['oracle_answer']}"
        for i, turn in enumerate(dialogue)
    )
    return (
        "You are answering a DramaQA question based on the provided scene frames, "
        + ("dialogue subtitles, " if subtitle_text else "")
        + "and verified user dialogue.\n"
        + sub_block
        + f"Question: {question}\n\n"
        "Verified user yes/no sub-question dialogue (treat every user answer as ground-truth fact):\n"
        f"{qa_lines}\n\n"
        "Synthesize the visual evidence"
        + (", subtitles," if subtitle_text else "")
        + " and verified user answers into a direct, accurate, concise "
        "final answer in 1-2 English sentences. Do not mention frame numbers or the dialogue itself.\n"
        'Output ONLY a JSON object like {"final_answer": "..."}.'
    )


Q2Q_SYSTEM_PROMPT = (
    "You are an interactive multimodal assistant for DramaQA.\n"
    "Before answering the user's original question, ask 1 to 3 helpful, strictly binary (Yes/No) "
    "sub-questions in ASCII English to clarify key facts about characters, actions, emotions, or reasons in the scene.\n"
    "Rules:\n"
    "- Each sub-question MUST start with an English binary auxiliary (Is/Are/Was/Were/Does/Do/Did/Can/Could/Has/Have/Had/Will/Would).\n"
    "- Keep each sub-question concise (<= 25 words) and do NOT repeat previous sub-questions.\n"
    "- Focus each sub-question on uncertain facts that will directly help you write an accurate final answer.\n"
    "- Return ONLY one JSON object:\n"
    '  - To ask a sub-question: {"done": false, "sub_question": "..."}\n'
    '  - When you have enough information: {"done": true, "final_answer": "..."}'
)


def eval_item(
    idx: int,
    item: dict[str, Any],
    is_ori: bool,
    mode: str,
    image_root: Path,
    qwen_url: str,
    qwen_model: str,
    d3_url: str,
    d3_model: str,
    max_images: int,
    min_subq: int,
    max_subq: int,
    max_tokens_think: int,
    subtitle_text: str = "",
    num_subtitles: int = 0,
) -> dict[str, Any]:
    enable_thinking = mode.endswith("_on")
    use_q2q = mode.startswith("q2q_")

    vid = item["vid"]
    question = item["que"].strip()
    options = list(item["answers"])
    correct_idx = int(item["correct_idx"])
    gt_answer = options[correct_idx].strip()
    shot_contained = item.get("shot_contained")
    shot_ranges = (
        {vid: (int(shot_contained[0]), int(shot_contained[1]))}
        if isinstance(shot_contained, list) and len(shot_contained) == 2
        else {}
    )
    rec = SceneRecord(
        scene_id=vid,
        episode_key=episode_key_from_id(vid),
        knowledge={},
    )
    frames = representative_frames(image_root, [rec], max_images=max_images, shot_ranges=shot_ranges)
    image_urls = [encode_image_data_url(p) for _, p in frames]
    img_content = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]

    t0 = time.perf_counter()
    prompt_toks = 0
    comp_toks = 0
    dialogue: list[dict[str, Any]] = []
    pred_answer = ""

    max_tok_turn = max_tokens_think if enable_thinking else 256
    temp = 0.6 if enable_thinking else 0.0

    if not use_q2q:
        direct_messages = [
            {
                "role": "user",
                "content": img_content + [{"type": "text", "text": build_direct_open_prompt(question, subtitle_text)}],
            }
        ]
        raw, usage = call_qwen(
            qwen_url, qwen_model, direct_messages, enable_thinking, max_tok_turn, temperature=temp
        )
        prompt_toks += usage["prompt_tokens"]
        comp_toks += usage["completion_tokens"]
        pred_answer = parse_final_answer(raw)
    else:
        sub_block = f"Scene dialogue subtitles:\n{subtitle_text}\n\n" if subtitle_text else ""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": Q2Q_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": img_content
                + [
                    {
                        "type": "text",
                        "text": (
                            f"{sub_block}"
                            f"Original question: {question}\n"
                            f"Ask at least {min_subq} and at most {max_subq} binary yes/no sub-questions "
                            "to gather clues before giving a concise 1-2 sentence final_answer. Output JSON only."
                        ),
                    }
                ],
            },
        ]
        asked: list[str] = []
        answers_so_far: list[str] = []
        for turn_i in range(max_subq):
            raw, usage = call_qwen(
                qwen_url, qwen_model, messages, enable_thinking, max_tok_turn, temperature=temp
            )
            prompt_toks += usage["prompt_tokens"]
            comp_toks += usage["completion_tokens"]
            visible = strip_thinking(raw)
            try:
                dec = parse_decision(visible)
            except ValueError:
                dec = None
            if dec is not None and dec.sub_question:
                dec.sub_question = normalize_model_sub_question(dec.sub_question) or dec.sub_question
            if dec is not None and dec.done and len(asked) >= min_subq and (dec.final_answer or "").strip():
                pred_answer = dec.final_answer.strip()
                break
            sub_q = dec.sub_question if (dec is not None and dec.sub_question) else None
            if not sub_q:
                break
            err = validate_decision(
                dec, asked, min_subq, False, question, None, answers=answers_so_far
            )
            if err and len(asked) >= min_subq:
                break
            oracle_ans, oracle_meta = call_multimodal_oracle(
                d3_url, d3_model, question, gt_answer, sub_q, image_urls, subtitle_text=subtitle_text
            )
            asked.append(sub_q)
            answers_so_far.append(oracle_ans)
            dialogue.append(
                {
                    "turn": turn_i + 1,
                    "sub_question": sub_q,
                    "oracle_answer": oracle_ans,
                    "oracle_raw": oracle_meta["raw"],
                }
            )
            messages.append({"role": "assistant", "content": json.dumps({"done": False, "sub_question": sub_q})})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"User answer to '{sub_q}': {oracle_ans}.\n"
                        + (
                            "You have reached the sub-question limit; now conclude with done=true and a concise 1-2 sentence final_answer."
                            if len(asked) >= max_subq
                            else "Ask the next yes/no sub-question or conclude with done=true and final_answer."
                        )
                    ),
                }
            )

        if not pred_answer:
            # Generate final open-ended answer using the gathered dialogue
            final_prompt = (
                build_q2q_final_open_prompt(question, dialogue, subtitle_text)
                if dialogue
                else build_direct_open_prompt(question, subtitle_text)
            )
            final_messages = [
                {"role": "user", "content": img_content + [{"type": "text", "text": final_prompt}]}
            ]
            f_raw, f_usage = call_qwen(
                qwen_url, qwen_model, final_messages, enable_thinking, max_tok_turn, temperature=temp
            )
            prompt_toks += f_usage["prompt_tokens"]
            comp_toks += f_usage["completion_tokens"]
            pred_answer = parse_final_answer(f_raw)

    gen_elapsed = time.perf_counter() - t0

    # Grade with both Decision-Model SystemOne and Qwen3.8-27B cross-judge + lexical metrics
    d3_judge = judge_with_decision_model(d3_url, d3_model, question, gt_answer, pred_answer)
    qwen_judge = judge_with_qwen(qwen_url, qwen_model, question, gt_answer, pred_answer)
    rl = rouge_l_f1(pred_answer, gt_answer)
    tf1 = token_f1(pred_answer, gt_answer)

    return {
        "idx": idx,
        "vid": vid,
        "is_ori": is_ori,
        "has_subtitle": bool(subtitle_text),
        "num_subtitles": num_subtitles,
        "mode": mode,
        "max_images": max_images,
        "num_frames": len(frames),
        "question": question,
        "gt_answer": gt_answer,
        "pred_answer": pred_answer,
        "num_subquestions": len(dialogue),
        "dialogue": dialogue,
        "d3_correct": d3_judge["correct"],
        "d3_yes_prob": d3_judge["yes_prob"],
        "d3_score": d3_judge["score"],
        "qwen_correct": qwen_judge["correct"],
        "qwen_score": qwen_judge["score"],
        "rouge_l": round(rl, 4),
        "token_f1": round(tf1, 4),
        "gen_elapsed_sec": round(gen_elapsed, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def summarize_run(mode: str, max_images: int, rows: list[dict[str, Any]], wall_sec: float) -> dict[str, Any]:
    n = len(rows) or 1
    ori = [r for r in rows if r["is_ori"]]
    add_only = [r for r in rows if not r["is_ori"]]
    with_sub = [r for r in rows if r.get("has_subtitle")]
    no_sub = [r for r in rows if not r.get("has_subtitle")]

    def pct(sub: list[dict[str, Any]], key: str) -> float:
        return round(100.0 * sum(1 for r in sub if r[key]) / len(sub), 2) if sub else 0.0

    def mean(sub: list[dict[str, Any]], key: str) -> float:
        return round(sum(float(r[key]) for r in sub) / len(sub), 3) if sub else 0.0

    yes_turns = sum(1 for r in rows for d in r["dialogue"] if d["oracle_answer"] == "Yes")
    tot_turns = sum(len(r["dialogue"]) for r in rows)

    return {
        "run": f"{mode}_f{max_images}",
        "mode": mode,
        "max_images": max_images,
        "avg_frames": round(sum(r["num_frames"] for r in rows) / n, 2),
        "n_all": len(rows),
        "n_with_sub": len(with_sub),
        "n_no_sub": len(no_sub),
        "d3_acc_all": pct(rows, "d3_correct"),
        "d3_acc_ori": pct(ori, "d3_correct"),
        "d3_acc_add": pct(add_only, "d3_correct"),
        "d3_acc_sub": pct(with_sub, "d3_correct"),
        "d3_acc_nosub": pct(no_sub, "d3_correct"),
        "d3_score": mean(rows, "d3_score"),
        "d3_score_sub": mean(with_sub, "d3_score"),
        "qwen_acc_all": pct(rows, "qwen_correct"),
        "qwen_acc_ori": pct(ori, "qwen_correct"),
        "qwen_acc_add": pct(add_only, "qwen_correct"),
        "qwen_acc_sub": pct(with_sub, "qwen_correct"),
        "qwen_acc_nosub": pct(no_sub, "qwen_correct"),
        "qwen_score": mean(rows, "qwen_score"),
        "qwen_score_sub": mean(with_sub, "qwen_score"),
        "agree_pct": round(100.0 * sum(1 for r in rows if r["d3_correct"] == r["qwen_correct"]) / n, 1),
        "rouge_l": round(100.0 * mean(rows, "rouge_l"), 2),
        "rouge_l_sub": round(100.0 * mean(with_sub, "rouge_l"), 2),
        "token_f1": round(100.0 * mean(rows, "token_f1"), 2),
        "avg_subq": round(sum(r["num_subquestions"] for r in rows) / n, 2),
        "oracle_yes_pct": round(100.0 * yes_turns / tot_turns, 1) if tot_turns else 0.0,
        "avg_item_sec": round(sum(r["gen_elapsed_sec"] for r in rows) / n, 2),
        "avg_prompt_tok": round(sum(r["prompt_tokens"] for r in rows) / n, 0),
        "avg_comp_tok": round(sum(r["completion_tokens"] for r in rows) / n, 1),
        "wall_sec": round(wall_sec, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8000")
    ap.add_argument("--qwen-model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--d3-url", default="http://127.0.0.1:8001")
    ap.add_argument("--d3-model", default="decision-model")
    ap.add_argument("--modes", nargs="+", default=["direct_off", "q2q_off"])
    ap.add_argument("--frames", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-subquestions", type=int, default=1)
    ap.add_argument("--max-subquestions", type=int, default=3)
    ap.add_argument("--max-tokens-think", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--script-path", type=Path, default=None)
    ap.add_argument("--only-with-subtitles", action="store_true")
    ap.add_argument("--reuse-nosub-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "output/val_eval_open_vllm")
    args = ap.parse_args()

    qa_dir = DEFAULT_DATASET_ROOT / "QA"
    val_add = json.loads((qa_dir / "AnotherMissOhQA_val_set_add_episode_QA.json").read_text(encoding="utf-8"))
    val_ori = json.loads((qa_dir / "AnotherMissOhQA_val_set_ori_episode_QA.json").read_text(encoding="utf-8"))
    ori_keys = {(x["vid"], x["que"]) for x in val_ori}
    indexed_items = list(enumerate(val_add[: args.limit] if args.limit > 0 else val_add))
    image_root = resolve_image_root(None)
    script_index = load_script_index(args.script_path)
    sub_by_orig_idx: dict[int, tuple[str, int]] = {
        orig_i: extract_subtitles_for_item(script_index, item["vid"], item.get("shot_contained"))
        for orig_i, item in indexed_items
    }
    if args.only_with_subtitles:
        indexed_items = [(orig_i, item) for orig_i, item in indexed_items if sub_by_orig_idx[orig_i][0]]
    n_sub_items = sum(1 for orig_i, _ in indexed_items if sub_by_orig_idx[orig_i][0])
    print(
        f"Loaded script_path={args.script_path}: running {len(indexed_items)} items "
        f"({n_sub_items} with subtitles, only_with_subtitles={args.only_with_subtitles})",
        flush=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for max_images in args.frames:
        # Reduce concurrency slightly for 16-frame prompts to keep vLLM KV cache smooth
        eff_workers = min(args.workers, 4) if max_images >= 16 else args.workers
        for mode in args.modes:
            run_name = f"{mode}_f{max_images}"
            out_jsonl = args.output_dir / f"{run_name}.jsonl"
            done_by_idx: dict[int, dict[str, Any]] = {}
            if out_jsonl.exists():
                for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        done_by_idx[int(r["idx"])] = r
            # Optionally reuse cached no-subtitle items from a prior video-only run
            if args.reuse_nosub_dir is not None:
                prev_jsonl = args.reuse_nosub_dir / f"{run_name}.jsonl"
                if prev_jsonl.exists():
                    prev_by_idx: dict[int, dict[str, Any]] = {}
                    for line in prev_jsonl.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            r = json.loads(line)
                            prev_by_idx[int(r["idx"])] = r
                    reused = 0
                    with out_jsonl.open("a", encoding="utf-8") as fout:
                        for orig_i, _ in indexed_items:
                            if orig_i in done_by_idx:
                                continue
                            if not sub_by_orig_idx[orig_i][0] and orig_i in prev_by_idx:
                                r = dict(prev_by_idx[orig_i])
                                r["has_subtitle"] = False
                                r["num_subtitles"] = 0
                                done_by_idx[orig_i] = r
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                reused += 1
                        fout.flush()
                    if reused:
                        print(f"  [{run_name}] reused {reused} no-subtitle items from {prev_jsonl.name}", flush=True)

            todo = [
                (
                    orig_i,
                    item,
                    (item["vid"], item["que"]) in ori_keys,
                    sub_by_orig_idx[orig_i][0],
                    sub_by_orig_idx[orig_i][1],
                )
                for orig_i, item in indexed_items
                if orig_i not in done_by_idx
            ]
            print(
                f"=== RUN {run_name} (frames={max_images}, workers={eff_workers}): "
                f"total={len(indexed_items)} cached={len(done_by_idx)} todo={len(todo)} ===",
                flush=True,
            )
            t_run = time.perf_counter()
            if todo:
                with out_jsonl.open("a", encoding="utf-8") as fout:
                    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                        futs = {
                            pool.submit(
                                eval_item,
                                orig_i,
                                item,
                                is_ori,
                                mode,
                                image_root,
                                args.qwen_url,
                                args.qwen_model,
                                args.d3_url,
                                args.d3_model,
                                max_images,
                                args.min_subquestions,
                                args.max_subquestions,
                                args.max_tokens_think,
                                sub_txt,
                                sub_cnt,
                            ): orig_i
                            for orig_i, item, is_ori, sub_txt, sub_cnt in todo
                        }
                        completed = 0
                        for fut in as_completed(futs):
                            res = fut.result()
                            done_by_idx[res["idx"]] = res
                            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                            fout.flush()
                            completed += 1
                            if completed % 10 == 0 or completed == len(todo):
                                active_rows = [done_by_idx[i] for i, _ in indexed_items if i in done_by_idx]
                                n_done = len(active_rows)
                                d3_acc = 100.0 * sum(1 for r in active_rows if r["d3_correct"]) / n_done
                                qw_acc = 100.0 * sum(1 for r in active_rows if r["qwen_correct"]) / n_done
                                sub_rows = [r for r in active_rows if r.get("has_subtitle")]
                                sub_str = ""
                                if sub_rows:
                                    s_d3 = 100.0 * sum(1 for r in sub_rows if r["d3_correct"]) / len(sub_rows)
                                    s_qw = 100.0 * sum(1 for r in sub_rows if r["qwen_correct"]) / len(sub_rows)
                                    sub_str = f" | sub({len(sub_rows)}): d3={s_d3:.1f}% qw={s_qw:.1f}%"
                                print(
                                    f"  [{run_name}] {n_done}/{len(indexed_items)} done | "
                                    f"all: d3={d3_acc:.1f}% qw={qw_acc:.1f}%{sub_str} | "
                                    f"elapsed={time.perf_counter()-t_run:.1f}s",
                                    flush=True,
                                )
            wall = time.perf_counter() - t_run
            ordered = [done_by_idx[orig_i] for orig_i, _ in indexed_items]
            s = summarize_run(mode, max_images, ordered, wall)
            summaries.append(s)
            print(f"SUMMARY {run_name}: {json.dumps(s)}", flush=True)

    summary_json = args.output_dir / "summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# DramaQA Validation Open-Ended Generation WITH Subtitles (Thinking OFF, 4 / 8 / 16 Frames)",
        "",
        "| Run | Frames | All(90) D3 / Qwen | WithSub(47) D3 / Qwen | WithSub Score D3 / Qwen | NoSub(43) D3 / Qwen | ROUGE-L (Sub) | Avg Sub-Q | Oracle Yes | Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['run']} | {s['max_images']} | "
            f"{s['d3_acc_all']:.1f}% / {s['qwen_acc_all']:.1f}% | "
            f"{s['d3_acc_sub']:.1f}% / {s['qwen_acc_sub']:.1f}% | "
            f"{s['d3_score_sub']:.2f} / {s['qwen_score_sub']:.2f} | "
            f"{s['d3_acc_nosub']:.1f}% / {s['qwen_acc_nosub']:.1f}% | "
            f"{s['rouge_l']:.1f}% ({s['rouge_l_sub']:.1f}%) | "
            f"{s['avg_subq']:.2f} | {s['oracle_yes_pct']:.1f}% | {s['wall_sec']:.1f} |"
        )
    summary_md = args.output_dir / "summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
