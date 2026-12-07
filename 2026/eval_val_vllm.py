#!/usr/bin/env python3
"""Evaluate DramaQA validation set (ori 60 + add 30 = 90) using:
- Agent: Qwen/Qwen3.8-27B via local vLLM OpenAI-compatible server (/v1/chat/completions)
- Oracle (human answer simulator): vllm-sr/d3 via local vLLM System One server (/v1/systemone)

Compares four conditions:
  1. direct_off: Direct MC-VQA (enable_thinking=False)
  2. direct_on : Direct MC-VQA (enable_thinking=True)
  3. q2q_off   : Q2Q (1-5 binary sub-questions answered by d3 Oracle) + MC selection (enable_thinking=False)
  4. q2q_on    : Q2Q (1-5 binary sub-questions answered by d3 Oracle) + MC selection (enable_thinking=True)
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
        # Complete the JSON output when thinking was truncated at max_tokens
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
            "max_tokens": 128,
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


def call_d3_oracle(
    d3_url: str,
    d3_model: str,
    original_question: str,
    ground_truth_answer: str,
    sub_question: str,
    image_data_urls: list[str],
    multimodal: bool = False,
) -> tuple[str, dict[str, Any]]:
    if multimodal:
        img_parts = [{"type": "image_url", "image_url": {"url": u}} for u in image_data_urls]
        prompt = (
            "You are a truthful human oracle watching the DramaQA scene frames.\n"
            f"Original question: {original_question}\n"
            f"Ground-truth answer: {ground_truth_answer}\n"
            "Using BOTH the scene frames and the ground-truth answer, answer the following "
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
        decision = "Yes" if low.startswith("yes") else ("No" if low.startswith("no") else ("Yes" if "yes" in low and "no" not in low else "No"))
        return decision, {"yes_prob": 1.0 if decision == "Yes" else 0.0, "raw": raw_ans}

    state = json.dumps(
        {
            "original_question": original_question,
            "ground_truth_answer": ground_truth_answer,
        },
        ensure_ascii=False,
    )
    payload = {
        "model": d3_model,
        "state": state,
        "questions": {
            "subq": {
                "type": "noul",
                "instructions": (
                    "Using the ground_truth_answer to the original_question, "
                    f"answer this binary yes/no sub-question: {sub_question}"
                ),
            }
        },
    }
    resp = http_post_json(f"{d3_url}/v1/systemone", payload)
    ans_obj = resp.get("answers", {}).get("subq", resp)
    # Extract yes/no decision cleanly across System One response formats
    yes_prob = 0.5
    if isinstance(ans_obj, dict):
        if "noul" in ans_obj and isinstance(ans_obj["noul"], (int, float)):
            yes_prob = float(ans_obj["noul"])
        elif "probabilities" in ans_obj and isinstance(ans_obj["probabilities"], dict):
            probs = {k.lower(): float(v) for k, v in ans_obj["probabilities"].items()}
            yes_prob = probs.get("yes", probs.get("true", 0.5))
        elif "probs" in ans_obj and isinstance(ans_obj["probs"], dict):
            probs = {k.lower(): float(v) for k, v in ans_obj["probs"].items()}
            yes_prob = probs.get("yes", probs.get("true", 0.5))
        elif "yes" in {k.lower() for k in ans_obj}:
            probs = {k.lower(): float(v) for k, v in ans_obj.items() if isinstance(v, (int, float))}
            yes_prob = probs.get("yes", 0.5)
        elif "answer" in ans_obj:
            ans_str = str(ans_obj["answer"]).strip().lower()
            yes_prob = 1.0 if ans_str in ("yes", "true", "1") else 0.0
        elif "probability" in ans_obj:
            yes_prob = float(ans_obj["probability"])
    decision = "Yes" if yes_prob >= 0.5 else "No"
    return decision, {"yes_prob": round(yes_prob, 4), "raw": ans_obj}


def parse_mc_choice(text: str, num_options: int) -> int | None:
    visible = strip_thinking(text)
    for obj in reversed(json_objects_from_text(visible)):
        if "choice_idx" in obj:
            try:
                val = int(obj["choice_idx"])
                if 0 <= val < num_options:
                    return val
            except (TypeError, ValueError):
                pass
    m = re.search(r'"choice_idx"\s*:\s*(\d+)', visible)
    if m:
        val = int(m.group(1))
        if 0 <= val < num_options:
            return val
    m = re.search(r"\b([0-4])\b", visible)
    if m:
        val = int(m.group(1))
        if 0 <= val < num_options:
            return val
    return None


def build_mc_prompt(
    question: str,
    options: list[str],
    dialogue: list[dict[str, Any]] | None = None,
) -> str:
    opts_text = "\n".join(f"  {i}: {opt}" for i, opt in enumerate(options))
    parts = [
        "You are answering a DramaQA multiple-choice question based on the provided scene frames.",
        f"Question: {question}",
    ]
    if dialogue:
        qa_lines = "\n".join(
            f"  Q{i+1}: {turn['sub_question']} -> {turn['oracle_answer']}"
            for i, turn in enumerate(dialogue)
        )
        parts.append(
            "Verified user yes/no sub-question dialogue (treat every user answer as ground-truth fact):\n"
            + qa_lines
        )
    parts.append(f"Options:\n{opts_text}")
    parts.append(
        'Choose the single best option index (0 to '
        f'{len(options)-1}). Output ONLY a JSON object like {{"choice_idx": 0}}.'
    )
    return "\n\n".join(parts)


Q2Q_SYSTEM_PROMPT = (
    "You are an interactive multimodal assistant for DramaQA.\n"
    "Before answering the user's original question, ask 1 to 5 helpful, strictly binary (Yes/No) "
    "sub-questions in ASCII English to clarify key facts about characters, actions, or reasons in the scene.\n"
    "Rules:\n"
    "- Each sub-question MUST start with an English binary auxiliary (Is/Are/Was/Were/Does/Do/Did/Can/Could/Has/Have/Had/Will/Would).\n"
    "- Keep each sub-question concise (<= 25 words) and do NOT repeat previous sub-questions.\n"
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
    oracle_multimodal: bool = False,
) -> dict[str, Any]:
    enable_thinking = mode.endswith("_on")
    use_q2q = mode.startswith("q2q_")

    vid = item["vid"]
    question = item["que"].strip()
    options = list(item["answers"])
    correct_idx = int(item["correct_idx"])
    gt_answer = options[correct_idx]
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
    q2q_final_freeform = ""

    max_tok_turn = max_tokens_think if enable_thinking else 256
    temp = 0.6 if enable_thinking else 0.0

    if use_q2q:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": Q2Q_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": img_content
                + [
                    {
                        "type": "text",
                        "text": (
                            f"Original question: {question}\n"
                            f"Ask at least {min_subq} and at most {max_subq} binary yes/no sub-questions "
                            "to gather clues before concluding. Output JSON only."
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
            if dec is not None and dec.done and len(asked) >= min_subq:
                q2q_final_freeform = dec.final_answer or ""
                break
            sub_q = dec.sub_question if (dec is not None and dec.sub_question) else None
            if not sub_q:
                break
            err = validate_decision(
                dec, asked, min_subq, False, question, None, answers=answers_so_far
            )
            if err and len(asked) >= min_subq:
                break
            oracle_ans, oracle_meta = call_d3_oracle(
                d3_url, d3_model, question, gt_answer, sub_q, image_urls, multimodal=oracle_multimodal
            )
            asked.append(sub_q)
            answers_so_far.append(oracle_ans)
            dialogue.append(
                {
                    "turn": turn_i + 1,
                    "sub_question": sub_q,
                    "oracle_answer": oracle_ans,
                    "oracle_yes_prob": oracle_meta["yes_prob"],
                }
            )
            messages.append({"role": "assistant", "content": json.dumps({"done": False, "sub_question": sub_q})})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"User answer to '{sub_q}': {oracle_ans}.\n"
                        + (
                            "You have reached the sub-question limit; conclude with done=true."
                            if len(asked) >= max_subq
                            else "Ask the next yes/no sub-question or conclude with done=true."
                        )
                    ),
                }
            )

    # Final multiple-choice selection
    mc_prompt = build_mc_prompt(question, options, dialogue if use_q2q else None)
    mc_messages = [
        {"role": "user", "content": img_content + [{"type": "text", "text": mc_prompt}]}
    ]
    mc_raw, mc_usage = call_qwen(
        qwen_url, qwen_model, mc_messages, enable_thinking, max_tok_turn, temperature=temp
    )
    prompt_toks += mc_usage["prompt_tokens"]
    comp_toks += mc_usage["completion_tokens"]
    pred_idx = parse_mc_choice(mc_raw, len(options))
    elapsed = time.perf_counter() - t0

    return {
        "idx": idx,
        "vid": vid,
        "is_ori": is_ori,
        "mode": mode,
        "question": question,
        "correct_idx": correct_idx,
        "pred_idx": pred_idx,
        "is_correct": pred_idx == correct_idx,
        "num_frames": len(frames),
        "num_subquestions": len(dialogue),
        "dialogue": dialogue,
        "q2q_final_freeform": q2q_final_freeform,
        "mc_visible": strip_thinking(mc_raw)[:300],
        "elapsed_sec": round(elapsed, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_per_sec": round(comp_toks / elapsed, 2) if elapsed > 0 else 0.0,
    }


def summarize_mode(mode: str, rows: list[dict[str, Any]], wall_sec: float) -> dict[str, Any]:
    def acc(sub: list[dict[str, Any]]) -> float:
        return (100.0 * sum(1 for r in sub if r["is_correct"]) / len(sub)) if sub else 0.0

    ori = [r for r in rows if r["is_ori"]]
    add_only = [r for r in rows if not r["is_ori"]]
    total_comp = sum(r["completion_tokens"] for r in rows)
    avg_subq = sum(r["num_subquestions"] for r in rows) / len(rows) if rows else 0.0
    avg_lat = sum(r["elapsed_sec"] for r in rows) / len(rows) if rows else 0.0
    parse_fail = sum(1 for r in rows if r["pred_idx"] is None)
    return {
        "mode": mode,
        "n_all": len(rows),
        "acc_all": round(acc(rows), 2),
        "n_ori": len(ori),
        "acc_ori": round(acc(ori), 2),
        "n_add_only": len(add_only),
        "acc_add_only": round(acc(add_only), 2),
        "avg_subquestions": round(avg_subq, 2),
        "parse_fail": parse_fail,
        "avg_item_sec": round(avg_lat, 2),
        "wall_sec": round(wall_sec, 1),
        "agg_tok_per_sec": round(total_comp / wall_sec, 2) if wall_sec > 0 else 0.0,
        "avg_completion_tokens": round(total_comp / len(rows), 1) if rows else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8000")
    ap.add_argument("--qwen-model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--d3-url", default="http://127.0.0.1:8001")
    ap.add_argument("--d3-model", default="decision-model")
    ap.add_argument("--modes", nargs="+", default=["direct_off", "q2q_off", "direct_on", "q2q_on"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument("--min-subquestions", type=int, default=1)
    ap.add_argument("--max-subquestions", type=int, default=3)
    ap.add_argument("--max-tokens-think", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--oracle-multimodal", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "output/val_eval_vllm")
    args = ap.parse_args()

    qa_dir = DEFAULT_DATASET_ROOT / "QA"
    val_add = json.loads((qa_dir / "AnotherMissOhQA_val_set_add_episode_QA.json").read_text(encoding="utf-8"))
    val_ori = json.loads((qa_dir / "AnotherMissOhQA_val_set_ori_episode_QA.json").read_text(encoding="utf-8"))
    ori_keys = {(x["vid"], x["que"]) for x in val_ori}
    items = val_add[: args.limit] if args.limit > 0 else val_add
    image_root = resolve_image_root(None)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for mode in args.modes:
        out_jsonl = args.output_dir / f"{mode}.jsonl"
        done_by_idx: dict[int, dict[str, Any]] = {}
        if out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_by_idx[int(r["idx"])] = r
        todo = [
            (i, item, (item["vid"], item["que"]) in ori_keys)
            for i, item in enumerate(items)
            if i not in done_by_idx
        ]
        print(f"=== MODE {mode}: total={len(items)} cached={len(done_by_idx)} todo={len(todo)} ===", flush=True)
        t_mode = time.perf_counter()
        if todo:
            with out_jsonl.open("a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = {
                        pool.submit(
                            eval_item,
                            i,
                            item,
                            is_ori,
                            mode,
                            image_root,
                            args.qwen_url,
                            args.qwen_model,
                            args.d3_url,
                            args.d3_model,
                            args.max_images,
                            args.min_subquestions,
                            args.max_subquestions,
                            args.max_tokens_think,
                            args.oracle_multimodal,
                        ): i
                        for i, item, is_ori in todo
                    }
                    completed = 0
                    for fut in as_completed(futs):
                        res = fut.result()
                        done_by_idx[res["idx"]] = res
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        completed += 1
                        if completed % 10 == 0 or completed == len(todo):
                            cur_acc = 100.0 * sum(1 for r in done_by_idx.values() if r["is_correct"]) / len(done_by_idx)
                            print(
                                f"  [{mode}] {len(done_by_idx)}/{len(items)} done | acc={cur_acc:.2f}% | elapsed={time.perf_counter()-t_mode:.1f}s",
                                flush=True,
                            )
        wall = time.perf_counter() - t_mode
        ordered = [done_by_idx[i] for i in range(len(items))]
        s = summarize_mode(mode, ordered, wall)
        summaries.append(s)
        print(f"SUMMARY {mode}: {json.dumps(s)}", flush=True)

    summary_json = args.output_dir / "summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# DramaQA Validation: Thinking OFF vs ON (Qwen3.8-27B + vllm-sr/d3 Oracle)",
        "",
        "| Mode | All (90) | Ori (60) | Add-only (30) | Avg Sub-Q | Avg Out Tok | Avg Item (s) | Wall (s) | Agg tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['mode']} | {s['acc_all']:.2f}% | {s['acc_ori']:.2f}% | {s['acc_add_only']:.2f}% | "
            f"{s['avg_subquestions']:.2f} | {s['avg_completion_tokens']:.1f} | {s['avg_item_sec']:.2f} | "
            f"{s['wall_sec']:.1f} | {s['agg_tok_per_sec']:.2f} |"
        )
    summary_md = args.output_dir / "summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
