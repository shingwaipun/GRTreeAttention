#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OpenOneRec Semantic-ID accuracy evaluation for TreeAttention."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from treeattention_backend import TreeAttentionGenerator

SID_PATTERN = re.compile(r"<s_a_\d+>\s*<s_b_\d+>\s*<s_c_\d+>")
SID_TOKENS_PER_ITEM = 3

RUNTIME_STATS: Dict[str, float] = {
    "treeattention_generate_total_time_sec": 0.0,
    "treeattention_generate_calls": 0.0,
    "treeattention_e2e_time_reported_sec": 0.0,
}


def add_stat(name: str, value: float) -> None:
    RUNTIME_STATS[name] = RUNTIME_STATS.get(name, 0.0) + float(value)


def str_to_bool(value: str) -> bool:
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got: {value}")


def parse_int_list(value: str) -> List[int]:
    out: List[int] = []
    for part in str(value).split(','):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise argparse.ArgumentTypeError("Expected at least one integer bucket length")
    return sorted(set(out))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TreeAttention OpenOneRec Semantic-ID accuracy evaluation"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="/data/gr_data/models--OpenOneRec--OneRec-1.7B/snapshots/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b/",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/data/gr_data/OpenOneRec-training-data/snapshots/8f7cf2ee0b949e955a87a708d02024687be232c8/benchmark_data",
    )
    parser.add_argument("--task_types", type=str, default="ad")
    parser.add_argument("--output_dir", type=str, default="./results_treeattention_oor_sid_eval")

    parser.add_argument("--sample_offset", type=int, default=0)
    parser.add_argument("--sample_size", type=int, default=0)
    parser.add_argument("--save_every_n_samples", type=int, default=20)

    parser.add_argument("--num_return_sequences", type=int, default=32)
    parser.add_argument("--max_tokens", type=int, default=3)
    parser.add_argument(
        "--sid_restricted_decode",
        type=str_to_bool,
        default=True,
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "half", "float16", "bfloat16", "float32"])
    parser.add_argument("--max_input_length", type=int, default=4096)
    parser.add_argument("--bucket_lengths", type=parse_int_list, default=parse_int_list("1024,2048,4096"))
    parser.add_argument("--truncation_side", type=str, default="left", choices=["left", "right"])

    parser.add_argument("--append_no_think", type=str_to_bool, default=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.max_tokens < 1:
        raise ValueError("--max_tokens must be >= 1")
    if args.max_input_length > max(args.bucket_lengths):
        raise ValueError(
            f"--max_input_length={args.max_input_length} exceeds largest bucket {max(args.bucket_lengths)}. "
            "Increase --bucket_lengths or lower --max_input_length."
        )
    return args


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)


def safe_json_loads_maybe(s: Any) -> Any:
    if isinstance(s, str):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


def load_test_data(data_dir: str, task_name: str, sample_size: int, sample_offset: int = 0):
    import pandas as pd

    data_file = os.path.join(data_dir, task_name, f"{task_name}_test.parquet")
    if not os.path.exists(data_file):
        print(f"Warning: Data file not found: {data_file}")
        return None

    df = pd.read_parquet(data_file)
    total_len = len(df)

    if sample_offset < 0:
        raise ValueError("--sample_offset must be >= 0")

    if sample_offset >= total_len:
        print(f"Warning: sample_offset={sample_offset} beyond dataset size={total_len}")
        return df.iloc[0:0]

    if sample_size and sample_size > 0:
        df = df.iloc[sample_offset: sample_offset + sample_size]
    else:
        df = df.iloc[sample_offset:]

    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} samples from {task_name} (offset={sample_offset}, requested_size={sample_size}, total={total_len})")
    return df


def build_prompt(row, tokenizer, append_no_think: bool = True) -> str:
    messages = None
    for field in ["messages", "prompt", "text", "input"]:
        if field in row:
            value = row[field]
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except Exception:
                    pass
            if isinstance(value, list) and len(value) > 0:
                messages = value
                break

    if messages is None or len(messages) == 0:
        prompt = "Predict the next item"
    else:
        try:
            parsed_messages = []
            for i, msg in enumerate(messages):
                if isinstance(msg, str):
                    parsed_messages.append({"role": "user", "content": msg})
                elif isinstance(msg, dict):
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join([c.get("text", str(c)) for c in content])
                    content = str(content)
                    if append_no_think and role == "user" and i == len(messages) - 1:
                        content = content + "/no_think"
                    parsed_messages.append({"role": role, "content": content})

            prompt = tokenizer.apply_chat_template(
                parsed_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Some tokenizer versions do not accept enable_thinking.
            prompt = tokenizer.apply_chat_template(
                parsed_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as e:
            print(f"Warning: apply_chat_template failed: {e}")
            for msg in reversed(messages):
                if isinstance(msg, dict):
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join([c.get("text", str(c)) for c in content])
                    prompt = str(content)
                    break
            else:
                prompt = str(messages[-1])

    if not prompt.rstrip().endswith("<|sid_begin|>"):
        prompt = prompt + "<|sid_begin|>"
    return prompt


def clean_generation_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    if "</think>" in raw_text:
        return raw_text.split("</think>", 1)[1].strip()
    if "<think>" in raw_text and "</think>" not in raw_text:
        return ""
    return raw_text.strip()


def extract_sids_from_text(text: Any) -> List[str]:
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    return [m.group(0).replace(" ", "") for m in SID_PATTERN.finditer(text)]


def extract_first_pred_sid(text: Any) -> Optional[str]:
    sids = extract_sids_from_text(text)
    return sids[0] if sids else None


def normalize_ground_truth(raw_gt: Any) -> List[str]:
    if raw_gt is None:
        return []
    if isinstance(raw_gt, list):
        raw_gt = " ".join(str(x) for x in raw_gt)
    return extract_sids_from_text(raw_gt)


def pass_at_k(preds: List[Optional[str]], gt: List[str], k: int) -> float:
    if not preds or not gt:
        return 0.0
    topk = preds[:k]
    gt_set = set(gt)
    return 1.0 if any(p in gt_set for p in topk if p is not None) else 0.0


def recall_at_k(preds: List[Optional[str]], gt: List[str], k: int) -> float:
    if not preds or not gt:
        return 0.0
    topk = preds[:k]
    gt_set = set(gt)
    hit_set = {p for p in topk if p is not None and p in gt_set}
    return len(hit_set) / len(gt_set)


def ndcg_at_k(preds: List[Optional[str]], gt: List[str], k: int) -> float:
    if not preds or not gt:
        return 0.0
    topk = preds[:k]
    gt_set = set(gt)
    for i, p in enumerate(topk):
        if p is not None and p in gt_set:
            return 1.0 / math.log2(i + 2)
    return 0.0


def compute_sid_metrics(pred_first_sids: List[Optional[str]], gt_sids: List[str]) -> Dict[str, float]:
    return {
        "pass@1": pass_at_k(pred_first_sids, gt_sids, 1),
        "pass@32": pass_at_k(pred_first_sids, gt_sids, 32),
        "recall@32": recall_at_k(pred_first_sids, gt_sids, 32),
        "ndcg@1": ndcg_at_k(pred_first_sids, gt_sids, 1),
        "ndcg@5": ndcg_at_k(pred_first_sids, gt_sids, 5),
        "ndcg@10": ndcg_at_k(pred_first_sids, gt_sids, 10),
    }


def summarize_task_metrics(sample_debug_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_rows = [r for r in sample_debug_rows if r.get("gt_sid_count", 0) > 0]
    no_gt = [r for r in sample_debug_rows if r.get("gt_sid_count", 0) == 0]
    no_pred = [r for r in sample_debug_rows if r.get("pred_first_sid_count", 0) == 0]

    metrics: Dict[str, Any] = {
        "valid_samples": len(valid_rows),
        "no_gt_sid_samples": len(no_gt),
        "no_pred_sid_samples": len(no_pred),
    }

    if not valid_rows:
        metrics.update({
            "Pass@1": 0.0,
            "Pass@32": 0.0,
            "Recall@32": 0.0,
            "NDCG@1": 0.0,
            "NDCG@5": 0.0,
            "NDCG@10": 0.0,
        })
        return metrics

    for out_name, in_name in [
        ("Pass@1", "pass@1"),
        ("Pass@32", "pass@32"),
        ("Recall@32", "recall@32"),
        ("NDCG@1", "ndcg@1"),
        ("NDCG@5", "ndcg@5"),
        ("NDCG@10", "ndcg@10"),
    ]:
        metrics[out_name] = sum(r["sid_metrics"][in_name] for r in valid_rows) / len(valid_rows)
    return metrics


def flush_partial_task_outputs(task_output_dir: str, task_result: Dict[str, Any], task_debug_rows: List[Dict[str, Any]]) -> None:
    os.makedirs(task_output_dir, exist_ok=True)

    result_file = os.path.join(task_output_dir, "test_generated.partial.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(task_result, f, indent=2, ensure_ascii=False)

    debug_file = os.path.join(task_output_dir, "debug_sid_eval.partial.json")
    with open(debug_file, "w", encoding="utf-8") as f:
        json.dump(task_debug_rows, f, indent=2, ensure_ascii=False)


def iter_row_batches(df, batch_size: int):
    total = len(df)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        yield start, end, [df.iloc[i] for i in range(start, end)]


def treeattention_generate_templated_batch(
    generator: TreeAttentionGenerator,
    templated_prompts: List[str],
    max_input_length: int,
    truncation_side: str = "left",
    debug: bool = False,
) -> Tuple[List[List[Tuple[List[int], str]]], List[int], float]:
    """Run TreeAttention on already chat-templated prompts.

    Returns per-sample beam generations as ``(token_ids, decoded_text)``.
    """
    if not templated_prompts:
        return [], [], 0.0

    real_batch_size = len(templated_prompts)
    if real_batch_size > generator.batch_size:
        raise ValueError(f"Got {real_batch_size} prompts but generator.batch_size={generator.batch_size}")

    padded_prompts = list(templated_prompts)
    if real_batch_size < generator.batch_size:
        padded_prompts.extend([templated_prompts[-1]] * (generator.batch_size - real_batch_size))

    tokenizer = generator.tokenizer
    old_truncation_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = truncation_side

    t0 = time.perf_counter()
    try:
        inputs = tokenizer(
            padded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
    finally:
        tokenizer.truncation_side = old_truncation_side

    # Compute semantic lengths before the device transfer. Flat TND prefill
    # uses these lengths to select each prompt's final real token.
    # Keep the semantic lengths on CPU for debug output and the return value.
    # Only the graph-facing copy is transferred to NPU.
    input_lens_cpu = inputs.attention_mask.sum(dim=1).to(dtype=torch.long)
    input_lens = input_lens_cpu.to(
        device=generator.device,
        dtype=torch.long,
    )
    raw_input_ids = inputs.input_ids.to(generator.device)
    attention_mask = inputs.attention_mask.to(generator.device)

    actual_len = raw_input_ids.shape[1]
    target_len = generator._get_target_bucket(actual_len)

    if debug:
        print(
            f"  [DEBUG] real_batch={real_batch_size}, padded_batch={generator.batch_size}, "
            f"actual_max_len={actual_len}, bucket={target_len}, "
            f"input_lens={input_lens_cpu[:real_batch_size].tolist()}"
        )

    padded_input_ids = torch.full(
        (generator.batch_size, target_len),
        tokenizer.pad_token_id,
        dtype=torch.long,
        device=generator.device,
    )
    padded_input_ids[:, :actual_len] = raw_input_ids

    prefill_mask = torch.zeros((generator.batch_size, target_len), dtype=torch.long, device=generator.device)
    prefill_mask[:, :actual_len] = attention_mask

    state = generator._run_prefill(
        padded_input_ids,
        target_len,
        prefill_mask,
        input_lens,
    )
    final_sequences, scores = generator._run_decode(state)
    seqs = final_sequences.cpu()
    total_time = time.perf_counter() - t0

    add_stat("treeattention_generate_total_time_sec", total_time)
    add_stat("treeattention_generate_calls", 1)
    add_stat("treeattention_e2e_time_reported_sec", total_time)

    all_generations: List[List[Tuple[List[int], str]]] = []
    for sample_idx in range(real_batch_size):
        sample_generations: List[Tuple[List[int], str]] = []
        for beam_idx in range(generator.beam_width):
            token_ids = seqs[sample_idx, beam_idx].tolist()
            raw_text = tokenizer.decode(token_ids, skip_special_tokens=False)
            sample_generations.append((token_ids, raw_text))
        all_generations.append(sample_generations)

    return (
        all_generations,
        [int(x) for x in input_lens_cpu[:real_batch_size].tolist()],
        total_time,
    )


def run_inference(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    task_types = [t.strip() for t in args.task_types.split(",") if t.strip()]
    if len(task_types) != 1:
        raise ValueError("This launcher-compatible eval expects exactly one task type per run.")

    print("=" * 60)
    print("TreeAttention OOR standalone SID evaluation")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Data: {args.data_dir}")
    print(f"Tasks: {task_types}")
    print(f"Output: {args.output_dir}")
    print(f"Sample offset: {args.sample_offset}")
    print(f"Sample size: {args.sample_size}")
    print(f"SID tokens per item: {SID_TOKENS_PER_ITEM}")
    print(f"Num return sequences / beam width: {args.num_return_sequences}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"SID-restricted decode: {args.sid_restricted_decode}")
    print(f"Batch size: {args.batch_size}")
    print(f"Bucket lengths: {args.bucket_lengths}")
    print(f"Max input length: {args.max_input_length}")
    print("Append <|sid_begin|>: True")
    print(f"Model dtype: {args.dtype}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    generator = TreeAttentionGenerator(
        model_path=args.model_path,
        batch_size=args.batch_size,
        beam_width=args.num_return_sequences,
        max_tokens=args.max_tokens,
        bucket_lengths=args.bucket_lengths,
        model_dtype=args.dtype,
        sid_restricted_decode=args.sid_restricted_decode,
    )

    total_start_time = time.time()
    global_debug_rows: List[Dict[str, Any]] = []
    model_name = os.path.basename(args.model_path.rstrip("/"))

    for task_name in task_types:
        print(f"\n{'=' * 40}\nTask: {task_name}\n{'=' * 40}")
        df = load_test_data(args.data_dir, task_name, args.sample_size, args.sample_offset)
        if df is None:
            continue

        task_start = time.time()
        task_samples: Dict[str, Any] = {}
        task_debug_rows: List[Dict[str, Any]] = []
        task_output_dir = os.path.join(args.output_dir, model_name, task_name)
        os.makedirs(task_output_dir, exist_ok=True)

        for start, end, rows in iter_row_batches(df, args.batch_size):
            sample_ids: List[str] = []
            prompts: List[str] = []
            gt_raw_list: List[Any] = []

            for offset, row in enumerate(rows):
                global_idx = start + offset
                sample_ids.append(f"{task_name}_{global_idx}")
                prompts.append(
                    build_prompt(
                        row,
                        generator.tokenizer,
                        append_no_think=args.append_no_think,
                    )
                )

                metadata = safe_json_loads_maybe(row["metadata"]) if "metadata" in row else {}
                ground_truth_raw = ""
                if isinstance(metadata, dict):
                    if "answer" in metadata:
                        ground_truth_raw = metadata["answer"]
                    elif "ground_truth" in metadata:
                        ground_truth_raw = metadata["ground_truth"]
                gt_raw_list.append(ground_truth_raw)

            try:
                batch_raw_generations, batch_input_lens, _ = treeattention_generate_templated_batch(
                    generator,
                    prompts,
                    args.max_input_length,
                    truncation_side=args.truncation_side,
                    debug=args.debug,
                )
            except Exception as e:
                print(f"Error at batch [{start}:{end}): {e}")
                import traceback
                traceback.print_exc()
                batch_raw_generations = [[([], "") for _ in range(args.num_return_sequences)] for _ in prompts]
                batch_input_lens = [0 for _ in prompts]

            for local_idx, sample_id in enumerate(sample_ids):
                prompt = prompts[local_idx]
                prompt_input_len = batch_input_lens[local_idx]
                ground_truth_raw = gt_raw_list[local_idx]
                ground_truth_sids = normalize_ground_truth(ground_truth_raw)

                generations: List[str] = []
                for generated_ids, raw_text in batch_raw_generations[local_idx]:
                    cleaned_text = clean_generation_text(raw_text)
                    generations.append(cleaned_text)

                predicted_sids_all = [extract_sids_from_text(g) for g in generations]
                predicted_first_sids = [extract_first_pred_sid(g) for g in generations]
                sid_metrics = compute_sid_metrics(predicted_first_sids, ground_truth_sids)

                task_samples[sample_id] = {
                    "task_name": task_name,
                    "ground_truth": " ".join(ground_truth_sids) if ground_truth_sids else str(ground_truth_raw),
                    "ground_truth_sids": ground_truth_sids,
                    "generations": generations,
                    "predicted_sids_topk": predicted_sids_all,
                    "predicted_first_sids_topk": predicted_first_sids,
                    "sid_metrics": sid_metrics,
                    "metadata": {
                        "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
                        "raw_prompt": prompt,
                        "input_len": prompt_input_len,
                    },
                }

                debug_row = {
                    "sample_id": sample_id,
                    "task_name": task_name,
                    "input_len": prompt_input_len,
                    "gt_sid_count": len(ground_truth_sids),
                    "ground_truth_sids": ground_truth_sids,
                    "pred_first_sid_count": sum(1 for x in predicted_first_sids if x is not None),
                    "predicted_first_sids_top10": predicted_first_sids[:10],
                    "sid_metrics": sid_metrics,
                    "status": ("GT_OK" if ground_truth_sids else "GT_BAD") + "_" + ("PRED_OK" if any(x is not None for x in predicted_first_sids) else "NO_PRED"),
                }

                task_debug_rows.append(debug_row)
                global_debug_rows.append(debug_row)

            processed = end
            save_every = max(1, args.save_every_n_samples)
            if processed % save_every == 0 or processed == len(df):
                elapsed = time.time() - task_start
                avg_sec_per_sample = elapsed / processed if processed > 0 else 0.0

                partial_result = {
                    "model_name": args.model_path,
                    "task_name": task_name,
                    "split": "test",
                    "decode_strategy": "treeattention_beam",
                    "batch_size": args.batch_size,
                    "sample_offset": args.sample_offset,
                    "sample_size": args.sample_size,
                    "partial": True,
                    "processed_samples": processed,
                    "total_samples": len(df),
                    "elapsed_time": elapsed,
                    "avg_time_per_sample_so_far": avg_sec_per_sample,
                    "standalone_sid_metrics_so_far": summarize_task_metrics(task_debug_rows),
                    "runtime_stats_so_far": dict(RUNTIME_STATS),
                    "samples": task_samples,
                }
                flush_partial_task_outputs(task_output_dir, partial_result, task_debug_rows)

                print(
                    f"  Processed {processed}/{len(df)} samples... "
                    f"(elapsed={elapsed:.1f}s, avg={avg_sec_per_sample:.2f}s/sample, partial_saved=True)"
                )

        task_time = time.time() - task_start
        task_metrics = summarize_task_metrics(task_debug_rows)
        task_metrics["task_time_sec"] = task_time

        task_result = {
            "model_name": args.model_path,
            "task_name": task_name,
            "split": "test",
            "decode_strategy": "treeattention_beam",
            "batch_size": args.batch_size,
            "total_time": task_time,
            "avg_time_per_sample": task_time / len(task_samples) if task_samples else 0.0,
            "standalone_sid_metrics": task_metrics,
            "runtime_stats": dict(RUNTIME_STATS),
            "config": {
                "max_tokens": args.max_tokens,
                "num_return_sequences": args.num_return_sequences,
                "sid_restricted_decode": args.sid_restricted_decode,
                "bucket_lengths": args.bucket_lengths,
                "max_input_length": args.max_input_length,
                "append_sid_begin": True,
                "append_no_think": args.append_no_think,
                "npu_fusion_stats": getattr(generator, "npu_fusion_stats", {}),
                "truncation_side": args.truncation_side,
            },
            "samples": task_samples,
        }

        result_file = os.path.join(task_output_dir, "test_generated.json")
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(task_result, f, indent=2, ensure_ascii=False)
        print(f"Saved task results to: {result_file}")

        debug_file = os.path.join(task_output_dir, "debug_sid_eval.json")
        with open(debug_file, "w", encoding="utf-8") as f:
            json.dump(task_debug_rows, f, indent=2, ensure_ascii=False)
        print(f"Saved task debug to: {debug_file}")

        partial_result_file = os.path.join(task_output_dir, "test_generated.partial.json")
        partial_debug_file = os.path.join(task_output_dir, "debug_sid_eval.partial.json")
        if os.path.exists(partial_result_file):
            os.remove(partial_result_file)
        if os.path.exists(partial_debug_file):
            os.remove(partial_debug_file)

        print("Task metrics:")
        for k, v in task_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6f}")
            else:
                print(f"  {k}: {v}")

    total_time = time.time() - total_start_time
    summary = {
        "model_name": args.model_path,
        "task_types": task_types,
        "decode_strategy": "treeattention_beam",
        "batch_size": args.batch_size,
        "sample_offset": args.sample_offset,
        "sample_size": args.sample_size,
        "total_time": total_time,
        "debug_row_count": len(global_debug_rows),
        "runtime_stats": dict(RUNTIME_STATS),
        "npu_fusion_stats": getattr(generator, "npu_fusion_stats", {}),
    }
    summary_file = os.path.join(args.output_dir, "run_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved run summary to: {summary_file}")

    print("\n" + "=" * 60)
    print(f"Complete. Total time: {total_time:.2f}s")
    print(f"TreeAttention generate total time: {RUNTIME_STATS.get('treeattention_generate_total_time_sec', 0.0):.4f}s")
    print("=" * 60)


if __name__ == "__main__":
    run_inference(parse_args())
