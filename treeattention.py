"""Command-line profiling for Tree Attention on Ascend NPUs."""

import argparse
import json

import torch_npu

from treeattention_backend import TreeAttentionGenerator


def get_profiler(
    wait=0,
    warmup=0,
    active=1,
    repeat=1,
    skip_first=0,
    trace_save_dir=f"./profile_trace/",
):
    """
    Gets a configured profiler instance.
    """
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        data_simplification=False,
        export_type=torch_npu.profiler.ExportType.Text,

    )

    profiler = torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=skip_first,
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(trace_save_dir),
        profile_memory=True,
        experimental_config=experimental_config,
    )
    return profiler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ascend NPU Tree Attention Beam Search")

    # ==================== Model Arguments ====================
    parser.add_argument("--model", type=str, required=True, help="Path to the model")
    parser.add_argument("--dtype", type=str, default=None, choices=["half", "bfloat16", "float16", "float32", "auto"],
                        help="Model data type")

    # ==================== Input Arguments ====================
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt text")
    parser.add_argument("--prompts-file", type=str, default=None,
                        help="JSON file with list of prompts")

    parser.add_argument("--beam-width", type=int, default=4,
                        help="Beam width for item generation")
    parser.add_argument("--max-tokens", type=int, default=3,
                        help="Number of tokens to generate")
    parser.add_argument(
        "--sid-restricted-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict each generation step to its 8,192 valid SID tokens",
    )
    parser.add_argument(
        "--print-top-5",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print the top five beams produced by the profiled generation",
    )
    parser.add_argument("--bucket-lengths", type=str, default="1024",
                        help="Comma-separated TreeAttention bucket lengths, e.g. 1024 or 1024,2048")
    parser.add_argument(
        "--profile-output-dir",
        type=str,
        default="./profile_trace",
        help="Directory for profiler traces",
    )

    args = parser.parse_args()

    bucket_lengths = [int(x.strip()) for x in args.bucket_lengths.split(",") if x.strip()]
    if not bucket_lengths:
        raise ValueError("--bucket-lengths must contain at least one integer bucket length")

    # Prepare prompts
    prompts = []

    if args.prompt:
        # Use a single prompt (batch_size=1) for standalone debugging
        prompts = [args.prompt]
    elif args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                prompts = data
            elif isinstance(data, dict) and "prompts" in data:
                prompts = data["prompts"]
            else:
                raise ValueError("Invalid prompts file format. Expected list or dict with 'prompts' key.")
    else:
        # Default test prompts
        prompts = [
            "User: I'm looking for action movies from the 90s. Do you have any recommendations?",
            "User: Can you suggest some romantic comedy movies released in the last 5 years?",
        ]
        print("[Warning] No prompt provided, using default test prompts.")

    print(f"\n[Input] Loaded {len(prompts)} prompt(s)")


    generator = TreeAttentionGenerator(
        model_path=args.model,
        batch_size=len(prompts),
        beam_width=args.beam_width,
        max_tokens=args.max_tokens,
        bucket_lengths=bucket_lengths,
        model_dtype=args.dtype,
        sid_restricted_decode=args.sid_restricted_decode,
    )

    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    profiler = get_profiler(trace_save_dir=args.profile_output_dir)
    with profiler:
        profiled_sequences, profiled_scores, _ = generator.generate(
            prompts=prompts,
            enable_thinking=False,
            print_results=False,
        )
        profiler.step()
    if args.print_top_5:
        generator.print_top_beams(profiled_sequences, profiled_scores)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
