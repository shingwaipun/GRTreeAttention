# Tree Attention for Generative Recommendation

This repository implements the OpenOneRec inference pipeline from
[Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference](https://arxiv.org/abs/2611.23339)
on Ascend NPUs. By default, it generates three Semantic-ID tokens using
SID-restricted beam search.

This work uses:

- **Tree Attention.** Beams share the prompt's key and value (KV) states.
  Beam tokens are laid out along the sequence dimension, and each token
  attends to the shared prompt, its ancestors, and itself.
- **Partial mask pre-generation and static KV cache allocation.** The decoder
  combines a pre-generated static mask with a running mask that tracks the
  parents selected by top-`k` beam search. Cache capacity and write positions
  are fixed by the prompt-length bucket, beam width, and generation length.
- **Three-token loop unrolling.** The first set of beams is selected from
  the prefill logits. The remaining two steps, including beam selection,
  run in a single TorchAir-compiled graph that keeps beam updates on the NPU
  and enables automatic operator fusion.
- **SID-restricted decoding.** At each generation step, the output projection
  scores only the SID tokens valid at that position.

## Installation

This implementation has only been tested on Ascend A2 NPUs with CANN 8.3.RC2.
Set up the Ascend driver and CANN, then load the CANN environment in the shell
where you will run the scripts. Install mutually compatible versions of
PyTorch, `torch_npu`, and TorchAir for this CANN release. Follow the upstream
[Ascend PyTorch](https://github.com/Ascend/pytorch) and
[TorchAir](https://github.com/Ascend/torchair) installation instructions.

Install the remaining Python dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Other versions of these packages are untested and may work with your setup.

Keep `fusion_switch.json` next to `treeattention_backend.py`. Download an OpenOneRec
checkpoint and its tokenizer to a local directory. The examples below use
the [OneRec-1.7B checkpoint](https://huggingface.co/OpenOneRec/OneRec-1.7B).

## Profile inference latency

Run the latency launcher from the repository root with your local checkpoint
path.

```bash
BASE_MODEL=/path/to/OneRec-1.7B bash ./launch_latency.sh
```

The launcher uses an example prompt, beam width 512, a 1,024-token prompt
bucket, and three-token SID-restricted decoding by default. It writes the
Ascend profiler trace to `profile_trace/` after warm-up. Set `BEAM_WIDTH` and
`BUCKET_LENGTHS` to change the workload, `PROMPT` to provide your own input,
or `PRINT_TOP_5=true` to print the five highest-scoring beams. Choose a bucket
large enough for the tokenized prompt, including the chat template.

See [Section V of the paper](https://arxiv.org/pdf/2611.23339) for the
experimental setup and reported latency results.

## Evaluate recommendation accuracy

We verified recommendation accuracy by ensuring our inference pipeline's benchmark accuracy 
performed the same as on OpenOneRec's recommendation benchmark:
[OpenOneRec-RecIF benchmark](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF).
Verification used only the first 10,000 samples of the AD test split.

Download `benchmark_data/ad/ad_test.parquet` from the benchmark and point
`--data_dir` at the local `benchmark_data` directory. Run the evaluation on
one NPU.

```bash
python evaluate_sid.py \
  --model_path /path/to/OneRec-1.7B \
  --data_dir /path/to/benchmark_data \
  --task_types ad \
  --sample_offset 0 \
  --sample_size 10000 \
  --output_dir ./results/ad-10k
```

The evaluator saves ranked SID predictions and metrics such as Recall@32 and
NDCG in `results/ad-10k/OneRec-1.7B/ad/test_generated.json` for this example.

## Repository files

| File | Purpose |
| --- | --- |
| [`treeattention.py`](treeattention.py) | Runs the latency profiling script. It imports the backend, runs inference five times after initialization, and profiles the third run. |
| [`treeattention_backend.py`](treeattention_backend.py) | Inference backend. The latency profiling script and accuracy evaluating script both import `TreeAttentionGenerator` from this module. |
| [`evaluate_sid.py`](evaluate_sid.py) | Reads the selected OpenOneRec-RecIF test samples, builds prompts, generates ranked SID predictions with Tree Attention, and compares them with the ground truth. Outputs predictions and metrics such as Pass@32, Recall@32, and NDCG to `test_generated.json`. |
| [`launch_latency.sh`](launch_latency.sh) | Runs the profiling entry point in `treeattention.py` with the selected model, prompt, beam width, and prompt-length buckets. |
| [`launch_accuracy.sh`](launch_accuracy.sh) | Splits the evaluation samples across NPUs and runs `evaluate_sid.py` for each shard. Calls `aggregate_shards.py` once all nonempty shards have finished and written their final results. |
| [`aggregate_shards.py`](aggregate_shards.py) | Combines per-shard metrics, weighting each shard by its valid sample count. Writes `global_aggregated_summary.json` by default. |
| [`fusion_switch.json`](fusion_switch.json) | Configures graph fusion and Unified Buffer fusion passes used by TorchAir during decode compilation. |

## Citation

```bibtex
@misc{pun2026optimizethecob,
  title         = {Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference},
  author        = {Shing Wai Pun and Kai Wu and Pengfei Xia and Hui Zang and Wei Guo and Yong Liu},
  year          = {2026},
  eprint        = {2611.23339},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.23339}
}
```
