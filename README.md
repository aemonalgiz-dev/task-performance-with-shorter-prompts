# Task performance with shorter prompts

Can an instruction-tuned language model receive less source text and still produce the requested answer? This repository accompanies Jeffrey Gordon’s study of CPU-side context selection. It compares four ways to present the same source to the same frozen model. The models generate one request at a time, with full-prefix recomputation on every output token and no KV cache.

**Read the [paper (PDF)](paper/task_performance_with_shorter_prompts.pdf)** or open the [editable Typst source](paper/task_performance_with_shorter_prompts.typ). The [supporting measurements](paper/supporting_measurements.json) provide follow-up panel statistics and the single-forward hardware-counter measurement. The [H100 counter procedure](experiments/context_tasks/counters/README.md) documents that separate check.

## Check the reported results offline

From the repository root, run either command with Python 3.10 or later. Both use the standard library.

```sh
python reproduction/verify.py
python tools/check_pipeline.py
```

The [numerical reproduction](reproduction/README.md) recomputes the primary held-out comparisons and the separate exact-code audit from compact, text-free evidence. The pipeline check exercises the four source selectors, protected instructions and strict record scoring using a generated fixture. It uses a character tokenizer for the fixture. The research runs use each model’s native tokenizer.

## What the study measures

| Experiment | Cases and comparison | Study code |
| --- | --- | --- |
| Primary | 32 cases per task from a frozen reserve of 64, split into 16 development and 16 held-out cases. TREC classification, Multi-News summarization, LCC/RepoBench-P next-line code completion, and synthetic receipt extraction. All four input policies were measured. | [Protocol](experiments/context_tasks/protocol.json) · [Selectors](experiments/context_tasks/SELECTION.md) · [Runner](experiments/context_tasks/run.py) · [Analysis](experiments/context_tasks/analyze.py) |
| Classification confirmation | 96 new TREC target questions. Full context versus the policy selected on the original development cases. | [Protocol](experiments/context_tasks/classification_confirm/protocol.json) · [Runner](experiments/context_tasks/classification_confirm/run_confirm.py) · [Analysis](experiments/context_tasks/classification_confirm/analyze_confirm.py) |
| Transfer | 24 real MBTA timetables and 24 full GovReport documents on Mistral Small 24B. Full context versus task-aware half context. Timetable questions are generated from public schedules. Summaries are limited to 180 words and 256 output tokens and scored against the full authored abstract. | [Protocol](experiments/context_tasks/transfer/protocol.json) · [Panel and scoring](experiments/context_tasks/transfer/panel_transfer.py) · [Runner](experiments/context_tasks/transfer/run_transfer.py) · [Analysis](experiments/context_tasks/transfer/analyze_transfer.py) |

The policies are full text, an adaptive question-aware BM25 selector, a task-aware half-source selector, and a positional half-source selector that keeps the beginning and end. The published [development selection lock](study_inputs/published_selection_lock.json) records which policy qualified for each task. Output quality has a separate definition for each task. In particular, the official code scorer can discard a literal containing a URL because it skips lines containing `//`. The corrected string-equality audit is reported separately.

The study matches model, source, instruction, stopping rule and execution mode within each comparison. Request time includes selection, input preparation and generation. The FLOP calculation counts logical matrix operations at every observed prefix length. Hardware, kernel versions, load and the number of generated tokens affect measured time.

## Restore the input panels

The model runners read full source text and reference answers from local JSONL panels. To reproduce them, supply these public upstream archives in one directory, or allow the restoration tool to download them. The publication records sample IDs, token counts, source revisions and SHA-256 digests. It includes no benchmark transcripts or weights.

| Local filename | Publisher source |
| --- | --- |
| `data.zip` | [LongBench, frozen dataset revision](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) |
| `gov-report.tar.gz` | [GovReport authors’ original distribution](https://gov-report-data.github.io/) |
| `mbta_20241112.zip` | [MBTA historical GTFS archive](https://cdn.mbtace.com/archive/20241112.zip) · [archive documentation](https://github.com/mbta/gtfs-documentation/blob/master/reference/gtfs-archive.md) |

```sh
# Use archives already present in a directory.
python tools/restore_panels.py --source-dir /path/to/archives

# Or fetch the three verified archives to .local/sources (about 450 MiB).
python tools/restore_panels.py --download
```

Choose `--panel longbench` for primary and classification confirmation only, or `--panel transfer` for the two transfer tasks. The tool verifies the archive and reconstructed panel bytes before installing any panel. The restored panels must match these registered hashes.

| JSONL panel | SHA-256 |
| --- | --- |
| Primary, 256 frozen cases | `c8723ec2cd52436bbc226c774342f6416aae3190b175428d50c27f2795ee8e32` |
| TREC confirmation, 96 cases | `f45d16b9761ae495c1ff4259c9a8724e61eee32b8e75f89379b5abe3ca03f356` |
| GovReport / MBTA, 48 cases | `66e83d666de8ba27709339f25afacc6ec774aaa64b6870e2dc791c518784c6cf` |

The original panel builders document sampling and screening. The portable restoration tool replays the published IDs and recorded tokenizer lengths, avoiding dependence on unrelated historical experiments. Its output is the same byte sequence as the original builders. Keep source archives under their respective publishers’ terms.

## Dependencies and checks

The measured GPU stack used Linux, Python 3.10, PyTorch 2.7.0, CUDA 12.8, Transformers 4.57.3 and H100s. The [analysis dependencies](requirements-analysis.txt) are sufficient for scoring and statistical analysis. The two CPU fixture tests below run after restoring the panels. The transfer test uses temporary synthetic output records.

```sh
python -m pip install -r requirements-analysis.txt
python experiments/context_tasks/classification_confirm/analyze_confirm.py --self-test
python experiments/context_tasks/transfer/analyze_transfer.py --self-test
```

For inference, install the CUDA-enabled PyTorch build and the [inference dependencies](requirements-inference.txt). The study uses the public `flash_attn3` build for Torch 2.7, CUDA 12.8 and the C++11 ABI for global attention, with native SDPA on sliding layers. Install or expose this exact module. The published extension SHA-256 is `c0302224ac29ba4773d926d4cb16c01c45a374c6dd61286aae1f423f2bf495ea`.

```sh
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
hf download kernels-community/flash-attn3 --revision e29f138fc363b396e5d2706c8a5f6fa7d36f41e0 \
  --include 'build/torch27-cxx11-cu128-x86_64-linux/flash_attn3/*' \
  --local-dir experiments/dynamic_head_kernel/flash3vendor
```

Register each model snapshot with `tools/configure_models.py`. By default it uses a complete revision-pinned snapshot already in your Hugging Face cache. Pass `--download` to fetch weights subject to the publisher’s access requirements. Model revision IDs are in [models.json](study_inputs/models.json). Generated manifests contain local filesystem paths and are ignored by Git.

```sh
python tools/configure_models.py Mistral-Small-24B-Instruct-2501 Olmo-3.1-32B-Instruct GLM-4-32B-0414 Qwen2.5-72B-Instruct
```

## Rerun generation

Use separate idle GPU allocations for concurrent workers. A medium model runs on one 80 GB H100. Qwen2.5-72B-Instruct uses two. The primary study runs 32 cases per task on each medium model. On 72B it runs only the 16 held-out cases per task. The following Linux shell commands run the medium models in sequence and the large model afterward.

```sh
study=experiments/context_tasks
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
for model in Mistral-Small-24B-Instruct-2501 Olmo-3.1-32B-Instruct GLM-4-32B-0414; do
  CUDA_VISIBLE_DEVICES=0 python "$study/run.py" --model "$model" --n 32
done
CUDA_VISIBLE_DEVICES=0,1 python "$study/run.py" --model Qwen2.5-72B-Instruct --n 32 --shard 1 --shards 2
python "$study/analyze.py"
```

Primary analysis generates its own `experiments/context_tasks/selection_lock.json` using the registered score tolerances and measured request times. A fresh machine can yield a different timing-based selection. To confirm the exact *published* selection on the independent TREC panel without rerunning development, start with a clean checkout and copy `study_inputs/published_selection_lock.json` to that location. The confirmation worker verifies the lock before loading weights.

```sh
CUDA_VISIBLE_DEVICES=0 python "$study/classification_confirm/run_confirm.py" --model Mistral-Small-24B-Instruct-2501
CUDA_VISIBLE_DEVICES=0 python "$study/classification_confirm/run_confirm.py" --model Olmo-3.1-32B-Instruct
CUDA_VISIBLE_DEVICES=0 python "$study/classification_confirm/run_confirm.py" --model GLM-4-32B-0414
CUDA_VISIBLE_DEVICES=0,1 python "$study/classification_confirm/run_confirm.py" --model Qwen2.5-72B-Instruct
python "$study/classification_confirm/analyze_confirm.py"

CUDA_VISIBLE_DEVICES=0 python "$study/transfer/run_transfer.py" --folds 0 1 2 3
python "$study/transfer/analyze_transfer.py"
```

Both follow-up runners accept disjoint fold lists and resume from completed records. Use one process per assigned fold set. Generated predictions, input panels, weights and locally generated HTML reports stay outside the release. The [figure source and SVGs](experiments/context_tasks/manuscript/figures/) and [compact measurement tables](paper/supporting_measurements.json) accompany the manuscript.
