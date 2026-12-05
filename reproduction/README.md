# Reproduce the primary results

Run either command from the repository root with Python 3.10 or newer. Both use only the standard library and run offline on a CPU.

```sh
python reproduction/verify.py
python reproduction/verify.py --json
```

## Four held-out tasks

Each task contains 16 distinct held-out sources evaluated with four models. Each row in `primary.csv` pairs one model and source under full context and the policy chosen on separate development cases. Scores are on the task's native 0–1 scale. The table gives changes in percentage points and savings as percentages, with paired 95% intervals.

| Task and selected policy | Score change (pp) | Request time saved (%) | Matrix FLOPs saved (%) |
|---|---:|---:|---:|
| TREC classification, adaptive BM25 | 0.00 [0.00, 0.00] | 5.20 [−1.09, 17.10] | 6.26 [0.00, 18.11] |
| Multi-News summaries, task-aware half | −0.48 [−1.12, 0.18] | 48.43 [46.56, 49.70] | 48.67 [47.43, 49.50] |
| Code completion, head/tail half | −6.53 [−13.94, 1.36] | 43.42 [31.66, 50.46] | 42.43 [31.58, 49.38] |
| Synthetic receipts, task-aware half | +4.69 [−1.56, 10.94] | 58.19 [52.34, 63.59] | 58.71 [52.90, 64.02] |

The primary scores are first-line class match, ROUGE-L F, first-line character similarity, and exact typed record-set success. Time covers selection, tokenization, model execution, and final decoding for the complete natural response. Each model ran in BF16 at batch one with every attention head active. Every generation step recomputed the growing prefix. The matrix estimate counts two operations per multiply-add across measured prefix lengths and respects the models' attention windows. It excludes selection, non-matrix operations, and hardware padding. The paper's separate H100 counter measurement covers one forward pass.

For each cost metric, the script divides the sum saved by the full-context total for that task. For the quality delta, it averages paired differences. Each of 20,000 bootstrap draws resamples 16 sources with replacement, keeping each source's four models together, and the script takes the 2.5th and 97.5th percentiles. The TREC source-level mean score differences were all zero. Its quality interval describes these 16 sources. The paper reports the 96 fresh classification questions and the 48 transfer cases separately.

## What matched on the code task?

The audit compares complete generated responses with each other, then compares the scored line from each response with the cursor's single reference line. It includes eight LCC and eight RepoBench-P sources, each run on four models. The two comparison rows reuse the same 64 full-context generations.

| Among 64 model–source pairs | Adaptive BM25 | Head/tail half |
|---|---:|---:|
| Prompts shortened | 3 | 64 |
| Complete response byte-identical to full-context response | 61 | 20 |
| Scored line identical to full-context scored line | 61 | 23 |
| Scored line matches reference, full / other | 25 / 25 | 25 / 14 |
| Reference match only under full / only under other | 0 / 0 | 13 / 2 |
| Scored line matches after trimming whitespace, full / other | 35 / 35 | 35 / 25 |
| Entire response equals bare reference, full / other | 0 / 0 | 0 / 0 |
| Mean seconds per request, full / other | 13.45 / 13.96 | 13.45 / 7.61 |

Adaptive BM25 shortened one source for three models. It kept the complete source on the other 61 pairs, where both arms returned byte-identical text. All 25 exact line matches occurred on those fallback pairs. Under the selected head/tail rule the change in literal line accuracy was −17.19 percentage points (95% interval −26.56 to −7.81).

Complete-response equality compares the UTF-8 bytes of decoded generations, including whitespace and Markdown. To find the scored line, the study removes leading newline characters and takes the first line containing none of the backtick, `#`, or `//` markers. It preserves indentation and trailing whitespace for the literal test. The additional trimmed test strips surrounding whitespace from both the line and the reference.

## Where the numbers came from

- `primary.csv` contains 256 full/selected pairs. The arm names in the archive are `paper` for adaptive BM25, `task_half` for task-aware half, and `headtail_half` for head/tail half.
- `code.csv` contains 128 full/comparison pairs over the same 64 model–source observations, one row per comparison policy. The shared `source` column is a task-local integer. The recorded booleans capture per-pair text comparisons without disclosing the text.
- `draws.zlib` stores the original source bootstrap weights recomputed from the archived seeds. In task order, each unsigned-byte row gives the 16 source multiplicities for one draw. Shipping these weights allows any supported Python installation to reproduce the published intervals.
- `provenance.json` records the original model revisions, SHA-256 digests of the seven generation shards, panel, scorer, runner, locked selection, protocol, input selector, and report. It includes the resampling seeds and the digests checked by the offline script.

To rebuild the evidence from a private copy of the original study archive, install NumPy in the rebuild environment and supply the original `raw/`, `panel.jsonl`, `panel.py`, bundled scorer wheels, and other files listed in the provenance manifest. The exporter rescores the full/selected generations, independently tests each code string against its reference, and compares all primary point estimates and interval endpoints with the archived report before writing files.

```sh
python reproduction/make_evidence.py /path/to/experiments/context_tasks /path/to/rebuilt-evidence
```
