# Context selection for generated tasks

`selection.prepare(tokenizer, row, mode)` returns the native chat prompt token IDs and a metadata dictionary. Each arm receives the same protected prefix and suffix. Only the intervening source changes. The original QA format supplies its own protected question and instructions. Chat templates use a single user message, add the generation prompt and request disabled thinking. These are the same template options as the original QA evaluator.

| Arm | Source supplied to the model |
|---|---|
| `full` | Complete source. |
| `paper` | Frozen adaptive selector from `impact_04_question_blocks/select_context.py`, source SHA-256 `acb59def0dc8841702dc498fecdd29fec103bae623fb7e240a957838d31858f8`. Its query is the task's standalone request. |
| `task_half` | Task-specific ranking of source spans. The target is half the original source token count, rounded up. |
| `headtail_half` | First and last source tokens in approximately equal parts at the same target as `task_half`. |
| `paper_bm25` | The archived plain BM25 control at the exact per-input budget produced by `paper`. Used for original-study replay. |
| `bm25_half` | The same plain BM25 control at the fixed half-source budget. Available for comparison. |

The frozen paper selector splits passages into 192-token blocks and uses BM25 with k1 = 1.2 and b = 0.75. It retains the entire source at 2,048 tokens or fewer, below 0.48 weighted query coverage, or above 0.80 score dispersion. Otherwise the top three seed blocks add title and adjacent-block bonuses of 0.65 and 0.30 before packing up to the larger of 1,536 tokens and 38% of the source. It clips the last included block, restores source order, joins with blank lines and retokenizes. These are the paper's original rules. Its average retention depends on the inputs and tokenizer.

The fixed-budget task policy uses only source text, the task type and the visible retrieval request. Its rules were specified before outcome scoring.

| Task | Priority rule and rationale |
|---|---|
| TREC classification | Treat each labeled example as one unit. Rank question texts using BM25 with question words included. Retain the best example of every observed label first, then fill by relevance. The examples convey both the label vocabulary and how each label is used. |
| MultiNews summarization | Split at report headers or four-bar delimiters, then into 96-token tiles. Prioritize one lead tile from each report, then rank the rest by BM25 against the 24 content words present in the most tiles. This distributes introductory evidence while retaining recurring topics. |
| LCC and RepoBench-P code completion | Reserve half the selection budget for the visible source tail. Rank 96-token spans of the remaining source by BM25 against the last twelve visible code lines at the completion site. The suffix supplies local syntax and the retrieval step can recover related earlier definitions. RepoBench-P's separate target fragment stays protected in all arms. |
| Structured extraction | Rank complete source records by BM25 against the identifiers or filter terms present in the request. This allows records in distant source regions to survive together. |

The half-budget policies sort retained ranges into original order and merge adjacent ranges. Nonadjacent ranges are joined with two line breaks. They adjust the number of original tokens selected to account for retokenization at joins. Each row records the target, realized source count, selected text hash, submitted prompt length, and, for these two policies, half-open source-token ranges. Separate tokenization of source and chat means the full prompt can have a different retention fraction. Procedural metadata and references are never consulted by the selector.

The original validation replayed 30 archived prompt/text measurements and reconstructed both fixed-budget prompts on the full 256-item task panel. Of 512 fixed-budget preparations, 438 met the exact target and 74 finished one token below. The public offline fixture in `tools/check_pipeline.py` independently exercises each selection path and the protected prompt contract. The numerical reproduction in `reproduction/README.md` covers the reported comparisons.
