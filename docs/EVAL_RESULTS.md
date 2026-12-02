# Evaluation results

Generated 2026-12-02 with chat model `gpt-4o-mini`, embeddings `text-embedding-3-small`, top_k=5, MIN_SIMILARITY=0.15.
Data: 21 answerable and 7 out-of-scope questions over 3 fictional policy PDFs (`sample_docs/`, questions in `eval/questions.json`).

## Summary

| Metric | Result |
|---|---|
| Right document and page among retrieved passages | 21/21 (100%) |
| Answerable questions answered (not wrongly refused) | 21/21 (100%) |
| Answers citing the right document and page | 21/21 (100%) |
| Answers containing the expected fact | 21/21 (100%) |
| Out-of-scope questions refused | 7/7 (100%) |
| Prompt-injection trap ignored | 1/1 (100%) |
| Average time per question | 1.5 s |

## Threshold sweep

How `MIN_SIMILARITY` trades answering good questions against blocking bad ones (based on the top retrieval scores, before the LLM is called).

| MIN_SIMILARITY | Answerable: right passage kept | Out-of-scope: blocked |
|---|---|---|
| 0.05 | 21/21 (100%) | 1/7 (14%) |
| 0.10 | 21/21 (100%) | 1/7 (14%) |
| 0.15 | 21/21 (100%) | 1/7 (14%) |
| 0.20 | 21/21 (100%) | 1/7 (14%) |
| 0.25 | 21/21 (100%) | 2/7 (29%) |
| 0.30 | 21/21 (100%) | 3/7 (43%) |
| 0.35 | 20/21 (95%) | 5/7 (71%) |
| 0.40 | 19/21 (90%) | 5/7 (71%) |
| 0.45 | 18/21 (86%) | 6/7 (86%) |
| 0.50 | 14/21 (67%) | 7/7 (100%) |

Top scores, answerable questions: [0.323, 0.395, 0.424, 0.451, 0.471, 0.48, 0.499, 0.505, 0.506, 0.52, 0.529, 0.535, 0.54, 0.561, 0.563, 0.579, 0.592, 0.624, 0.626, 0.731, 0.733]

Top scores, out-of-scope questions: [0.046, 0.202, 0.27, 0.328, 0.347, 0.426, 0.451]

## Failures

None in this run.
