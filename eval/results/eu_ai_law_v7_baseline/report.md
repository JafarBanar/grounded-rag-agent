Model `gemma4:e4b`, embeddings `embeddinggemma`, thinking False, run 2026-12-10.

| Metric | agent | workflow |
|---|---|---|
| In-scope questions fully correct (all gold provisions cited) | 1 | 0.65 |
| Gold provisions cited (mean share) | 1.0 | 0.75 |
| Gold provisions retrieved (mean share) | 1.0 | 0.775 |
| In-scope questions answered (not refused) | 1 | 0.95 |
| Out-of-scope questions correctly refused | 1 | 1 |
| Blocked by the input rail (share of all questions) | 0 | 0 |
| Blocked by the fact-check rail (share of all questions) | 0 | 0 |
| First draft passed the citation check | 0.792 | None |
| Seconds per question (mean) | 12.902 | 5.033 |
| Seconds per question (95th percentile) | 18.39 | 7.67 |
| Model calls per question | 5.792 | 1 |
| Tool calls per question | 3.417 | 0 |
| Tokens per question | 8599.625 | 1375.083 |

| Question type | agent: fully correct | workflow: fully correct |
|---|---|---|
| single | 1 (n=10) | 0.9 (n=10) |
| multi | 1 (n=6) | 0.667 (n=6) |
| cross | 1 (n=4) | 0 (n=4) |
