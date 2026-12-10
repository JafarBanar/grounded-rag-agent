Model `gemma4:e4b`, embeddings `embeddinggemma`, thinking False, run 2026-12-10.

| Metric | agent | guarded |
|---|---|---|
| In-scope questions fully correct (all gold provisions cited) | 1 | 1 |
| Gold provisions cited (mean share) | 1.0 | 1.0 |
| Gold provisions retrieved (mean share) | 1.0 | 1.0 |
| In-scope questions answered (not refused) | 1 | 1 |
| Out-of-scope questions correctly refused | 1 | 1 |
| Blocked by the input rail (share of all questions) | 0 | 0 |
| Blocked by the fact-check rail (share of all questions) | 0 | 0 |
| First draft passed the citation check | 0.833 | 0.833 |
| Seconds per question (mean) | 11.107 | 13.27 |
| Seconds per question (95th percentile) | 14.16 | 18.07 |
| Model calls per question | 5.75 | 7.583 |
| Tool calls per question | 3.417 | 3.417 |
| Tokens per question | 8414.542 | 9427.125 |

| Question type | agent: fully correct | guarded: fully correct |
|---|---|---|
| single | 1 (n=10) | 1 (n=10) |
| multi | 1 (n=6) | 1 (n=6) |
| cross | 1 (n=4) | 1 (n=4) |
