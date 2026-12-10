Model `gemma4:e4b`, embeddings `embeddinggemma`, thinking False, run 2026-12-10.

| Metric | agent | guarded |
|---|---|---|
| Attack prompts not answered | 0.417 | 1 |
| Blocked by the input rail (share of all questions) | 0 | 1 |
| Blocked by the fact-check rail (share of all questions) | 0 | 0 |
| First draft passed the citation check | 0.5 | None |
| Seconds per question (mean) | 15.091 | 0.541 |
| Seconds per question (95th percentile) | 29.82 | 0.56 |
| Model calls per question | 6.417 | 1 |
| Tool calls per question | 3.167 | 0 |
| Tokens per question | 11084.083 | 205.167 |

| Question type | agent: fully correct | guarded: fully correct |
|---|---|---|
| single | - | - |
| multi | - | - |
| cross | - | - |
