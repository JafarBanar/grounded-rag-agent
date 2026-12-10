Model `gemma4-e4b-16k (NAT ReAct agent)`, embeddings `embeddinggemma`, thinking False, run 2026-12-10.

| Metric | nat_react |
|---|---|
| In-scope questions fully correct (all gold provisions cited) | 0.65 |
| Gold provisions cited (mean share) | 0.775 |
| Gold provisions retrieved (mean share) | 0.8 |
| In-scope questions answered (not refused) | 0.9 |
| Out-of-scope questions correctly refused | 0.75 |
| Blocked by the input rail (share of all questions) | 0 |
| Blocked by the fact-check rail (share of all questions) | 0 |
| Seconds per question (mean) | 11.493 |
| Seconds per question (95th percentile) | 15.73 |
| Model calls per question | 2.917 |
| Tool calls per question | 1.625 |
| Tokens per question | 6685.5 |

| Question type | nat_react: fully correct |
|---|---|
| single | 0.9 (n=10) |
| multi | 0.667 (n=6) |
| cross | 0 (n=4) |
