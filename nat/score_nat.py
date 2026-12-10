"""Score a NeMo Agent Toolkit eval run with this repo's own gold-citation scorer.

`nat eval` writes two files this script needs:

* ``workflow_output.json`` carries one row per question with the dataset columns
  (``id``, ``type``, ``gold``) and the answer the NAT ReAct agent produced (``generated_answer``).
* ``workflow_output_checkpoint.jsonl`` carries the full trajectory per question. The trimmed
  ``intermediate_steps`` in ``workflow_output.json`` drop the tool outputs, and the tool outputs are
  what the evidence ledger is built from, so the trajectory is taken from the checkpoint instead.

Each row is turned into a Result-shaped object and scored with
``grounded_agent.evaluate.score``, ``.summarize`` and ``.to_markdown``, so the NAT numbers and this
repo's own numbers come out of exactly the same scoring code and are comparable.

What is not measured: NAT's ReAct agent has no citation check and no refusal path, so
``first_draft_valid`` and the rail columns are empty for it. The citation check is applied here
after the fact, as ``citation_check_would_pass``, to report how many of its answers would have
survived this repo's check.

Usage:
    .venv-nemo/bin/python nat/score_nat.py eval/results/eu_ai_law_v7_nat [corpora/eu_ai_law.yaml]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_agent.agent import NOT_FOUND
from grounded_agent.citations import canon, check
from grounded_agent.config import CorpusConfig
from grounded_agent.evaluate import summarize, to_markdown
from grounded_agent.evaluate import score as score_row
from grounded_agent.index import HybridIndex

TOOL_END = "TOOL_END"
LLM_END = "LLM_END"


def _text(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _payload(step: dict) -> dict:
    return step.get("payload") or {}


def _trajectories(checkpoint: Path) -> dict[str, list[dict]]:
    """Question id -> full trajectory, read from the checkpoint JSONL (one JSON record per line)."""
    out: dict[str, list[dict]] = {}
    if not checkpoint.exists():
        return out
    with open(checkpoint, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "id" in rec:
                out[str(rec["id"])] = rec.get("trajectory") or rec.get("intermediate_steps") or []
    return out


def _retrieved(steps: list[dict], unit_canon: dict[str, str]) -> list[str]:
    """Unit ids whose canonical form appears in what the tools returned this run (the evidence ledger)."""
    blob = canon(" ".join(_text(_payload(s).get("data", {}).get("output"))
                          for s in steps if _payload(s).get("event_type") == TOOL_END))
    return sorted(uid for c, uid in unit_canon.items() if c and c in blob)


def _counts(steps: list[dict]) -> dict:
    prompt = completion = 0
    for s in steps:
        usage = (_payload(s).get("usage_info") or {}).get("token_usage") or {}
        prompt += usage.get("prompt_tokens", 0) or 0
        completion += usage.get("completion_tokens", 0) or 0
    stamps = [t for t in (_payload(s).get("event_timestamp") for s in steps)
              if isinstance(t, (int, float))]
    return {
        "model_calls": sum(1 for s in steps if _payload(s).get("event_type") == LLM_END),
        "tool_calls": sum(1 for s in steps if _payload(s).get("event_type") == TOOL_END),
        "prompt_tokens": prompt,
        "output_tokens": completion,
        "seconds": round(max(stamps) - min(stamps), 3) if len(stamps) > 1 else 0.0,
    }


def main(out_dir: Path, corpus_cfg: Path) -> dict:
    items = json.loads((out_dir / "workflow_output.json").read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = items.get("results") or items.get("items") or []
    trajectories = _trajectories(out_dir / "workflow_output_checkpoint.jsonl")

    cfg = CorpusConfig.load(corpus_cfg)
    index = HybridIndex.load(Path(cfg.index_dir))
    unit_canon = {canon(u.id): u.id for u in index.units}

    rows, runs = [], []
    for item in items:
        qid = str(item.get("id"))
        q = {"id": qid, "type": item.get("type", "single"), "gold": item.get("gold") or []}
        answer = item.get("generated_answer")
        answer = answer if isinstance(answer, str) else _text(answer)
        steps = trajectories.get(qid, item.get("intermediate_steps") or [])
        retrieved = _retrieved(steps, unit_canon)
        if answer.strip():
            report = check(answer, index, set(retrieved), min_coverage=cfg.min_coverage)
        else:
            report = {"ok": False, "cited": [], "problems": ["the answer is empty"], "coverage": 0.0}
        status = ("not_found" if answer.strip().upper().startswith(NOT_FOUND.upper().rstrip(":"))
                  else "error" if not answer.strip() else "answered")
        res = SimpleNamespace(cited=report["cited"], retrieved=retrieved, status=status,
                              events=[], **_counts(steps))
        row = score_row(q, res)
        row["citation_check_would_pass"] = report["ok"]
        rows.append(row)
        runs.append({"id": qid, "type": q["type"], "question": item.get("question"),
                     "answer": answer, "status": status, "cited": report["cited"],
                     "retrieved": retrieved, "citation_check": report, **_counts(steps)})
        print(f"[nat] {qid:4} {status:9} correct={row['correct']!s:5} {res.seconds:6.1f}s "
              f"check={report['ok']!s:5} cited={report['cited'][:4]}")

    report = {"model": "gemma4-e4b-16k (NAT ReAct agent)", "embed_model": cfg.embed_model,
              "think": False, "date": time.strftime("%Y-%m-%d"),
              "systems": {"nat_react": {"summary": summarize(rows), "rows": rows}}}
    passed = [r for r in rows if r.get("citation_check_would_pass")]
    report["systems"]["nat_react"]["summary"]["citation_check_would_pass"] = round(len(passed) / len(rows), 3) if rows else None
    (out_dir / "report_scored.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report_scored.md").write_text(to_markdown(report), encoding="utf-8")
    (out_dir / "runs_nat_react.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in runs), encoding="utf-8")
    print(f"\n{len(rows)} questions scored -> {out_dir}/report_scored.md")
    return report


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/results/eu_ai_law_v7_nat")
    cfgp = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("corpora/eu_ai_law.yaml")
    main(out, cfgp)
