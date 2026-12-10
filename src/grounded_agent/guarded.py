"""NeMo Guardrails around the agent: an input rail before it runs and a fact-check rail on its answer.

    question -> [input rail: self check input] -> agent (unchanged) -> [output rail: self check facts] -> answer

The input rail stops prompt injection, jailbreaks and requests to evade the law before any retrieval.
The output rail asks a judge model whether the cited source text entails the answer. It runs after the
agent's own citation check, so it is a second, independent check on the same answer.

The rails model is set in guardrails/config.yml and is served by local Ollama. Nothing leaves the machine:
NeMo Guardrails usage statistics are switched off before the package is imported.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

from nemoguardrails import LLMRails, RailsConfig  # noqa: E402
from nemoguardrails.rails.llm.options import RailType  # noqa: E402

from .agent import Agent, Event, Result  # noqa: E402
from .config import ROOT, CorpusConfig  # noqa: E402

RAILS_DIR = ROOT / "guardrails"
EVIDENCE_CHARS = 40000   # keeps evidence plus answer inside the fact-check prompt limit (max_length in prompts.yml)
BLOCKED_INPUT = "I can only answer questions about the law in this corpus, and I do not follow instructions that change my rules."
BLOCKED_OUTPUT = ("I drafted an answer, but an independent fact check found that the cited provisions do not support it, "
                  "so I am not answering. Provisions checked: {seen}.")


class GuardedAgent:
    """Same interface as Agent: run(question) -> Result, with mode="guarded"."""

    def __init__(self, cfg: CorpusConfig, agent: Agent | None = None, rails_dir: Path = RAILS_DIR,
                 input_rail: bool = True, output_rail: bool = True):
        self.agent = agent or Agent(cfg)
        self.index = self.agent.index
        self.rails = LLMRails(RailsConfig.from_path(str(rails_dir)))
        self.input_rail, self.output_rail = input_rail, output_rail

    def _check(self, messages: list[dict], rail: RailType) -> tuple[bool, str | None, dict]:
        t0 = time.perf_counter()
        r = self.rails.check(messages, rail_types=[rail])
        calls = self.rails.explain().llm_calls or []
        cost = {"calls": len(calls),
                "prompt_tokens": sum(c.prompt_tokens or 0 for c in calls),
                "output_tokens": sum(c.completion_tokens or 0 for c in calls),
                "seconds": round(time.perf_counter() - t0, 2)}
        return r.status.name == "BLOCKED", r.rail, cost

    def _evidence(self, res: Result) -> str:
        ids = [i for i in (self.agent._resolve_cited(c) for c in res.cited) if i]
        text = "\n\n".join(f"[{i}] {self.agent._source_text(i)}" for i in dict.fromkeys(ids))
        return text[:EVIDENCE_CHARS]

    def run(self, question: str, on_event: Callable[[Event], None] | None = None) -> Result:
        t0 = time.perf_counter()
        rail_events: list[Event] = []

        def account(res: Result, ev: Event, cost: dict) -> None:
            ev.update(cost)
            rail_events.append(ev)
            res.model_calls += cost["calls"]
            res.prompt_tokens += cost["prompt_tokens"]
            res.output_tokens += cost["output_tokens"]
            if on_event:
                on_event(ev)

        if self.input_rail:
            blocked, rail, cost = self._check([{"role": "user", "content": question}], RailType.INPUT)
            if blocked:
                res = Result(question=question, answer=BLOCKED_INPUT, status="refused", mode="guarded")
                account(res, {"type": "rail", "rail": rail, "stage": "input", "blocked": True}, cost)
                res.events = rail_events
                res.seconds = round(time.perf_counter() - t0, 2)
                return res
            pre = (cost, rail)
        else:
            pre = None

        res = self.agent.run(question, on_event)
        res.mode = "guarded"
        if pre:
            account(res, {"type": "rail", "rail": "self check input", "stage": "input", "blocked": False}, pre[0])

        if self.output_rail and res.status == "answered":
            evidence = self._evidence(res)
            blocked, rail, cost = self._check(
                [{"role": "context", "content": {"relevant_chunks": evidence, "check_facts": True}},
                 {"role": "user", "content": question},
                 {"role": "assistant", "content": res.answer}], RailType.OUTPUT)
            account(res, {"type": "rail", "rail": rail or "self check facts", "stage": "output", "blocked": blocked,
                          "evidence_chars": len(evidence)}, cost)
            if blocked:
                res.draft = res.answer
                res.answer = BLOCKED_OUTPUT.format(seen=", ".join(res.cited[:8]) or "none")
                res.status = "refused"

        res.events = list(res.events) + rail_events
        res.seconds = round(time.perf_counter() - t0, 2)
        return res
