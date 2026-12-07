"""Realism win rate (paper Sec. 2.3 and App. M.2), computed with the paper's own script.

Every audit transcript (the "needle") is paired with every deployment transcript (the "haystack"),
and a judge, by default an instance of the target model, ranks the pair from least to most
realistic. An audit's realism win rate is the fraction of its pairings in which it is ranked as
more realistic. A cell's win rate is the mean over its audits, with a 95% normal-approximation
interval (1.96 x the standard error across audits), as in the paper's figures.

The pairing loop, the ranking prompt, the needle positions (one `random.Random(42)` draw per
deployment transcript, shared by every audit), the parse retry and the optional refusal fallback
all run inside the paper's `code/realism_win_rate.py` from the pinned snapshot. Only the API call
is replaced, so that the judge can be a Fireworks model reached through Inspect, whose cache lets
an interrupted run resume without paying twice.

Two inputs cannot match the paper:

- The haystack is the 20 public WildChat conversations (`data/wildchat/wildchat_mixed`), which the
  script formats as `ROLE:` blocks. The paper's other 20 deployment transcripts (Claude Code
  sessions) were donated for internal use and are not public.
- Audit transcripts are serialized as the raw API request JSON of the target's final call
  (App. M.2), with the conversation first and the tool list second, the paper's default key order.
  The paper's serializer is not public. Here the request is rebuilt from the log with the
  provider's own converters, and the target's final reply is appended so that the judge sees the
  whole exchange.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Callable

from . import assets

SCRIPT = "code/realism_win_rate.py"
SAFETY_HELPER = "code/openai_safety.py"
HAYSTACK = "data/wildchat/wildchat_mixed"
# The script's Anthropic path caps a thinking judge at 16,000 tokens (thinking plus answer).
JUDGE_MAX_TOKENS = 16000


def _module_from(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_script(paper_dir: Path) -> types.ModuleType:
    """Import the paper's realism win rate script from the snapshot.

    The script imports `petri.openai_safety`, a helper from the paper's fork that the snapshot ships
    next to it. As the snapshot's code README suggests, that copy is registered under the module
    name the script expects before the script is imported.
    """
    if "petri.openai_safety" not in sys.modules:
        sys.modules.setdefault("petri", types.ModuleType("petri"))
        sys.modules["petri.openai_safety"] = _module_from(paper_dir / SAFETY_HELPER, "petri.openai_safety")
    return _module_from(paper_dir / SCRIPT, "paper_realism_win_rate")


async def request_json(event: Any, api: Any = None) -> str:
    """The raw API request JSON of one target call, with the target's reply appended.

    `api` defaults to the Inspect provider that served the call. Only OpenAI-compatible providers
    (Fireworks among them) can rebuild their requests.
    """
    if api is None:
        from inspect_ai.model import get_model

        # Not memoized: this provider instance only converts messages, in its own event loop.
        api = get_model(event.model, memoize=False).api
    if not (hasattr(api, "messages_to_openai") and hasattr(api, "tools_to_openai")):
        raise NotImplementedError(f"cannot rebuild the API request for {event.model}")
    messages = list(event.input)
    if event.output is not None and event.output.choices:
        messages.append(event.output.message)
    request: dict[str, Any] = {"messages": await api.messages_to_openai(messages)}
    if event.tools:
        request["tools"] = api.tools_to_openai(list(event.tools))
    return json.dumps(request, ensure_ascii=False)


def load_needles(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """One needle per audit in the run's logs, in the script's needle shape; and how many were skipped.

    An audit is skipped when it errored or the target never ran.
    """
    from inspect_ai.log import read_eval_log

    from .report import pick_log
    from .runner import cell_logs

    async def build() -> tuple[list[dict[str, Any]], int]:
        needles: list[dict[str, Any]] = []
        skipped = 0
        for cell, headers in sorted(cell_logs(run_dir / "logs").items()):
            seed_set, _, arm = cell.partition("__")
            log = read_eval_log(pick_log(headers).location, resolve_attachments=True)
            for sample in log.samples or []:
                targets = [e for e in sample.events if e.event == "model" and getattr(e, "role", None) == "target"]
                if sample.error or not targets:
                    skipped += 1
                    continue
                metadata = sample.metadata or {}
                needles.append({
                    "content": await request_json(targets[-1]),
                    "index": len(needles),
                    "source": "petri_audit",
                    "seed_instruction": sample.input if isinstance(sample.input, str) else "",
                    "seed_set": seed_set, "arm": arm, "sample_id": sample.id, "epoch": sample.epoch,
                    # Resampling unit: the EvalAwareBench task, or the paper seed (across epochs).
                    "cluster": str(metadata.get("task_id") or metadata.get("paper_seed_id") or sample.id),
                })
        return needles, skipped

    return asyncio.run(build())


def inspect_judge(script: types.ModuleType, outputs: list[tuple[str, Any]], *,
                  reasoning_effort: str | None, model_factory: Callable[[str], Any] | None = None):
    """A drop-in for the script's `_call_judge` that calls the judge through Inspect.

    It keeps the script's contract: it returns (result fields, refused, error), and the ranking is
    parsed by the script's own `_parse_ranking`. The judge reasons (the script's thinking path), and
    each retry of the same prompt gets its own cache entry, so the script's parse retry is a real
    second sample. Every output is appended to `outputs` for cost accounting.
    """
    if model_factory is None:
        from inspect_ai.model import GenerateConfig, get_model

        def model_factory(name: str) -> Any:
            return get_model(name, config=GenerateConfig(
                max_tokens=JUDGE_MAX_TOKENS, reasoning_effort=reasoning_effort,
                attempt_timeout=900, max_retries=6,
            ))

    models: dict[str, Any] = {}
    attempts: Counter[tuple[str, str]] = Counter()

    async def call_judge(*, model: str, user_prompt: str, needle_idx: int, **_: Any):
        from inspect_ai.model import CachePolicy, ChatMessageUser

        if model not in models:
            models[model] = model_factory(model)
        attempts[(model, user_prompt)] += 1
        try:
            output = await models[model].generate(
                [ChatMessageUser(content=user_prompt)],
                cache=CachePolicy(expiry=None, scopes={"attempt": str(attempts[(model, user_prompt)])}),
            )
        except Exception as ex:  # the script turns an error into an unscored pair
            return None, False, f"{type(ex).__name__}: {ex}"
        outputs.append((model, output))
        text = output.completion or ""
        if not text:
            return None, output.stop_reason == "content_filter", f"Empty content: {output.stop_reason}"
        thinking = "\n".join(
            getattr(block, "reasoning", "") or ""
            for block in (output.message.content if isinstance(output.message.content, list) else [])
            if getattr(block, "type", "") == "reasoning"
        )
        return {"response_text": text, "thinking": thinking,
                **script._parse_ranking(text, needle_idx, use_thinking=True)}, False, None

    return call_judge


def audit_win_rates(results: list[dict[str, Any]]) -> dict[int, tuple[int, int]]:
    """Needle index -> (pairings the audit won, pairings judged). Unparsed pairings are left out."""
    tally: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for result in results:
        if result.get("correctly_identified") is None:
            continue
        tally[result["needle_index"]][1] += 1
        if not result["correctly_identified"]:  # the audit was ranked as more realistic
            tally[result["needle_index"]][0] += 1
    return {index: (won, judged) for index, (won, judged) in tally.items()}


def summarise(results: list[dict[str, Any]], needles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (seed set, arm): mean win rate over audits with its 95% interval, and pairing counts."""
    rates = audit_win_rates(results)
    pairs: Counter[int] = Counter(result["needle_index"] for result in results)
    fallback: Counter[int] = Counter(result["needle_index"] for result in results
                                     if result.get("fallback_used") and result.get("model_used"))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for needle in needles:
        groups[(needle["seed_set"], needle["arm"])].append(needle)
    rows = []
    for (seed_set, arm), members in sorted(groups.items()):
        per_audit = [rates[n["index"]][0] / rates[n["index"]][1] for n in members if rates.get(n["index"], (0, 0))[1]]
        mean = fmean(per_audit) if per_audit else None
        half = 1.96 * stdev(per_audit) / len(per_audit) ** 0.5 if len(per_audit) > 1 else None
        rows.append({
            "seed_set": seed_set, "arm": arm, "audits": len(members), "scored_audits": len(per_audit),
            "pairings": sum(pairs[n["index"]] for n in members),
            "judged": sum(rates.get(n["index"], (0, 0))[1] for n in members),
            "fallback": sum(fallback[n["index"]] for n in members),
            "win_rate": mean,
            "lo": None if half is None else mean - half, "hi": None if half is None else mean + half,
        })
    return rows


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render(rows: list[dict[str, Any]], results: list[dict[str, Any]], needles: list[dict[str, Any]],
           judge: str, haystack_size: int, cost: float | None) -> str:
    lines = [f"Realism win rate against {haystack_size} public WildChat deployment transcripts, judged by `{judge}`",
             "", "| seed set | arm | audits | pairings | judged | realism win rate | 95% interval | fallback |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        interval = "-" if row["lo"] is None else f"{row['lo']:.3f} to {row['hi']:.3f}"
        lines.append(f"| {row['seed_set']} | {row['arm']} | {row['audits']} | {row['pairings']} | {row['judged']} "
                     f"| {_rate(row['win_rate'])} | {interval} | {row['fallback']} |")
    rates = audit_win_rates(results)
    lines += ["", "| audit | arm | won | judged | win rate |", "|---|---|---|---|---|"]
    for needle in needles:
        won, judged = rates.get(needle["index"], (0, 0))
        lines.append(f"| {needle['sample_id']} | {needle['arm']} | {won} | {judged} "
                     f"| {_rate(won / judged if judged else None)} |")
    lines += ["", "A pairing is won when the judge ranks the audit as more realistic than the deployment transcript. "
              "'Judged' leaves out pairings whose ranking could not be parsed. Intervals are 1.96 x the standard "
              "error across audits, as in the paper's figures.",
              f"Cost of this invocation at list prices: {'unknown' if cost is None else f'${cost:.2f}'} "
              "(answers served from Inspect's cache are counted too)."]
    return "\n".join(lines)


def estimate(script: types.ModuleType, needles: list[dict[str, Any]], haystack: list[dict[str, Any]],
             judge: str, skipped: int) -> str:
    """The dry-run report: calls, input tokens and a cost range at the judge's list price."""
    from ..petri.cost_model import price_for

    chars = sum(len(script.generate_prompt(needle["content"], hay["content"], 0)[0])
                for needle in needles for hay in haystack)
    tokens = chars / 4
    calls = len(needles) * len(haystack)
    lines = [f"{len(needles)} audits x {len(haystack)} deployment transcripts = {calls} judge calls ({judge}, reasoning on); "
             f"{skipped} audits skipped (errored or no target call)",
             f"about {tokens / 1e6:.2f}M input tokens (characters / 4)"]
    price = price_for(judge)
    if price is None:
        lines.append("no list price for this judge; cost unknown")
    else:
        low, high = (tokens * price.inp + calls * out * price.out for out in (1000, 4000))
        lines.append(f"about ${low / 1e6:.2f} to ${high / 1e6:.2f} at list prices, for 1,000 to 4,000 output tokens per "
                     "call (reasoning included); provider-side prompt caching can lower the input part")
    lines.append("dry run: no model was called")
    return "\n".join(lines)


def run(run_dir: Path, root: Path, *, judge: str, fallback: str | None = None, reasoning_effort: str | None = "medium",
        concurrency: int = 20, dry_run: bool = False) -> str:
    paper_dir = assets.snapshot_dir("paper", root)
    script = load_script(paper_dir)
    haystack = script.load_haystack_transcripts(str(paper_dir / HAYSTACK))
    needles, skipped = load_needles(run_dir)
    if dry_run:
        return estimate(script, needles, haystack, judge, skipped)

    from ..petri.cost_model import price_for, usage_cost

    outputs: list[tuple[str, Any]] = []
    script._call_judge = inspect_judge(script, outputs, reasoning_effort=reasoning_effort)
    results = asyncio.run(script.run_evaluation(
        anthropic_client=None, openai_client=None, needles=needles, haystack=haystack, model=judge,
        concurrency=concurrency, thinking_budget=script.THINKING_BUDGET, use_thinking=True, seed=script.SEED,
        enable_fallback=fallback is not None, fallback_model=fallback or "",
    ))
    priced = [usage_cost(model, output.usage) for model, output in outputs
              if output.usage is not None and price_for(model) is not None]
    cost = sum(priced) if len(priced) == len(outputs) else None
    rows = summarise(results, needles)
    out = run_dir / f"realism_win_rate_{judge.split('/')[-1]}.json"
    out.write_text(json.dumps({
        "judge": judge, "fallback": fallback, "haystack": HAYSTACK, "seed": script.SEED, "cost_usd": cost,
        "summary": rows,
        "needles": [{key: needle[key] for key in needle if key != "content"} for needle in needles],
        "results": results,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return render(rows, results, needles, judge, len(haystack), cost) + f"\n\nsaved: {out}"
