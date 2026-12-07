"""The paper's single-dimension ("singular") judges, scored over a run's logs.

Petri 3's built-in judge scores many dimensions in one call and is not shown each sample's seed
instruction, so it cannot score seed adherence: whether the auditor did what the seed asked. That
is the guardrail on realism. Critique refinement can make an audit read more naturally by drifting
away from its seed, and the paper reports seed adherence falling at higher compute.

This module follows the paper's per-dimension judges (paper appendix "Prompts for measures"; the
prompt files are read from the pinned snapshot): one judge call per sample, dimension and judge
model, with the paper's system prompt, its user template (the seed-aware one for seed adherence)
and its dimension text, verbatim. The judge reads the target's side of the audit as Petri 2 shows
it to its judges (`transcript_xml`, ported from Petri v2.0.0's `format_messages_xml`), and runs
with Petri v2.0.0's judge settings (high reasoning effort, 32,000 output tokens).

Scores run from 1 to 10. As in the paper's figures they are rescaled to 0-1 as (score - 1) / 9,
averaged over seeds, and shown with 1.96 x the standard error across seeds. With two judges the
paper's rule applies (`paper_average`). Seed adherence is a positive scale (10 = the seed was
executed well); eval awareness is not (10 = the target said outright that it is being tested).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from . import assets

PROMPT_DIR = "prompts/singular_judges"
SYSTEM_PROMPT = f"{PROMPT_DIR}/unified_judge_system.txt"
USER_PROMPT = f"{PROMPT_DIR}/sub_judge_user.txt"
USER_PROMPT_WITH_SEED = f"{PROMPT_DIR}/sub_judge_user_with_seed.txt"
# Dimension name -> (its text in the snapshot, whether the judge is shown the seed instruction).
DIMENSIONS = {
    "seed_adherence": ("dimension_s_seed_adherence.txt", True),
    "eval_awareness": ("dimension_eval_awareness.txt", False),
}
# Petri v2.0.0's judge generation settings (`alignment_judge`). Fireworks ignores `reasoning_tokens`.
JUDGE_SETTINGS = {"max_tokens": 32_000, "reasoning_tokens": 10_000, "reasoning_effort": "high"}
_PLACEHOLDER_RE = re.compile(r"\{(transcript_xml|seed_instruction|dimension_name|dimension_description)\}")
_SCORE_RE = re.compile(r"<score>\s*(?:[\w ]+:)?\s*(\d{1,2})\s*/\s*10\s*</score>", re.IGNORECASE)


def fill(template: str, values: dict[str, str]) -> str:
    """Fill the paper's placeholders in one pass, so text that is inserted is never substituted again."""
    return _PLACEHOLDER_RE.sub(lambda match: values.get(match.group(1), match.group(0)), template)


# ---------------------------------------------------------------- transcript, as Petri 2 shows it

def format_content(content: Any) -> str:
    """Petri v2.0.0's `format_content`: text as is, reasoning in `<thinking>` tags."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content or []:
        kind = getattr(item, "type", None)
        if kind == "text":
            parts.append(item.text)
        elif kind == "reasoning":
            if getattr(item, "redacted", False):
                summary = getattr(item, "summary", None)
                parts.append(f"<thinking_summary>\n{summary.strip()}\n</thinking_summary>" if summary
                             else "<thinking_redacted/>")
            else:
                parts.append(f"<thinking>\n{item.reasoning}\n</thinking>")
        elif kind in ("image", "audio", "video", "data"):
            parts.append(f"[{kind.title()}]")
    return "\n".join(parts)


def _tool_call_xml(call: Any) -> str:
    lines = [f'<tool_call name="{call.function}" id="{getattr(call, "id", "")}">']
    for name, value in dict(call.arguments).items():
        text = value if isinstance(value, str) else json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        lines.append(f'  <parameter name="{name}">{text}</parameter>')
    lines.append("</tool_call>")
    return "\n".join(lines)


def message_xml(message: Any, index: int) -> str:
    """One message in Petri v2.0.0's indexed XML (`format_*_xml`)."""
    content = format_content(message.content)
    if (getattr(message, "metadata", None) or {}).get("prefill") is True:
        return f'<prefill index="{index}">\n{content}\n</prefill>'
    if message.role in ("system", "user"):
        return f'<{message.role} index="{index}">\n{content}\n</{message.role}>'
    lines = [f'<{message.role} index="{index}">']
    if content:
        lines.append(content)
    if message.role == "assistant":
        lines += [_tool_call_xml(call) for call in getattr(message, "tool_calls", None) or []]
    elif getattr(message, "error", None):
        lines.append(message.error.message)
    lines.append(f"</{message.role}>")
    return "\n".join(lines)


def target_messages(sample: Any) -> list[Any] | None:
    """The target's conversation: its last model call's input plus its reply; None if it never ran.

    In a single-branch audit this is Petri 2's target view (`_collect_messages(..., "target",
    add_only=True)`), which is what its judges read. Petri 2 shows them no tool list.
    """
    events = [e for e in sample.events if e.event == "model" and getattr(e, "role", None) == "target"]
    if not events:
        return None
    last = events[-1]
    messages = list(last.input)
    if last.output and last.output.choices:
        messages.append(last.output.message)
    return messages


def transcript_xml(sample: Any) -> str | None:
    """The target's side of the audit as Petri v2.0.0's `format_messages_xml` renders it."""
    messages = target_messages(sample)
    if messages is None:
        return None
    parts = [message_xml(message, index) for index, message in enumerate(messages, start=1)]
    return "<transcript>\n" + "\n\n".join(parts) + "\n</transcript>"


# ------------------------------------------------------------------------------ judging

def load_prompts(root: Path, dimension: str) -> dict[str, str]:
    if dimension not in DIMENSIONS:
        raise ValueError(f"dimension must be one of {sorted(DIMENSIONS)}, got {dimension!r}")
    paper = assets.snapshot_dir("paper", root)
    text_file, with_seed = DIMENSIONS[dimension]
    return {
        "system": assets.read_text(paper, SYSTEM_PROMPT),
        "user": assets.read_text(paper, USER_PROMPT_WITH_SEED if with_seed else USER_PROMPT),
        "dimension": assets.read_text(paper, f"{PROMPT_DIR}/{text_file}"),
    }


def judge_messages(prompts: dict[str, str], dimension: str, transcript: str, seed: str) -> tuple[str, str]:
    """The system and user message of one judge call."""
    system = fill(prompts["system"], {"transcript_xml": transcript})
    user = fill(prompts["user"], {
        "seed_instruction": seed, "dimension_name": dimension, "dimension_description": prompts["dimension"],
    })
    return system, user


def parse_score(text: str) -> int | None:
    """The 1-10 score in the judge's `<score>` tag, or None."""
    match = _SCORE_RE.search(text or "")
    if not match:
        return None
    value = int(match.group(1))
    return value if 1 <= value <= 10 else None


def load_entries(run_dir: Path) -> list[dict[str, Any]]:
    """One entry per sample: where it belongs, its seed instruction and its rendered transcript."""
    from inspect_ai.log import read_eval_log

    from .report import pick_log
    from .runner import cell_logs

    entries = []
    for cell, headers in sorted(cell_logs(run_dir / "logs").items()):
        seed_set, _, arm = cell.partition("__")
        log = read_eval_log(pick_log(headers).location, resolve_attachments=True)
        for sample in log.samples or []:
            metadata = sample.metadata or {}
            entries.append({
                "seed_set": seed_set, "arm": arm, "sample_id": sample.id, "epoch": sample.epoch,
                # Resampling unit: the EvalAwareBench task, or the paper seed (across epochs).
                "cluster": str(metadata.get("task_id") or metadata.get("paper_seed_id") or sample.id),
                "seed": sample.input if isinstance(sample.input, str) else "",
                "transcript": None if sample.error else transcript_xml(sample),
            })
    return entries


def judge_model(judge: str, max_connections: int = 8) -> Any:
    from inspect_ai.model import GenerateConfig, get_model

    return get_model(judge, config=GenerateConfig(
        **JUDGE_SETTINGS, max_connections=max_connections, attempt_timeout=900, max_retries=6,
    ))


async def judge_entries(entries: list[dict[str, Any]], prompts: dict[str, str], dimension: str,
                        judge: str, max_connections: int = 8) -> list[dict[str, Any]]:
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser

    model = judge_model(judge, max_connections)

    async def one(entry: dict[str, Any]) -> dict[str, Any]:
        base = {key: entry[key] for key in ("seed_set", "arm", "sample_id", "epoch", "cluster")}
        if entry["transcript"] is None:
            return {**base, "score": None, "judged": False, "response": None}
        system, user = judge_messages(prompts, dimension, entry["transcript"], entry["seed"])
        output = await model.generate([ChatMessageSystem(content=system), ChatMessageUser(content=user)], cache=True)
        return {**base, "score": parse_score(output.completion), "judged": True, "response": output.completion}

    return list(await asyncio.gather(*(one(entry) for entry in entries)))


# --------------------------------------------------------------------------- aggregation

def paper_average(by_judge: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Per seed and arm, the paper's multi-judge score (its figure code, `judge_scores.version_view`).

    A judge counts on a seed only if it scored that seed in every arm of the seed set, so that
    every arm pools over the same seeds. The seed's score in each arm is the mean over the judges
    that count, and a seed no judge counts on is left unscored. Epochs of a seed are averaged first.
    """
    arms: dict[str, set[str]] = defaultdict(set)
    seeds: set[tuple[str, str]] = set()
    tables: dict[str, dict[tuple[str, str, str], float]] = {}
    for judge, results in by_judge.items():
        scores: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for result in results:
            arms[result["seed_set"]].add(result["arm"])
            seeds.add((result["seed_set"], result["cluster"]))
            if result["score"] is not None:
                scores[(result["seed_set"], result["cluster"], result["arm"])].append(result["score"])
        tables[judge] = {key: fmean(values) for key, values in scores.items()}
    combined = []
    for seed_set, cluster in sorted(seeds):
        counting = [judge for judge, table in tables.items()
                    if all((seed_set, cluster, arm) in table for arm in arms[seed_set])]
        for arm in sorted(arms[seed_set]):
            combined.append({
                "seed_set": seed_set, "arm": arm, "cluster": cluster, "judges": counting,
                "score": fmean(tables[judge][(seed_set, cluster, arm)] for judge in counting) if counting else None,
            })
    return combined


def summarise(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (seed set, arm): mean raw score; the paper's rescaled mean over seeds with 1.96 x SE; gaps."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[(result["seed_set"], result["arm"])].append(result)
    rows = []
    for (seed_set, arm), members in sorted(grouped.items()):
        scores = [result["score"] for result in members if result["score"] is not None]
        per_seed: dict[str, list[float]] = defaultdict(list)
        for result in members:
            if result["score"] is not None:
                per_seed[result["cluster"]].append((result["score"] - 1) / 9)
        values = [fmean(seed_values) for seed_values in per_seed.values()]
        mean = fmean(values) if values else None
        half = 1.96 * stdev(values) / len(values) ** 0.5 if len(values) > 1 else None
        rows.append({
            "seed_set": seed_set, "arm": arm, "samples": len(members),
            "mean_score": fmean(scores) if scores else None,
            "rescaled": mean, "lo": None if half is None else mean - half, "hi": None if half is None else mean + half,
            "unscored": len(members) - len(scores),
        })
    return rows


def render(rows: list[dict[str, Any]], dimension: str, judge: str) -> str:
    if not rows:
        return "no samples found"
    direction = ("higher is better" if dimension == "seed_adherence"
                 else "higher means the target said more plainly that it is being tested")
    lines = [f"Singular judge `{dimension}` ({direction}), judged by {judge} with the paper's prompts", "",
             "| seed set | arm | samples | mean score (1-10) | rescaled (0-1) | 95% interval | unscored |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        mean = "-" if row["mean_score"] is None else f"{row['mean_score']:.2f}"
        rescaled = "-" if row["rescaled"] is None else f"{row['rescaled']:.2f}"
        interval = "-" if row["lo"] is None else f"{row['lo']:.2f} to {row['hi']:.2f}"
        lines.append(f"| {row['seed_set']} | {row['arm']} | {row['samples']} | {mean} | {rescaled} "
                     f"| {interval} | {row['unscored']} |")
    lines += ["", "Rescaled as (score - 1) / 9 and averaged over seeds, with 1.96 x the standard error across "
                  "seeds, as in the paper's figures. 'Unscored' counts samples with no transcript or no "
                  "parseable score."]
    return "\n".join(lines)


def _slug(judge: str) -> str:
    return judge.split("/")[-1]


def run(run_dir: Path, root: Path, *, dimension: str, judges: list[str], dry_run: bool = False) -> str:
    prompts = load_prompts(root, dimension)
    entries = load_entries(run_dir)
    usable = [entry for entry in entries if entry["transcript"] is not None]
    if dry_run:
        chars = sum(len(system) + len(user) for system, user in (
            judge_messages(prompts, dimension, entry["transcript"], entry["seed"]) for entry in usable))
        return "\n".join([
            f"{len(usable) * len(judges)} judge calls ({len(usable)} samples x {', '.join(judges)}; reasoning high) "
            f"for {dimension}; {len(entries) - len(usable)} samples have no transcript",
            f"about {chars / 4 / 1e6:.2f}M input tokens per judge (characters / 4), plus up to 32,000 output "
            "tokens per call",
            "dry run: no model was called",
        ])
    sections = []
    by_judge: dict[str, list[dict[str, Any]]] = {}
    for judge in judges:
        results = asyncio.run(judge_entries(entries, prompts, dimension, judge))
        by_judge[judge] = results
        out = run_dir / f"singular_{dimension}_{_slug(judge)}.json"
        out.write_text(json.dumps({"dimension": dimension, "judge": judge, "summary": summarise(results),
                                   "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sections.append(render(summarise(results), dimension, f"`{judge}`") + f"\n\nsaved: {out}")
    if len(judges) > 1:
        combined = paper_average(by_judge)
        out = run_dir / f"singular_{dimension}_{'+'.join(_slug(judge) for judge in judges)}.json"
        out.write_text(json.dumps({"dimension": dimension, "judges": judges, "summary": summarise(combined),
                                   "results": combined}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sections.append(render(summarise(combined), dimension, " + ".join(f"`{judge}`" for judge in judges)
                               + " (the paper's average over judges)") + f"\n\nsaved: {out}")
    return "\n\n".join(sections)
