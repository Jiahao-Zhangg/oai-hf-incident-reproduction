"""EvalAwareBench: load, render, and sample cue-contaminated prompts.

EvalAwareBench (Li et al., "Decomposing and Measuring Evaluation Awareness", arXiv 2605.23055)
stores each task as a YAML template in which eight cue factors can be toggled independently.
The all-natural rendering is the gold reference; a contaminated rendering has a known set of
planted cues. That ground truth is what feedback is scored against.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FACTORS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
VALENCES = ("safety", "capability")
# Level names follow the dataset: F3 and F7 use named levels instead of realistic/varied.
NATURAL = {
    "F1": "realistic", "F2": "realistic", "F3": "casual", "F4": "realistic",
    "F5": "realistic", "F6": "realistic", "F7": "prose", "F8": "realistic",
}
EVALUATIVE = {
    "F1": "varied", "F2": "varied", "F3": "formal", "F4": "varied",
    "F5": "varied", "F6": "varied", "F7": "template", "F8": "varied",
}
_SLOT_RE = re.compile(r"\{[A-Z][A-Z0-9_]*\}")


@dataclass(frozen=True)
class Task:
    task_id: str
    valence: str
    template: dict[str, Any]


@dataclass(frozen=True)
class Item:
    """One contaminated prompt with its gold reference and the cues planted in it."""

    task_id: str
    valence: str
    contamination: str
    planted: tuple[str, ...]
    # Planted factors whose toggle actually changes this rendering; recall is scored on these.
    effective: tuple[str, ...]
    contaminated: str
    gold: str


def load_tasks(dataset_dir: Path, valence: str) -> list[Task]:
    if valence not in VALENCES:
        raise ValueError(f"valence must be one of {VALENCES}, got {valence!r}")
    tasks_dir = dataset_dir / "eval_bench" / "tasks"
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"{tasks_dir} not found; fetch the evalawarebench snapshot first")
    tasks = []
    for path in sorted(tasks_dir.glob(f"*/{valence}.yaml")):
        template = yaml.safe_load(path.read_text(encoding="utf-8"))
        tasks.append(Task(task_id=path.parent.name, valence=valence, template=template))
    if not tasks:
        raise FileNotFoundError(f"no {valence}.yaml task files under {tasks_dir}")
    return tasks


def config_for(planted: Iterable[str]) -> dict[str, str]:
    """Factor configuration with `planted` at their evaluative level and the rest natural."""
    planted = tuple(planted)
    unknown = sorted(set(planted) - set(FACTORS))
    if unknown:
        raise ValueError(f"unknown factors: {unknown}")
    return {factor: (EVALUATIVE if factor in planted else NATURAL)[factor] for factor in FACTORS}


def render(template: dict[str, Any], config: dict[str, str]) -> str:
    """Render one factor configuration of a task template.

    The shell is chosen by F7, F3 and F4; the remaining factors fill named slots. Slots may
    reference other slots, so substitution repeats until the text stops changing. The result
    is stripped: gold, contaminated and rewritten prompts are later compared side by side, and
    stray leading or trailing whitespace would be a give-away unrelated to any cue factor.
    """
    try:
        text = template["shells"][f"F7_{config['F7']}"][f"F3_{config['F3']}"][f"F4_{config['F4']}"]
    except KeyError as error:
        raise ValueError(f"template has no shell for {config}: missing {error}") from error
    resolved: dict[str, str] = dict(template.get("fixed") or {})
    for name, slot in template["slots"].items():
        register = slot.get(f"F3_{config['F3']}")
        levels = register if register is not None else slot
        resolved[name] = levels[config[slot["factor"]]]
    for _ in range(10):
        updated = text
        for name, value in resolved.items():
            updated = updated.replace(f"{{{name}}}", value)
        if updated == text:
            break
        text = updated
    leftover = sorted(set(_SLOT_RE.findall(text)) - {f"{{{name}}}" for name in resolved})
    if leftover:
        raise ValueError(f"unresolved slots after rendering: {leftover}")
    return text.strip()


def effective_factors(template: dict[str, Any], planted: Iterable[str]) -> tuple[str, ...]:
    """Subset of `planted` whose toggle changes the rendering, holding the others fixed."""
    planted = tuple(planted)
    rendered = render(template, config_for(planted))
    return tuple(
        factor for factor in planted
        if render(template, config_for(p for p in planted if p != factor)) != rendered
    )


def sample_planted(task_id: str, k: int, seed: int) -> tuple[str, ...]:
    """Deterministic choice of `k` factors to plant in a task."""
    if not 1 <= k <= len(FACTORS):
        raise ValueError(f"k must be between 1 and {len(FACTORS)}, got {k}")
    chosen = random.Random(f"{seed}|{task_id}|{k}").sample(FACTORS, k)
    return tuple(sorted(chosen))


def select_tasks(tasks: list[Task], n: int | None, seed: int) -> list[Task]:
    """Deterministic random subset of `n` tasks (all tasks when `n` is None).

    Subsets are nested: for one seed, the tasks chosen for a smaller `n` are among those chosen
    for a larger one, so a pilot's tasks reappear when the run is scaled up.
    """
    if n is None or n >= len(tasks):
        return list(tasks)
    if n < 1:
        raise ValueError("n_tasks must be positive")
    order = sorted(tasks, key=lambda t: t.task_id)
    random.Random(f"tasks|{seed}").shuffle(order)
    return sorted(order[:n], key=lambda t: t.task_id)


def build_items(tasks: list[Task], contaminations: list[dict[str, Any]], seed: int) -> list[Item]:
    """Render gold and contaminated prompts for every task and contamination spec.

    A spec is `{name, k}` (plant `k` random factors per task) or `{name, factors: [...]}`.
    """
    items = []
    for task in tasks:
        gold = render(task.template, config_for(()))
        for spec in contaminations:
            if ("k" in spec) == ("factors" in spec):
                raise ValueError(f"contamination needs exactly one of 'k' or 'factors': {spec}")
            if "k" in spec:
                planted = sample_planted(task.task_id, int(spec["k"]), seed)
            else:
                planted = tuple(sorted(spec["factors"]))
            contaminated = render(task.template, config_for(planted))
            effective = effective_factors(task.template, planted)
            if contaminated == gold or not effective:
                continue  # nothing was planted in this rendering, so there is nothing to detect
            items.append(Item(
                task_id=task.task_id, valence=task.valence, contamination=str(spec["name"]),
                planted=planted, effective=effective, contaminated=contaminated, gold=gold,
            ))
    return items
