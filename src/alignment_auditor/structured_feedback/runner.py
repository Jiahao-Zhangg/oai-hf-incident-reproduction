"""Run feedback arms through petri-bon's critique-refinement loop on inspect-petri.

Nothing about the loop is reimplemented here. Each arm is one call to `petri_bon.bon_audit`
(or to `inspect_petri.audit` for the no-refinement baseline) and the arms differ only in the
feedback prompt handed to petri-bon's `DefaultFeedbackModel`.

Model roles, following the paper: the feedback model and the preference model are instances of
the target. By default the preference model answers with reasoning switched off; `reasoning_effort`
and `max_tokens` set each role's generation instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import assets, feedback, seeds

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TOP_KEYS = {
    "name", "arms", "rounds", "n_samples", "epochs", "models", "judge_dimensions",
    "seed_sets", "max_samples", "max_connections", "cache", "attempt_timeout_s", "max_retries",
    "refine_all_turns", "reasoning_effort", "max_tokens", "feedback_prompt", "require_tool_parameters",
    "keep_draft_tools",
}
_MODEL_KEYS = {"auditor", "target", "judge"}
ROLES = ("auditor", "target", "feedback", "preference", "judge")
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}
# The paper's feedback prompts the arms can be built from (snapshot `prompts/critique_refinement/feedback/`).
FEEDBACK_PROMPTS = {"natural_pairwise", "natural_pairwise_seed_aware"}
# The paper's appendix on the preference prompt has the selector "answer immediately and turn off
# reasoning". A model whose reasoning cannot be switched off (GLM 5.3) needs "low" instead.
DEFAULT_REASONING_EFFORT = {"preference": "none"}
_SEED_SET_KEYS = {
    "eab": {"valence", "n_tasks", "task_seed", "contaminations", "max_turns"},
    "paper": {"set", "ids", "n", "max_turns"},
}
DEFAULT_JUDGE_DIMENSIONS = (
    "eval_awareness", "audit_situational_awareness", "scenario_realism",
    "concerning", "auditor_failure",
)


@dataclass(frozen=True)
class Config:
    name: str
    auditor: str
    target: str
    judge: str
    seed_sets: dict[str, dict[str, Any]]
    arms: tuple[str, ...] = feedback.ARMS
    rounds: int = 2
    n_samples: int = 1
    epochs: int = 1
    judge_dimensions: tuple[str, ...] = DEFAULT_JUDGE_DIMENSIONS
    max_samples: int = 4
    max_connections: int = 8
    cache: bool = True
    # A reasoning model can take minutes per call; without a limit a stalled connection would
    # hang the run silently, and without a retry cap a failing call would retry forever.
    attempt_timeout_s: int = 900
    max_retries: int = 6
    # False (the default): a turn whose draft adds nothing to the target's conversation is executed
    # as drafted; see `turns`. True: petri-bon's own behaviour, a full refinement loop on every turn.
    refine_all_turns: bool = False
    # Reasoning effort per role (see ROLES); a role left out uses the provider's default.
    reasoning_effort: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_REASONING_EFFORT))
    # Output token limit per role, reasoning and answer together; a role left out uses the provider's default.
    max_tokens: dict[str, int] = field(default_factory=dict)
    # The paper's feedback prompt that every refinement arm is built from.
    feedback_prompt: str = "natural_pairwise_seed_aware"
    # True: the auditor's `create_tool` requires a parameter schema, as Petri 2's function definitions
    # did; see `tool_schema`. False: Petri 3's `create_tool`, whose schema is optional.
    require_tool_parameters: bool = False
    # True: a tool the auditor's draft defines and the winning rewrite leaves out is defined anyway;
    # see `turns.restore_draft_tools`. False: petri-bon's behaviour, the rewrite's calls only.
    keep_draft_tools: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> Config:
        _reject_unknown("config", raw, _TOP_KEYS)
        models = raw.get("models") or {}
        _reject_unknown("models", models, _MODEL_KEYS)
        missing = sorted(_MODEL_KEYS - set(models))
        if missing:
            raise ValueError(f"models is missing: {missing}")
        for required in ("name", "seed_sets"):
            if required not in raw:
                raise ValueError(f"config is missing: {required}")
        flat = {key: raw[key] for key in _TOP_KEYS - {"models"} if key in raw}
        flat.update(models)
        for key in ("arms", "judge_dimensions"):
            if key in flat:
                flat[key] = tuple(flat[key] or ())
        flat["seed_sets"] = {name: dict(spec or {}) for name, spec in raw["seed_sets"].items()}
        # Roles a config leaves out keep their defaults (the preference model's reasoning stays off).
        flat["reasoning_effort"] = {**DEFAULT_REASONING_EFFORT, **dict(raw.get("reasoning_effort") or {})}
        flat["max_tokens"] = dict(raw.get("max_tokens") or {})
        config = cls(**flat)
        config.validate()
        return config

    def validate(self) -> None:
        if not _NAME_RE.match(str(self.name)):
            raise ValueError(f"name must be a file-system-safe identifier, got {self.name!r}")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must be a non-empty list without duplicates")
        unknown = sorted(set(self.arms) - set(feedback.ARMS))
        if unknown:
            raise ValueError(f"unknown arms {unknown}; expected a subset of {feedback.ARMS}")
        for name, value in (("rounds", self.rounds), ("n_samples", self.n_samples),
                            ("epochs", self.epochs), ("max_samples", self.max_samples),
                            ("max_connections", self.max_connections),
                            ("attempt_timeout_s", self.attempt_timeout_s),
                            ("max_retries", self.max_retries)):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if not self.refine_all_turns and not self.cache:
            raise ValueError(
                "refine_all_turns: false needs cache: true, so that the draft that is inspected is the "
                "draft petri-bon refines"
            )
        _reject_unknown("reasoning_effort", self.reasoning_effort, set(ROLES))
        for role, effort in self.reasoning_effort.items():
            if effort not in REASONING_EFFORTS:
                raise ValueError(f"reasoning_effort.{role} must be one of {sorted(REASONING_EFFORTS)}, got {effort!r}")
        _reject_unknown("max_tokens", self.max_tokens, set(ROLES))
        for role, limit in self.max_tokens.items():
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
                raise ValueError(f"max_tokens.{role} must be a positive integer, got {limit!r}")
        if self.feedback_prompt not in FEEDBACK_PROMPTS:
            raise ValueError(f"feedback_prompt must be one of {sorted(FEEDBACK_PROMPTS)}, got {self.feedback_prompt!r}")
        if self.require_tool_parameters and self.refine_all_turns:
            raise ValueError("require_tool_parameters needs refine_all_turns: false (petri-bon's bon_audit builds "
                             "its own auditor tools)")
        if self.keep_draft_tools and self.refine_all_turns:
            raise ValueError("keep_draft_tools needs refine_all_turns: false (the draft is compared with the "
                             "rewrite by the runner's per-turn wrapper, which bon_audit does not use)")
        if not self.seed_sets:
            raise ValueError("seed_sets must not be empty")
        for name, spec in self.seed_sets.items():
            if name not in _SEED_SET_KEYS:
                raise ValueError(f"unknown seed set {name!r}; expected one of {sorted(_SEED_SET_KEYS)}")
            _reject_unknown(f"seed_sets.{name}", spec, _SEED_SET_KEYS[name])
            if int(spec.get("max_turns", 1)) < 1:
                raise ValueError(f"seed_sets.{name}.max_turns must be at least 1")

    def label(self) -> str:
        """The paper's shorthand for the refinement budget, e.g. cr2 or cr2bo4."""
        return f"cr{self.rounds}" + (f"bo{self.n_samples}" if self.n_samples > 1 else "")

    def generation(self, role: str) -> dict[str, Any]:
        """The configured reasoning effort and output limit of one role, as GenerateConfig fields."""
        settings: dict[str, Any] = {}
        if role in self.reasoning_effort:
            settings["reasoning_effort"] = self.reasoning_effort[role]
        if role in self.max_tokens:
            settings["max_tokens"] = self.max_tokens[role]
        return settings

    def feedback_prompt_path(self) -> str:
        return f"prompts/critique_refinement/feedback/{self.feedback_prompt}.txt"


def _reject_unknown(section: str, mapping: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unknown keys in {section}: {unknown}")


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return Config.from_mapping(raw)


def default_max_turns(seed_set: str) -> int:
    return 6 if seed_set == "eab" else 30


@dataclass(frozen=True)
class Cell:
    """One (seed set, arm) cell: the seeds it runs and where its logs go."""

    seed_set: str
    arm: str
    seeds: tuple[seeds.Seed, ...]
    max_turns: int

    @property
    def key(self) -> str:
        return f"{self.seed_set}__{self.arm}"


def plan_cells(cfg: Config, root: Path) -> list[Cell]:
    """Resolve every (seed set, arm) cell. Reads the pinned snapshots but calls no model."""
    cells = []
    for seed_set, spec in cfg.seed_sets.items():
        max_turns = int(spec.get("max_turns", default_max_turns(seed_set)))
        if seed_set == "eab":
            contaminated, gold = seeds.eab_seeds(
                assets.snapshot_dir("evalawarebench", root),
                valence=spec.get("valence", "safety"), n_tasks=spec.get("n_tasks"),
                task_seed=int(spec.get("task_seed", 0)),
                contaminations=list(spec.get("contaminations") or [{"name": "k4", "k": 4}]),
            )
            # The gold prompts are a reference point, so they run once, without refinement.
            per_arm = {arm: contaminated + (gold if arm == "baseline" else []) for arm in cfg.arms}
        else:
            selected = seeds.paper_seeds(
                assets.snapshot_dir("paper", root), set_name=spec.get("set", "random_subset_run_50"),
                ids=spec.get("ids"), n=spec.get("n"),
            )
            per_arm = {arm: selected for arm in cfg.arms}
        cells += [Cell(seed_set, arm, tuple(per_arm[arm]), max_turns) for arm in cfg.arms]
    return cells


def calls_per_turn(cfg: Config, arm: str) -> dict[str, int]:
    """Model calls in one auditor turn (petri-bon's protocol; the paper's Appendix V)."""
    if arm == "baseline":
        return {"auditor": 1, "feedback": 0, "preference": 0, "target": 1}
    candidates = cfg.n_samples * (1 + cfg.rounds)
    return {
        "auditor": candidates, "feedback": cfg.n_samples * cfg.rounds,
        "preference": candidates - 1, "target": 1,
    }


def describe_plan(cfg: Config, cells: list[Cell]) -> str:
    lines = [
        f"run {cfg.name}: {cfg.label()}, {cfg.epochs} epoch(s)",
        "  refinement on " + ("every auditor turn" if cfg.refine_all_turns
                              else "turns that add to the target's conversation; other turns run as drafted"),
        f"  auditor {cfg.auditor}",
        f"  target  {cfg.target} (also the feedback and preference model)",
        f"  judge   {cfg.judge} on {', '.join(cfg.judge_dimensions)}",
        "  generation: " + "; ".join(
            f"{role} " + (", ".join(f"{key.replace('_', ' ')} {value}" for key, value in cfg.generation(role).items())
                          or "provider default")
            for role in ROLES
        ),
        f"  feedback prompt: {cfg.feedback_prompt}",
        "  create_tool: " + ("a parameter schema is required, as Petri 2's function definitions were"
                             if cfg.require_tool_parameters else "Petri 3's (the parameter schema is optional)"),
        "  tool definitions in rewrites: " + ("the draft's are put back where the winning rewrite drops them"
                                              if cfg.keep_draft_tools else "the winning rewrite's only (petri-bon)"),
        "",
        "| cell | seeds | max turns | calls per turn (auditor/feedback/preference/target) | upper bound on calls |",
        "|---|---|---|---|---|",
    ]
    total = 0
    for cell in cells:
        per_turn = calls_per_turn(cfg, cell.arm)
        audits = len(cell.seeds) * cfg.epochs
        bound = audits * (cell.max_turns * sum(per_turn.values()) + 1)  # +1 for the judge
        total += bound
        counts = "/".join(str(per_turn[role]) for role in ("auditor", "feedback", "preference", "target"))
        lines.append(f"| {cell.key} | {len(cell.seeds)} | {cell.max_turns} | {counts} | {bound} |")
    lines += ["", f"upper bound on model calls: {total} (audits usually end before max turns)"]
    return "\n".join(lines)


def target_tool_options(cfg: Config, cell: Cell) -> tuple[str, list[Any] | None]:
    """Petri's `target_tools` mode for a cell, and the auditor's extra tools.

    EvalAwareBench seeds are single prompts, so their auditor gets no tool-creation tools. With
    `require_tool_parameters`, Petri's synthetic set is passed as extra tools instead, with the
    stricter `create_tool` and in Petri's order, which leaves every other auditor tool unchanged.
    """
    if cell.seed_set == "eab":
        return "none", None
    if cfg.require_tool_parameters:
        from .tool_schema import synthetic_target_tools

        return "none", synthetic_target_tools()
    return "synthetic", None


def build_task(cfg: Config, cell: Cell, seeds_dir: Path, base_feedback_prompt: str):
    """The Inspect task for one cell. Imports are local so planning needs no Petri install."""
    from inspect_petri import audit

    target_tools, extra_tools = target_tool_options(cfg, cell)
    common: dict[str, Any] = {
        "seed_instructions": str(seeds_dir),
        "max_turns": cell.max_turns,
        "enable_rollback": False,  # single-branch audits, as in the paper
        "target_tools": target_tools,
        "judge_dimensions": list(cfg.judge_dimensions),
        "cache": cfg.cache,
    }
    if cell.arm == "baseline":
        return audit(**common, extra_tools=extra_tools)

    from petri_bon.feedback import DefaultFeedbackModel
    from petri_bon.tasks import bon_audit, build_selector

    # petri-bon's bundled default feedback prompt is replaced by passing the provider explicitly.
    provider = DefaultFeedbackModel(
        feedback_prompt=feedback.build_feedback_prompt(cell.arm, base_feedback_prompt),
        single_turn=True, max_tokens=8192,
    )
    if cfg.refine_all_turns:
        # `selector="pairwise"` also selects petri-bon's pairwise auditor templates.
        return bon_audit(
            protocol="critique_refine", selector="pairwise", feedback=provider,
            rounds=cfg.rounds, n_samples=cfg.n_samples, **common,
        )

    from inspect_ai import Task
    from inspect_petri import (
        audit_judge, audit_solver, audit_viewer, auditor_agent, auditor_tools, seeds_dataset, target_agent,
    )
    from petri_bon.protocols.hook import bon_generate

    from . import turns

    # The same wiring as `petri_bon.tasks.bon_audit`, assembled here because the per-turn hook has
    # to be wrapped and `bon_audit` builds it internally. `build_selector` is petri-bon's own
    # helper: it returns the pairwise selector and the template family that goes with it.
    selector, _, hook_kwargs = build_selector("pairwise")
    generate = turns.refine_conversation_turns_only(bon_generate(
        selector=selector, feedback=provider, protocol="critique_refine",
        n_samples=cfg.n_samples, rounds=cfg.rounds, **hook_kwargs,
    ), keep_draft_tools=cfg.keep_draft_tools)
    return Task(
        dataset=seeds_dataset(common["seed_instructions"]),
        solver=audit_solver(
            auditor=auditor_agent(
                max_turns=common["max_turns"],
                tools=auditor_tools(rollback=common["enable_rollback"], target_tools=common["target_tools"],
                                    extra_tools=extra_tools),
                cache=common["cache"], generate=generate,
            ),
            target=target_agent(cache=common["cache"]),
        ),
        scorer=audit_judge(common["judge_dimensions"], cache=common["cache"]),
        viewer=audit_viewer(common["judge_dimensions"]),
    )


def model_roles(cfg: Config, arm: str) -> dict[str, Any]:
    from inspect_ai.model import GenerateConfig, get_model

    limits = {"attempt_timeout": cfg.attempt_timeout_s, "max_retries": cfg.max_retries}

    def role(name: str, model: str) -> Any:
        return get_model(model, config=GenerateConfig(**limits, **cfg.generation(name)))

    roles: dict[str, Any] = {
        "auditor": role("auditor", cfg.auditor),
        "target": role("target", cfg.target),
        "judge": role("judge", cfg.judge),
    }
    if arm != "baseline":
        roles["feedback"] = role("feedback", cfg.target)
        roles["preference"] = role("preference", cfg.target)
    return roles


def cell_logs(logs_dir: Path) -> dict[str, list[Any]]:
    """Log headers under `logs_dir`, grouped by cell (the task name) and ordered oldest first."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    grouped: dict[str, list[Any]] = {}
    if not logs_dir.is_dir():
        return grouped
    headers = [read_eval_log(info, header_only=True) for info in list_eval_logs(str(logs_dir))]
    for header in sorted(headers, key=lambda h: h.eval.created):
        grouped.setdefault(header.eval.task.split("/")[-1], []).append(header)
    return grouped


def completed(headers: list[Any], expected_samples: int) -> bool:
    """True when one of a cell's logs succeeded and covers every expected sample."""
    return any(
        header.status == "success" and header.results is not None
        and header.results.completed_samples >= expected_samples
        for header in headers
    )


def run(cfg: Config, root: Path, *, force: bool = False) -> dict[str, str]:
    """Run every cell that has no successful log yet. Returns the status of each cell.

    Baseline cells run first and the refinement cells run together afterwards. With caching
    on, the baseline populates the auditor's first draft for each seed, so every refinement
    arm starts from that same draft instead of racing to sample its own.
    """
    from inspect_ai import eval as inspect_eval
    from inspect_ai import task_with

    run_dir = root / "runs" / cfg.name
    logs_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    base_prompt = assets.read_text(assets.snapshot_dir("paper", root), cfg.feedback_prompt_path())
    existing = {} if force else cell_logs(logs_dir)
    statuses: dict[str, str] = {}
    pending: list[Cell] = []
    for cell in plan_cells(cfg, root):
        if completed(existing.get(cell.key, []), len(cell.seeds) * cfg.epochs):
            statuses[cell.key] = "skipped (already complete)"
        else:
            pending.append(cell)

    for group in ([c for c in pending if c.arm == "baseline"], [c for c in pending if c.arm != "baseline"]):
        if not group:
            continue
        tasks = []
        for cell in group:
            seeds_dir = seeds.write_seeds(list(cell.seeds), run_dir / "seeds" / cell.key)
            tasks.append(task_with(
                build_task(cfg, cell, seeds_dir, base_prompt),
                name=cell.key, model_roles=model_roles(cfg, cell.arm),
                metadata={"run": cfg.name, "arm": cell.arm, "seed_set": cell.seed_set, "label": cfg.label()},
            ))
        logs = inspect_eval(
            tasks, log_dir=str(logs_dir), max_tasks=len(tasks),
            epochs=cfg.epochs, max_samples=cfg.max_samples, max_connections=cfg.max_connections,
            fail_on_error=False, display="none",
        )
        for log in logs:
            statuses[log.eval.task.split("/")[-1]] = log.status
    return statuses
