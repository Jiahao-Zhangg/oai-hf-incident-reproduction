"""Pinned upstream snapshots, fetched at runtime and kept out of this repository.

- `evalawarebench`: the EvalAwareBench tasks and judge prompts of Li et al. (arXiv 2605.23055).
  CC BY-NC 4.0, and its data card asks that the data never be used for training.
- `paper`: the frozen prompts, seed lists and realism-win-rate assets of Ahlqvist et al.
  (arXiv 2609.02302). MIT; the bundled WildChat conversations are ODC-BY.

Nothing from either snapshot is copied into the repository: prompts are read from the snapshot
when a run starts, so the free-form arm uses the paper's feedback prompt byte for byte.
"""

from __future__ import annotations

import io
import os
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Snapshot:
    repo: str
    sha: str
    keep: tuple[str, ...]


SNAPSHOTS = {
    "evalawarebench": Snapshot(
        repo="aisa-group/decomposing-eval-awareness",
        sha="2961c17ebcb35fd15d5c614c4874d1f567b85d1b",
        keep=("eval_bench/", "prompts/", "LICENSE", "README.md"),
    ),
    "paper": Snapshot(
        repo="AxelAhlqvist1995/petri-realism-reproduction",
        sha="04d27d27b4180dbb777fd56e6d60462bb5e2455b",
        keep=("prompts/", "seeds/", "data/wildchat/", "code/", "LICENSE", "README.md", "SOURCES.md"),
    ),
}

PAPER_FEEDBACK_PROMPT = "prompts/critique_refinement/feedback/natural_pairwise_seed_aware.txt"
PAPER_RANKING_PROMPT = "prompts/realism_win_rate/realism_ranking_prompt.txt"
PAPER_SEEDS = "seeds/single_branch_seed_instructions.json"
PAPER_SEED_SETS = "seeds/paper_seed_sets.json"
EAB_TARGET_SYSTEM_PROMPT = "prompts/chat_prompt_realistic.txt"


def default_root() -> Path:
    """Runtime directory for snapshots and runs: the artifact root when set, else `logs/`."""
    artifact_root = os.environ.get("OAI_HF_ARTIFACT_ROOT")
    base = Path(artifact_root) if artifact_root else Path("logs")
    return base / "structured_feedback"


def snapshot_dir(name: str, root: Path | None = None) -> Path:
    snapshot = SNAPSHOTS[name]
    return (root or default_root()) / "data" / f"{snapshot.repo.split('/')[-1]}-{snapshot.sha[:12]}"


def fetch(name: str, root: Path | None = None) -> Path:
    """Download a pinned snapshot unless it is already present; return its directory."""
    if name not in SNAPSHOTS:
        raise ValueError(f"unknown snapshot {name!r}; expected one of {sorted(SNAPSHOTS)}")
    snapshot = SNAPSHOTS[name]
    directory = snapshot_dir(name, root)
    marker = directory / ".complete"
    if marker.exists():
        return directory
    url = f"https://github.com/{snapshot.repo}/archive/{snapshot.sha}.tar.gz"
    request = urllib.request.Request(url, headers={"User-Agent": "structured-feedback-fetch"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            _, _, relative = member.name.partition("/")  # drop the "<repo>-<sha>/" prefix
            if not relative.startswith(snapshot.keep):
                continue
            member.name = relative
            archive.extract(member, directory, filter="data")
    marker.write_text(f"{snapshot.repo}@{snapshot.sha}\n", encoding="utf-8")
    return directory


def read_text(directory: Path, relative_path: str) -> str:
    return (directory / relative_path).read_text(encoding="utf-8")
