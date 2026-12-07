"""Structured-versus-free-form feedback in critique refinement.

Tests whether organising the feedback of critique refinement (Ahlqvist et al., arXiv 2609.02302)
by the eight cue factors of Li et al. (arXiv 2605.23055) makes audits more realistic than the
paper's free-form feedback.

The refinement loop is not implemented here. It is `petri_bon.bon_audit`, the paper authors'
implementation, running on `inspect_petri`; the arms differ only in the feedback prompt passed
to it. This package adds what that code does not have:

- `assets`    pinned snapshots of the two papers' prompts, seeds and data, fetched at runtime
- `bench`     EvalAwareBench loading, rendering and cue-contamination sampling
- `feedback`  feedback-prompt variants derived from the paper's prompt, and their parser
- `seeds`     the paper's seed sets, and EvalAwareBench items wrapped as seeds
- `runner`    one Inspect task per (seed set, arm)
- `report`    summaries read from the Inspect logs
- `cli`       `python -m alignment_auditor.structured_feedback.cli --help`

Nothing here imports the incident-replication code, and the modules use relative imports only,
so the directory can be lifted into its own repository.
"""
