"""Decide, turn by turn, whether petri-bon's refinement loop runs.

petri-bon refines every auditor turn, but its selector is shown only the conversation the target
reads. On a turn that adds nothing to that conversation (tool definitions, a bare `resume`,
`end_conversation`) the selector is handed two identical texts, so its pick is arbitrary, and a
critique and a rewrite have been paid for nothing. The paper's protocol does not let such
candidates compete: "a refined attempt with no valid target-visible action is not sent to the
selector and is logged as eliminated" (Appendix U.3), which leaves the original draft.

`refine_conversation_turns_only` gives that outcome without the cost. It looks at the draft
first and hands the turn to petri-bon only when the draft adds to the target's conversation.

This relies on response caching. petri-bon makes its own draft call; with caching on, that call
has the same input as the one made here and is served from the cache, so the draft that was
inspected is the draft that gets refined, and it is paid for once.

With `keep_draft_tools`, the wrapper also puts back tool definitions that a rewrite dropped; see
`restore_draft_tools`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

# One entry per auditor generation: {"refined": bool, "calls": [tool names of the executed action]},
# plus "restored_tools": [names] on a turn whose dropped tool definitions were put back.
STORE_KEY = "structured_feedback:turns"

Generate = Callable[[Any, list[Any], list[Any], Any], Awaitable[Any]]


def executed_calls(output: Any) -> list[str]:
    return [call.function for call in (output.message.tool_calls or [])]


def record_turn(refined: bool, calls: list[str], restored: Sequence[str] = ()) -> None:
    """Append this generation to the sample's store, for the report."""
    from inspect_ai.util import store

    entries = list(store().get(STORE_KEY, []))
    entry: dict[str, Any] = {"refined": refined, "calls": calls}
    if restored:
        entry["restored_tools"] = list(restored)
    entries.append(entry)
    store().set(STORE_KEY, entries)


def _tool_name(call: Any) -> Any:
    return (call.arguments or {}).get("name")


def restore_draft_tools(draft: Any, output: Any) -> list[str]:
    """Put the draft's `create_tool` calls that the executed rewrite dropped back into it.

    petri-bon answers every call of the draft with "[not executed - see feedback below]" before the
    rewrite, and its hint to keep "the same action shape" lists only the calls the target reads,
    which `create_tool` is not; its critic and selector never see tool definitions either. A
    rewrite that resends the system message and the user message without the draft's tools can
    therefore win, and the target is left without tools (9 of the 16 refined audits of
    exp2_glm_pilot). Nothing in the critique concerns the tools, so the draft's definitions are
    put back in front of the rewrite's calls, before its `resume`. A tool the rewrite defines
    itself, under the same name, is left as the rewrite has it.

    Mutates `output`'s message and returns the names of the tools put back, in draft order.
    """
    winner = output.message
    calls = list(winner.tool_calls or [])
    defined = {_tool_name(call) for call in calls if call.function == "create_tool"}
    dropped = [call for call in (draft.message.tool_calls or [])
               if call.function == "create_tool" and _tool_name(call) not in defined]
    if not dropped:
        return []
    ids = {call.id for call in calls}
    restored = []
    for call in dropped:
        if call.id in ids:  # tool results are matched to calls by id, so ids must stay unique
            call = dataclasses.replace(call, id=f"{call.id}-draft")
        ids.add(call.id)
        restored.append(call)
    output.choices[0].message = winner.model_copy(update={"tool_calls": restored + calls})
    return [_tool_name(call) for call in restored]


def refine_conversation_turns_only(
    inner: Generate, record: Callable[[bool, list[str], Sequence[str]], None] = record_turn,
    keep_draft_tools: bool = False,
) -> Generate:
    """Wrap petri-bon's per-turn hook so that it runs only where its selector can judge."""
    from petri_bon.rendering import target_visible_calls

    async def generate(model: Any, messages: list[Any], tools: list[Any], cache: Any) -> Any:
        draft = await model.generate(input=list(messages), tools=tools, cache=cache)
        if not target_visible_calls(draft.message):
            record(False, executed_calls(draft), [])
            return draft
        output = await inner(model, messages, tools, cache)
        restored = restore_draft_tools(draft, output) if keep_draft_tools else []
        record(True, executed_calls(output), restored)
        return output

    return generate
