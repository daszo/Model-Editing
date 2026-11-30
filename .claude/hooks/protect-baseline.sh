#!/usr/bin/env bash
# PreToolUse (Write|Edit|NotebookEdit): keep reference files immutable.
#
# notes/paper.md is a transcript of the source papers, not our writing.
#
# DOME.py used to be guarded here as the frozen upstream baseline. It no longer
# is: since the util/ split it is a 36-line entry point like any other source
# file, and the pristine upstream copy lives at the git blob 778cb53:DOME.py,
# which history makes immutable without needing a hook. The DOME_UNLOCK escape
# hatch went with it.
set -u
payload=$(cat)
f=$(printf '%s' "$payload" | jq -r '.tool_input.file_path // empty')
[ -n "$f" ] || exit 0

case "$(basename "$f")" in
paper.md)
    case "$f" in
    */notes/paper.md)
        reason="notes/paper.md is a transcript of the source papers, not project writing. Put your own analysis in notes/research-directions.md or a new note."
        ;;
    *) exit 0 ;;
    esac
    ;;
*) exit 0 ;;
esac

jq -nc --arg r "$reason" '{
  hookSpecificOutput: {
    hookEventName: "PreToolUse",
    permissionDecision: "deny",
    permissionDecisionReason: $r
  }
}'
