"""stage2/decision.py - the platform-wide decision contract.

Every application uses the same decision shape. Revisions are
opaque to the core: the core hands them to the application's
revision engine and records what that engine applied or
rejected, with errors.
"""

import json

DECISION_SHAPE_TEXT = """Answer with one JSON object and nothing else:
{"faults": [{"description": "...", "where": "..."}], "revisions": [...], "complete": true or false, "assessment": "judgment of the work against the objective"}

An empty revisions list means no change is needed. complete is true only when you judge the rendered work meets the objective."""


def extract_json_object(text):
    """Extract the first top-level JSON object from text.

    Uses brace balancing so nested objects and extra text before
    or after the object do not cause a false match on the last
    closing brace. Falls back to a progressive scan if the
    balanced candidate still fails to parse.
    """
    if not isinstance(text, str):
        raise ValueError("decision text must be a string")
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in reply")
    depth = 0
    in_string = False
    escape = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        raise ValueError("no complete JSON object found in reply")
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Progressive fallback: try successively shorter suffixes
        # in case of trailing noise inside an otherwise balanced
        # span (rare, but keeps the unparseable path honest).
        for j in range(end, start, -1):
            if text[j] != "}":
                continue
            try:
                return json.loads(text[start : j + 1])
            except json.JSONDecodeError:
                continue
        raise ValueError("no JSON object found in reply")


def parse_decision(text):
    decision = extract_json_object(text)
    if not isinstance(decision, dict):
        raise ValueError("decision must be a JSON object")
    for key in ("faults", "revisions", "complete", "assessment"):
        if key not in decision:
            raise ValueError("decision missing required key: %s" % key)
    if not isinstance(decision["faults"], list):
        raise ValueError("decision 'faults' must be a list")
    if not isinstance(decision["revisions"], list):
        raise ValueError("decision 'revisions' must be a list")
    if not isinstance(decision["complete"], bool):
        raise ValueError("decision 'complete' must be a boolean")
    if not isinstance(decision["assessment"], str):
        raise ValueError("decision 'assessment' must be a string")
    return decision


def parse_artifact(text):
    artifact = extract_json_object(text)
    if not isinstance(artifact, dict):
        raise ValueError("artifact must be a JSON object")
    return artifact


def build_session_so_far(history_entries, evidence_summaries=None):
    """Build the 'Session so far' block from recorded history."""
    lines = ["Session so far:"]
    evidence_summaries = list(evidence_summaries or [])
    summary_index = 0
    for entry in history_entries:
        event = entry.get("event")
        if event == "decision":
            decision = entry.get("decision") or {}
            lines.append(
                "Iteration %s faults you reported: %s"
                % (entry.get("iteration"), json.dumps(decision.get("faults", [])))
            )
            lines.append(
                "Iteration %s assessment: %s"
                % (entry.get("iteration"), decision.get("assessment", ""))
            )
        elif event == "revision_applied":
            lines.append(
                "Revision applied at iteration %s: %s"
                % (entry.get("iteration"), json.dumps(entry.get("revision")))
            )
        elif event == "revision_rejected":
            lines.append(
                "Revision rejected at iteration %s: %s (error: %s)"
                % (
                    entry.get("iteration"),
                    json.dumps(entry.get("revision")),
                    entry.get("error"),
                )
            )
        elif event == "judgment":
            verdict = entry.get("verdict") or {}
            lines.append(
                "Judgments: bottom_line (bottom line): %s; judgment: %s; strengths: %s; weaknesses: %s"
                % (
                    verdict.get("bottom_line"),
                    verdict.get("judgment"),
                    json.dumps(verdict.get("strengths", [])),
                    json.dumps(verdict.get("weaknesses", [])),
                )
            )
        elif event == "perception" and summary_index < len(evidence_summaries):
            lines.append(
                "Earlier evidence summary (iteration %s): %s"
                % (
                    entry.get("iteration"),
                    json.dumps(evidence_summaries[summary_index]),
                )
            )
            summary_index += 1
    if len(lines) == 1:
        lines.append("(no earlier iterations)")
    return "\n".join(lines)
