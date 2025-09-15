import argparse
import json
import re
import sys
from typing import Any, Dict, List, Optional, TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

DEFAULT_MODEL = "phi3:mini"
DEFAULT_BASE_URL = "http://localhost:11434"
MAX_TURNS = 10  # loop guard

def _invoke_ollama(system_prompt: str, user_prompt: str, *, model: str, base_url: str,
                   format_json: bool = False, reasoning: bool = False) -> str:
    """Wrapper around ChatOllama.invoke with fallback if reasoning not supported."""
    kwargs = dict(
        model=model,
        base_url=base_url,
        temperature=0.0,
        num_ctx=2048,
        format="json" if format_json else None,
        reasoning=reasoning,
        validate_model_on_init=False,
    )

    def _run(k: Dict[str, Any]) -> str:
        llm = ChatOllama(**k)
        prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"
        resp = llm.invoke(prompt)
        return resp.content if hasattr(resp, "content") else str(resp)

    try:
        return _run(kwargs)
    except Exception:
        kwargs["reasoning"] = False
        return _run(kwargs)


def _extract_json(text: str) -> Dict[str, Any]:
    """Extract last {...} JSON object; clean trailing commas; unwrap {'JSON': {...}}."""
    matches = re.findall(r"\{.*\}", text, flags=re.DOTALL)
    if matches:
        candidate = matches[-1]
    else:
        s = text.find("{")
        e = text.rfind("}")
        if s == -1 or e == -1 or e <= s:
            raise ValueError("No JSON object found in model output.")
        candidate = text[s:e + 1]
    candidate = re.sub(r",\s*}", "}", candidate)
    candidate = re.sub(r",\s*\]", "]", candidate)
    parsed = json.loads(candidate)
    if isinstance(parsed, dict) and "JSON" in parsed and isinstance(parsed["JSON"], dict):
        inner = parsed["JSON"]
        for k in ("changed", "reviewer_note", "has_issues"):
            if k in parsed and k not in inner:
                inner[k] = parsed[k]
        parsed = inner
    return parsed


_STOPWORDS = {"the", "and", "of", "for", "to", "a", "an", "on", "in", "with", "by", "about", "vs"}


def _ensure_three_tags(tags: List[str], title: str) -> List[str]:
    """Trim, dedup, cap at 3; if <3, fill from title keywords; pad with 'general'."""
    seen, out = set(), []
    for t in tags:
        t = str(t).strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    out = out[:3]
    if len(out) < 3:
        for w in re.findall(r"[A-Za-z0-9\-]+", title):
            lw = w.lower()
            if lw not in _STOPWORDS and lw not in seen:
                out.append(w)
                seen.add(lw)
            if len(out) == 3:
                break
    while len(out) < 3:
        out.append("general")
    return out


def _shorten_25_words(s: str) -> str:
    return " ".join(str(s).split()[:25])

class AgentState(TypedDict, total=False):
    # config
    title: str
    content: str
    strict: bool
    task: str
    model: str
    base_url: str

    # Working memory
    planner_proposal: Dict[str, Any]
    reviewer_feedback: Dict[str, Any] | None  # None means "needs review"

    # Loop guard
    turn_count: int

def planner_node(state: AgentState) -> Dict[str, Any]:
    print("NODE: Planner")
    system_prompt = (
        "You are the Planner agent. OUTPUT EXACTLY:\n"
        "1) A 1-sentence planner_message.\n"
        "2) A FLAT JSON with keys: tags (exactly 3 strings), summary (<=25 words).\n"
        "Print the message first on its own line, then the JSON. No code fences."
    )
    user_prompt = (
        f"Title: {state['title']}\n\nContent:\n{state['content']}\n\n"
        "Instruction: choose concise topical tags and a single short summary."
    )
    raw = _invoke_ollama(system_prompt, user_prompt,
                         model=state["model"], base_url=state["base_url"],
                         format_json=True, reasoning=True)
    print(raw.strip())
    proposal = _extract_json(raw)
    proposal["tags"] = _ensure_three_tags(proposal.get("tags", []) if isinstance(proposal.get("tags"), list) else [], state["title"])
    proposal["summary"] = _shorten_25_words(proposal.get("summary", ""))
    # invalidating old review so the router sends this new plan back to Reviewer
    return {"planner_proposal": proposal, "reviewer_feedback": None}


def reviewer_node(state: AgentState) -> Dict[str, Any]:
    print("NODE: Reviewer")
    proposal = state.get("planner_proposal", {})
    system_prompt = (
        "You are the Reviewer agent. OUTPUT ONLY:\n"
        "1) A reviewer_message (1 short sentence).\n"
        "2) A FLAT JSON with keys: tags (array), summary (string), "
        "   changed (true/false), reviewer_note (string), has_issues (true/false).\n"
        "If you change tags, RETURN EXACTLY 3 TAGS."
    )
    user_prompt = (
        f"Title: {state['title']}\n\nContent:\n{state['content']}\n\n"
        f"Planner JSON:\n{json.dumps(proposal, ensure_ascii=False)}\n"
        "Instruction: Set has_issues=true if the proposal needs another planning pass."
    )
    raw = _invoke_ollama(system_prompt, user_prompt,
                         model=state["model"], base_url=state["base_url"],
                         format_json=True, reasoning=True)
    print(raw.strip())
    fb = _extract_json(raw)
    fb.setdefault("changed", False)
    fb.setdefault("reviewer_note", "")
    fb.setdefault("has_issues", False)
    fb["tags"] = _ensure_three_tags(fb.get("tags", []) if isinstance(fb.get("tags"), list) else [], state["title"])
    fb["summary"] = _shorten_25_words(fb.get("summary", ""))
    return {"reviewer_feedback": fb}


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    tc = int(state.get("turn_count", 0))
    return {"turn_count": min(tc + 1, MAX_TURNS)}


def router_logic(state: AgentState) -> str:
    turn = int(state.get("turn_count", 0))
    proposal = state.get("planner_proposal")
    feedback = state.get("reviewer_feedback")

    if proposal is None:
        return "planner"
    if not feedback:          
        return "reviewer"
    if turn >= MAX_TURNS:      
        return END

    has_issues = bool(feedback.get("has_issues", False))
    return "planner" if has_issues else END

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("reviewer", reviewer_node)

    # workers loop back to supervisor
    workflow.add_edge("planner", "supervisor")
    workflow.add_edge("reviewer", "supervisor")

    # entry + conditional routing
    workflow.set_entry_point("supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        router_logic,
        {"planner": "planner", "reviewer": "reviewer", END: END},
    )
    return workflow.compile()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--content-file", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = ap.parse_args()

    try:
        with open(args.content_file, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"Could not read content file: {e}", file=sys.stderr)
        sys.exit(1)

    init_state: AgentState = {
        "title": args.title,
        "content": content,
        "strict": True,
        "task": "tags_and_summary",
        "model": args.model,
        "base_url": args.base_url,
        "turn_count": 0,
    }

    graph = build_graph()

    print("\n STREAM \n")
    final_state: Optional[AgentState] = None
    for snapshot in graph.stream(init_state, stream_mode="values"):
        final_state = snapshot

    final_state = final_state or {}
    print("\nFINAL STATE (memory)\n")
    print(json.dumps(final_state, ensure_ascii=False, indent=2))

    # show reviewed result if present; else planner proposal
    chosen = final_state.get("reviewer_feedback") or final_state.get("planner_proposal") or {}
    strict_result = {
        "tags": _ensure_three_tags(chosen.get("tags", []) if isinstance(chosen.get("tags"), list) else [], args.title),
        "summary": _shorten_25_words(chosen.get("summary", "")),
    }

    print("\n FINAL JSON (strict)\n")
    print(json.dumps(strict_result, ensure_ascii=False))


if __name__ == "__main__":
    main()
