"""LangGraph workflow: understand the request, analyse a batch or answer from the history.

    request ──> understand ──┬── analyse ──> detect ──> quality_check ──┬── review (human) ──┐
                             │                                         └────────────────────┤
                             │                                                              ▼
                             │                              compute_stats ──> save ──> report ──> END
                             └── question ──> answer_question (agent + history tools) ──> END

The numbers come from YOLO and Python only. The LLM reads the request, writes the
summary and answers questions; it never counts eggs and never sees the images.
"""

import json
from datetime import datetime
from typing import Literal, TypedDict

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

import history
import vision
from config import ALIVE_CLASSES, COUNT_CONF, DATA_DIR, DEAD_CLASSES, LLM_MODEL, OUTPUT_DIR


class State(TypedDict, total=False):
    request: str
    intent: str
    batch: str
    images: list[dict]
    review_note: str
    stats: dict
    report: str
    answer: str


# ---------------------------------------------------------------- LLM calls

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = init_chat_model(LLM_MODEL)
    return _llm


def text_of(message) -> str:
    content = message.content
    if isinstance(content, list):  # some models return a list of content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content


class Intent(BaseModel):
    intent: Literal["analyze", "question"] = Field(
        description="analyze: the user wants a batch of images analysed. "
        "question: the user asks about past results."
    )
    batch: str | None = Field(
        default=None, description="For analyze: the exact name of the batch folder, chosen from the list."
    )


def classify(request: str, batches: list[str]) -> Intent:
    prompt = (
        "You route requests for a zebrafish egg viability assistant.\n"
        f"Batch folders available: {', '.join(batches) or '(none)'}\n"
        "If the user wants a batch analysed, give the exact folder name that matches "
        "the request (a date such as '28 novembre' matches a folder named 2026-11-28). "
        "If no folder matches, leave batch empty.\n\n"
        f"Request: {request}"
    )
    return get_llm().with_structured_output(Intent).invoke(prompt)


def write_summary(stats: dict) -> str:
    prompt = (
        "Write a short summary, in French, of this zebrafish egg viability analysis, for the "
        "lab team: 3 to 5 sentences. Use only the numbers given, do not compute new ones. "
        "Mention the operator's review if there was one, and the comparison with the "
        "previous batch if there is one.\n\n" + json.dumps(stats, ensure_ascii=False, indent=2)
    )
    return text_of(get_llm().invoke(prompt))


@tool
def list_batches(month: str | None = None, order: Literal["date", "viability"] = "date") -> list[dict]:
    """List the analysed batches (latest analysis of each), with their counts and viability in %.

    month: 'YYYY-MM' to keep one month only. order='viability' sorts from the lowest viability.
    """
    keys = ["batch", "batch_date", "images", "alive", "dead", "viability", "corrected_images", "reviewer_note"]
    return [{k: row[k] for k in keys} for row in history.list_latest(month, order)]


@tool
def compare_batches(batch_a: str, batch_b: str) -> dict:
    """Compare two analysed batches: counts, viability and the difference in percentage points."""
    a, b = history.latest(batch_a), history.latest(batch_b)
    if not a or not b:
        return {"error": f"Not in the history: {', '.join(x for x, r in [(batch_a, a), (batch_b, b)] if not r)}"}
    diff = None
    if a["viability"] is not None and b["viability"] is not None:
        diff = round(b["viability"] - a["viability"], 1)
    keep = ["batch", "batch_date", "alive", "dead", "viability"]
    return {"a": {k: a[k] for k in keep}, "b": {k: b[k] for k in keep}, "viability_change_b_minus_a": diff}


def answer_from_history(request: str) -> str:
    agent = create_agent(
        get_llm(),
        tools=[list_batches, compare_batches],
        system_prompt=(
            "You answer questions about zebrafish egg viability, in the user's language. "
            "Get every number from the tools and never compute one yourself: comparisons come "
            "from compare_batches. If the history has no answer, say so."
        ),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    return text_of(result["messages"][-1])


# ---------------------------------------------------------------- nodes

def available_batches() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())


def understand(state: State) -> State:
    batches = available_batches()
    intent = classify(state["request"], batches)
    if intent.intent == "analyze" and intent.batch not in batches:
        return {
            "intent": "unknown_batch",
            "answer": f"Je ne trouve pas ce lot. Dossiers disponibles dans {DATA_DIR} : "
            + (", ".join(batches) or "aucun"),
        }
    return {"intent": intent.intent, "batch": intent.batch or ""}


def detect(state: State) -> State:
    batch = state["batch"]
    images = vision.analyze_images(DATA_DIR / batch, OUTPUT_DIR / "review" / batch)
    return {"images": images, "review_note": ""}


def review(state: State) -> State:
    """Pause the graph and hand the doubtful images to the operator."""
    flagged = [i for i in state["images"] if i.get("annotated")]
    decision = interrupt({"batch": state["batch"], "flagged": flagged})
    # decision = {"corrections": {"img_03.png": {"alive": 12, "dead": 3}}, "note": "..."}
    corrections = decision.get("corrections", {})
    images = []
    for entry in state["images"]:
        entry = dict(entry, reviewed=bool(entry.get("annotated")))
        if entry["image"] in corrections:
            entry.update(corrections[entry["image"]], corrected=True)
        images.append(entry)
    return {"images": images, "review_note": decision.get("note", "")}


def compute_stats(state: State) -> State:
    images = state["images"]
    alive = sum(i["alive"] for i in images)
    dead = sum(i["dead"] for i in images)
    viability = round(100 * alive / (alive + dead), 1) if alive + dead else None
    stats = {
        "batch": state["batch"],
        "images": len(images),
        "alive": alive,
        "dead": dead,
        "viability": viability,
        "flagged_images": sum(1 for i in images if i.get("annotated")),
        "corrected_images": sum(1 for i in images if i.get("corrected")),
        "reviewer_note": state.get("review_note", ""),
        "unknown_classes": sorted({c for i in images for c in i["unknown_classes"]}),
    }
    prev = history.previous(state["batch"])
    if prev:
        stats["previous_batch"] = prev["batch"]
        stats["previous_viability"] = prev["viability"]
        if viability is not None and prev["viability"] is not None:
            stats["viability_change_points"] = round(viability - prev["viability"], 1)
    return {"stats": stats}


def save(state: State) -> State:
    history.save(state["stats"])
    return {}


def report(state: State) -> State:
    stats, images = state["stats"], state["images"]
    lines = [
        f"# Lot {stats['batch']}",
        "",
        write_summary(stats),
        "",
        f"- Images : {stats['images']}",
        f"- Œufs vivants : {stats['alive']} ({', '.join(sorted(ALIVE_CLASSES))})",
        f"- Œufs morts : {stats['dead']} ({', '.join(sorted(DEAD_CLASSES))})",
        f"- Viabilité : {stats['viability'] if stats['viability'] is not None else 'n/a'} %",
        f"- Images vérifiées par l'opérateur : {stats['flagged_images']}, "
        f"dont {stats['corrected_images']} corrigées",
        f"- Seuil de comptage : confiance ≥ {COUNT_CONF}",
    ]
    if "previous_batch" in stats:
        change = stats.get("viability_change_points")
        lines.append(
            f"- Lot précédent : {stats['previous_batch']} ({stats['previous_viability']} %)"
            + (f", écart de {change:+} points" if change is not None else "")
        )
    if stats["unknown_classes"]:
        lines.append(
            f"- ⚠️ Classes inconnues (absentes de ALIVE/DEAD/IGNORE_CLASSES), non comptées : "
            f"{', '.join(stats['unknown_classes'])}"
        )
    lines += ["", "| Image | Vivants | Morts | Incertains | Vérifiée | Corrigée |", "|---|---|---|---|---|---|"]
    for i in images:
        lines.append(
            f"| {i['image']} | {i['alive']} | {i['dead']} | {i['uncertain']} | "
            f"{'oui' if i.get('reviewed') else ''} | {'oui' if i.get('corrected') else ''} |"
        )
    text = "\n".join(lines) + "\n"

    reports = OUTPUT_DIR / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"{stats['batch']}_{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(text, encoding="utf-8")
    return {"report": text + f"\n_Rapport enregistré : {path}_\n"}


def answer_question(state: State) -> State:
    return {"answer": answer_from_history(state["request"])}


# ---------------------------------------------------------------- routing

def route_intent(state: State) -> str:
    return {"analyze": "detect", "question": "answer_question"}.get(state["intent"], END)


def quality_check(state: State) -> str:
    """Send the batch to the operator when an image has doubtful detections or no egg."""
    return "review" if any(i.get("annotated") for i in state["images"]) else "compute_stats"


def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name, node in [
        ("understand", understand), ("detect", detect), ("review", review),
        ("compute_stats", compute_stats), ("save", save), ("report", report),
        ("answer_question", answer_question),
    ]:
        g.add_node(name, node)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", route_intent, ["detect", "answer_question", END])
    g.add_conditional_edges("detect", quality_check, ["review", "compute_stats"])
    g.add_edge("review", "compute_stats")
    g.add_edge("compute_stats", "save")
    g.add_edge("save", "report")
    g.add_edge("report", END)
    g.add_edge("answer_question", END)
    # The checkpointer keeps the state while the graph waits for the operator
    return g.compile(checkpointer=checkpointer or InMemorySaver())


graph = build_graph()
