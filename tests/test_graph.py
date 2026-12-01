"""Tests of the workflow with a fake YOLO model and no LLM call.

    uv run pytest
"""

import numpy as np
import pytest
from langgraph.types import Command

import graph as g
import history
import vision

# image name -> list of (class, confidence)
BATCHES = {
    "2026-11-21": {
        "a.png": [("YolkLivable", 0.9)] * 8 + [("Dead", 0.8)] * 2 + [("Pipette", 0.3)],  # pipette ignored
    },
    "2026-11-28": {
        "a.png": [("YolkLivable", 0.9)] * 6 + [("Dead", 0.9)] * 2,
        "b.png": [("YolkLivable", 0.9)] * 3 + [("Dead", 0.4)],  # one uncertain detection
    },
}
NAMES = {0: "Dead", 1: "Pipette", 2: "YolkLivable"}


class FakeTensor(list):
    def tolist(self):
        return list(self)


class FakeResult:
    def __init__(self, path, detections):
        ids = {v: k for k, v in NAMES.items()}
        self.path, self.names = path, NAMES
        self.boxes = type("Boxes", (), {
            "cls": FakeTensor(ids[c] for c, _ in detections),
            "conf": FakeTensor(p for _, p in detections),
        })()

    def plot(self):
        return np.zeros((8, 8, 3), dtype=np.uint8)


class FakeModel:
    def predict(self, source, **kwargs):
        for path in source:
            batch, name = path.replace("\\", "/").split("/")[-2:]
            yield FakeResult(path, BATCHES[batch][name])


@pytest.fixture
def app(tmp_path, monkeypatch):
    for batch, images in BATCHES.items():
        (tmp_path / "data" / batch).mkdir(parents=True)
        for name in images:
            (tmp_path / "data" / batch / name).write_bytes(b"")
    monkeypatch.setattr(g, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(g, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "out" / "history.db")
    monkeypatch.setattr(vision, "load_model", lambda: FakeModel())
    # No LLM: the routing reads the batch name in the request, the summary is fixed
    monkeypatch.setattr(g, "classify", lambda request, batches: g.Intent(
        intent="analyze", batch=next((b for b in batches if b in request), "missing")))
    monkeypatch.setattr(g, "write_summary", lambda stats: "Résumé.")
    return g.build_graph()


def run(app, request, resume=None):
    config = {"configurable": {"thread_id": request}}
    result = app.invoke({"request": request}, config)
    if resume is not None:
        assert "__interrupt__" in result
        result = app.invoke(Command(resume=resume), config)
    return result


def test_clean_batch_needs_no_review(app):
    result = run(app, "analyse 2026-11-21")
    assert "__interrupt__" not in result
    assert result["stats"]["viability"] == 80.0
    assert history.latest("2026-11-21")["alive"] == 8


def test_uncertain_detection_pauses_for_the_operator(app):
    run(app, "analyse 2026-11-21")
    config = {"configurable": {"thread_id": "t"}}
    paused = app.invoke({"request": "analyse 2026-11-28"}, config)
    flagged = paused["__interrupt__"][0].value["flagged"]
    assert [i["image"] for i in flagged] == ["b.png"]

    result = app.invoke(Command(resume={"corrections": {"b.png": {"alive": 3, "dead": 1}}, "note": "ok"}), config)
    stats = result["stats"]
    assert (stats["alive"], stats["dead"]) == (9, 3)  # 6+3 alive, 2+1 dead after correction
    assert stats["viability"] == 75.0
    assert stats["corrected_images"] == 1
    assert stats["previous_batch"] == "2026-11-21"
    assert stats["viability_change_points"] == -5.0
    assert "| b.png | 3 | 1 | 1 | oui | oui |" in result["report"]
    assert "- Lot précédent : 2026-11-21 (80.0 %), écart de -5.0 points" in result["report"]


def test_history_tools(app):
    run(app, "analyse 2026-11-21")
    run(app, "analyse 2026-11-28", resume={"corrections": {}, "note": ""})
    # 2026-11-28 without correction: 9 alive, 2 dead (the uncertain one is not counted) -> 81.8 %
    worst = g.list_batches.invoke({"month": "2026-11", "order": "viability"})
    assert [b["batch"] for b in worst] == ["2026-11-21", "2026-11-28"]
    diff = g.compare_batches.invoke({"batch_a": "2026-11-21", "batch_b": "2026-11-28"})
    assert diff["viability_change_b_minus_a"] == 1.8


def test_unknown_batch(app):
    result = run(app, "analyse la ponte de mars")
    assert "Dossiers disponibles" in result["answer"]
