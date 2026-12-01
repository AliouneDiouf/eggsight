# EggSight

**An agent that counts live and dead zebrafish eggs, asks a person to check only the
doubtful images, and keeps the history of every batch.**

A **YOLO11** model I trained detects the eggs; a **LangGraph** workflow runs it on a whole
batch, pauses for the operator when the model hesitates, computes the statistics, writes the
report and answers questions about past batches. Web interface in **Streamlit**.

<p align="center">
  <img src="docs/media/demo.gif" width="900" alt="EggSight: analysis, review of doubtful images, report and comparison">
</p>

**In use at the lab.** A batch is analysed in under 15 s, compared with 20–30 min of
manual counting, and compared with earlier batches in under 10 s. The operator only checks
the images where the model is unsure.

## Why

The detection model already tells live eggs from dead ones. What takes time around it is
running it on every image, adding up the counts, catching the images where it hesitates,
comparing with earlier batches and writing it all down. EggSight does that work, and keeps
a person in the loop for the cases the model is unsure about.

## How it works

```
request ─> understand ─┬─ analyse ─> detect ─> quality check ─┬─ doubtful ─> REVIEW (operator) ─┐
                       │                                     └─ clean ───────────────────────────┤
                       │                                                                        ▼
                       │                                    compute stats ─> save ─> report ─> END
                       └─ question ─> answer from history (agent with 2 tools) ─> END
```

| Node | What it does |
|---|---|
| `understand` | The LLM classifies the request (structured output) and maps "28 novembre" to the batch folder `2026-11-28` |
| `detect` | YOLO11 runs on every image of the batch, locally. Detections at or above `COUNT_CONF` are counted; detections between `REVIEW_CONF` and `COUNT_CONF` are **uncertain**. Classes that are not eggs (the injection pipette) are ignored |
| quality check | Conditional edge: an image with uncertain detections, or with no egg at all, sends the batch to review |
| `review` | `interrupt()` pauses the graph and shows the operator the doubtful images, annotated with boxes and confidences. The operator confirms or corrects the counts, and the graph resumes from its checkpoint |
| `compute_stats` | Totals, viability, comparison with the previous batch — in Python |
| `save` | Stores the batch in a SQLite history |
| `report` | The LLM writes a short summary from the computed numbers; the figures and the per-image table are built in Python. Saved as Markdown in `outputs/reports/` |
| `answer_question` | A `create_agent` agent with two tools on the history: `list_batches` and `compare_batches` |

**Who does what.** YOLO sees and counts, Python computes, the operator settles the doubtful
cases, and the LLM understands the request and writes. The LLM never counts eggs and never
sees an image: it only receives numbers, so the images stay on the lab computer. With
`LLM_MODEL=ollama:...` the whole pipeline runs locally.

## The review screen

<p align="center">
  <img src="docs/media/review.png" width="900" alt="Review of a doubtful image: boxes with confidences, counts to confirm or correct">
</p>

Each doubtful image is shown with all its detections. The counts next to it are pre-filled
with the model's; the operator changes only the wrong ones and clicks **Valider**. The
report marks every image as checked or corrected.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and a trained YOLO11 model (not included).

```bash
git clone https://github.com/AliouneDiouf/eggsight.git
cd eggsight
uv sync
```

1. Put the weights in `models/egg.pt` and the images in one folder per batch, for example
   `data/2026-11-28/*.jpg`. A date in the folder name orders the batches for comparisons.
2. Copy `.env.example` to `.env`, add your OpenAI key and set the class names of your
   model: `ALIVE_CLASSES`, `DEAD_CLASSES`, and `IGNORE_CLASSES` for objects that are not
   eggs. Any other class is reported as unknown, so a wrong setting shows up in the report.
3. Start the web interface:

```bash
uv run streamlit run app.py
```

It opens on `http://localhost:8501`. Pick a batch in the sidebar or type a request:
*« Analyse la ponte du 28 novembre »*, *« Compare les deux pontes »*,
*« Quelle ponte a eu la pire viabilité ? »*.

A terminal version is also available: `uv run main.py`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `EGG_MODEL` | `models/egg.pt` | YOLO11 weights |
| `EGG_DATA_DIR` | `data` | Folder holding one sub-folder per batch |
| `ALIVE_CLASSES` / `DEAD_CLASSES` | `YolkLivable` / `Dead` | Classes counted as live or dead |
| `IGNORE_CLASSES` | `Pipette` | Detected objects that are not eggs |
| `COUNT_CONF` | `0.5` | Minimum confidence for a detection to be counted |
| `REVIEW_CONF` | `0.25` | Detections between this and `COUNT_CONF` send the image to review |
| `LLM_MODEL` | `openai:gpt-5.4-mini` | Any model supported by `init_chat_model` |

## Tests

The workflow is tested with a fake YOLO model and no LLM call: counting, ignored classes,
the pause for review and the operator's corrections, the comparison with the previous batch,
and the history tools.

```bash
uv run pytest
```

## Next steps

- [ ] Keep a pending review across restarts (`SqliteSaver` checkpointer)
- [ ] Measure the agent: request routing and report accuracy on a set of test requests
- [ ] LangSmith tracing and evaluation dashboards

## Author

**Alioune Badara Diouf** — R&D Engineer, Computer Vision & Agentic AI, ISIR (Sorbonne University) ·
[GitHub](https://github.com/AliouneDiouf) ·
[LinkedIn](https://www.linkedin.com/in/alioune-badara-diouf-019036120)
