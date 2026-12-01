"""Settings, read from the .env file when present."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent


def _set(name: str, default: str) -> set[str]:
    return {c.strip() for c in os.getenv(name, default).split(",") if c.strip()}


# YOLO11 weights and image folders: one sub-folder per batch, e.g. data/2026-11-28/
MODEL_PATH = Path(os.getenv("EGG_MODEL", ROOT / "models" / "egg.pt"))
DATA_DIR = Path(os.getenv("EGG_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.getenv("EGG_OUTPUT_DIR", ROOT / "outputs"))
DB_PATH = OUTPUT_DIR / "history.db"

# Class names of the model: check them with  YOLO("models/egg.pt").names
ALIVE_CLASSES = _set("ALIVE_CLASSES", "YolkLivable")
DEAD_CLASSES = _set("DEAD_CLASSES", "Dead")
# Classes that are not eggs (e.g. the injection pipette): skipped entirely
IGNORE_CLASSES = _set("IGNORE_CLASSES", "Pipette")

# Detections at or above COUNT_CONF are counted.
# Detections between REVIEW_CONF and COUNT_CONF are "uncertain": not counted,
# and their image is sent to the operator for review.
COUNT_CONF = float(os.getenv("COUNT_CONF", "0.5"))
REVIEW_CONF = float(os.getenv("REVIEW_CONF", "0.25"))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# Any model supported by init_chat_model, e.g. "openai:gpt-5.4-mini" or "ollama:llama3.1"
LLM_MODEL = os.getenv("LLM_MODEL", "openai:gpt-5.4-mini")
