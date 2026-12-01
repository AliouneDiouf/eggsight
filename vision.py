"""Run the YOLO11 model on a batch folder and count live and dead eggs per image."""

from functools import lru_cache
from pathlib import Path

from config import ALIVE_CLASSES, COUNT_CONF, DEAD_CLASSES, IGNORE_CLASSES, IMAGE_EXTS, MODEL_PATH, REVIEW_CONF


@lru_cache(maxsize=1)
def load_model():
    from ultralytics import YOLO  # imported here: loading torch is slow

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Set EGG_MODEL in .env.")
    return YOLO(str(MODEL_PATH))


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def analyze_images(folder: Path, review_dir: Path, model=None) -> list[dict]:
    """Count eggs in every image of the folder.

    Returns one dict per image. An image whose detections include uncertain ones,
    or with no egg at all, gets an annotated copy in review_dir for the operator.
    """
    images = list_images(folder)
    if not images:
        raise ValueError(f"No image in {folder}")
    model = model or load_model()

    results = []
    # stream=True yields one result at a time, so large batches do not fill the memory
    for r in model.predict(source=[str(p) for p in images], conf=REVIEW_CONF, stream=True, verbose=False):
        alive = dead = 0
        uncertain, unknown = [], set()
        for cls, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            name = r.names[int(cls)]
            if name in IGNORE_CLASSES:
                continue
            if conf < COUNT_CONF:
                uncertain.append(name)
            elif name in ALIVE_CLASSES:
                alive += 1
            elif name in DEAD_CLASSES:
                dead += 1
            else:
                unknown.add(name)

        entry = {
            "image": Path(r.path).name,
            "alive": alive,
            "dead": dead,
            "uncertain": len(uncertain),
            "unknown_classes": sorted(unknown),
        }
        if uncertain or alive + dead == 0:
            review_dir.mkdir(parents=True, exist_ok=True)
            out = review_dir / f"{Path(r.path).stem}_review.jpg"
            _save_annotated(r, out)
            entry["annotated"] = str(out)
        results.append(entry)
    return results


def _save_annotated(result, path: Path) -> None:
    import cv2

    cv2.imwrite(str(path), result.plot())  # boxes with class and confidence
