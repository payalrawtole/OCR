import json
from pathlib import Path
from typing import Any


DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _path(collection: str) -> Path:
    return DATA_DIR / f"{collection}.json"


def load_collection(collection: str) -> dict[str, Any]:
    path = _path(collection)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_collection(collection: str, data: dict[str, Any]) -> None:
    path = _path(collection)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
