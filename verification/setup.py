from __future__ import annotations

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "answer_evaluation"


def ensure_dependencies() -> None:
    try:
        import pymongo as _pymongo  # type: ignore[import-untyped] noqa: F401
    except ImportError as exc:
        raise RuntimeError("PyMongo is required to run evaluation pipeline tests.") from exc
    try:
        from pymongo import MongoClient  # type: ignore[import-untyped]
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.server_info()
        client.close()
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to MongoDB: {exc}") from exc