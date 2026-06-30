from __future__ import annotations

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "answer_evaluation"


def ensure_dependencies():
    try:
        import pymongo  # noqa: F401
    except Exception as exc:
        raise RuntimeError("PyMongo is required to run evaluation pipeline tests.") from exc
    from pymongo import MongoClient
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    client.server_info()
    client.close()