"""
ChromaDB vector store operations.
The collection is expected to be populated by scripts/populate_db.py.
"""

import os
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")

_embed_fn = DefaultEmbeddingFunction()
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_collection = _client.get_collection(name="cars", embedding_function=_embed_fn)


def _normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _parse_numeric_value(value: Any) -> float | None:
    text = str(value or "")
    digits = re.findall(r"\d+(?:,\d+)?", text)
    if not digits:
        return None
    return float(digits[0].replace(",", ""))


def _parse_year(value: Any) -> int | None:
    numeric = _parse_numeric_value(value)
    return int(numeric) if numeric is not None else None


def _parse_mileage(value: Any) -> float | None:
    numeric = _parse_numeric_value(value)
    return numeric


def _match_equals(meta: dict, field: str, expected: Any) -> bool:
    if expected in (None, ""):
        return True
    return _normalize_text(meta.get(field)) == _normalize_text(expected)


def _matches_filters(meta: dict, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True

    exact_fields = [
        "Brand",
        "Model",
        "car_type",
        "Color",
        "City",
        "Automatic Transmission",
    ]
    for field in exact_fields:
        if field in filters and not _match_equals(meta, field, filters[field]):
            return False

    year = _parse_year(meta.get("Year"))
    if filters.get("year_min") is not None:
        if year is None or year < int(filters["year_min"]):
            return False
    if filters.get("year_max") is not None:
        if year is None or year > int(filters["year_max"]):
            return False

    mileage = _parse_mileage(meta.get("Mileage"))
    if filters.get("mileage_max") is not None:
        if mileage is None or mileage > float(filters["mileage_max"]):
            return False
    if filters.get("mileage_min") is not None:
        if mileage is None or mileage < float(filters["mileage_min"]):
            return False

    return True


def _score_candidate(
    meta: dict,
    filters: dict[str, Any] | None,
    distance: float | None,
    target_price: float | None,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    filters = filters or {}

    semantic_score = max(0.0, 1.0 - float(distance or 1.0))
    score += semantic_score * 18
    if semantic_score > 0:
        reasons.append("semantic match")

    weighted_fields = {
        "Brand": 24,
        "Model": 30,
        "car_type": 16,
        "Automatic Transmission": 12,
        "City": 10,
        "Color": 6,
    }
    for field, weight in weighted_fields.items():
        if filters.get(field) and _match_equals(meta, field, filters[field]):
            score += weight
            reasons.append(f"matched {field}")

    year = _parse_year(meta.get("Year"))
    target_year = filters.get("year_target")
    if target_year and year is not None:
        delta = abs(year - int(target_year))
        year_score = max(0, 16 - (delta * 4))
        score += year_score
        if year_score > 0:
            reasons.append("close year")

    mileage = _parse_mileage(meta.get("Mileage"))
    if mileage is not None and filters.get("mileage_max") is not None:
        max_mileage = max(float(filters["mileage_max"]), 1.0)
        mileage_score = max(0.0, 14 * (1 - (mileage / max_mileage)))
        score += mileage_score
        reasons.append("within mileage target")

    if target_price is not None:
        price = float(meta.get("price_numeric", 0))
        tolerance = max(target_price * 0.18, 50_000)
        price_score = max(0.0, 22 * (1 - (abs(price - target_price) / tolerance)))
        score += price_score
        if price_score > 0:
            reasons.append("close to predicted price")

    return round(score, 2), reasons[:5]


def search_cars(
    query_text: str,
    price_min: float,
    price_max: float,
    n_results: int = 5,
    filters: dict[str, Any] | None = None,
    target_price: float | None = None,
) -> list[dict]:
    """
    Semantic search over car listings filtered by price range.

    Returns a list of metadata dicts (one per matching car).
    """
    raw = _collection.query(
        query_texts=[query_text],
        n_results=min(max(n_results * 8, 30), _collection.count()),
        where={
            "$and": [
                {"price_numeric": {"$gte": float(price_min)}},
                {"price_numeric": {"$lte": float(price_max)}},
            ]
        },
        include=["metadatas", "distances"],
    )

    cars: list[dict] = []
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    for meta, distance in zip(metadatas, distances):
        if not _matches_filters(meta, filters):
            continue

        p = float(meta.get("price_numeric", 0))
        car = {k: v for k, v in meta.items() if k != "price_numeric"}
        car["Price"] = f"{int(p):,} EGP"
        car["match_score"] = 0.0
        car["match_reasons"] = []
        score, reasons = _score_candidate(meta, filters, distance, target_price)
        car["match_score"] = score
        car["match_reasons"] = reasons
        cars.append(car)

    cars.sort(key=lambda item: item.get("match_score", 0), reverse=True)

    return cars[:n_results]
