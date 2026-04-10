"""
Gemini agent with two tools:
  • predict_price  – calls the ML regression model
  • search_cars    – queries the ChromaDB vector store

Uses Gemini function calling to decide which tools to invoke and when.
"""

import json
import os
import re
from typing import Any

import google.generativeai as genai

from backend import predictor as predictor_module
from backend.vector_store import search_cars

predict_price = predictor_module.predict_price

genai.configure(api_key=os.environ["GEMINI_API_KEY"])

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are Motori, a friendly AI car advisor for an Egyptian used-car marketplace.

Your workflow:
1. Greet the user and ask about their needs (car type, brand, year, budget hint, usage).
2. Once you have enough context, call predict_price to estimate the fair market price.
3. Then call search_cars using the predicted price band (price_min / price_max) and a
   descriptive query built from what the user told you.
4. Present the top results clearly — show brand, model, year, price, and key specs.
5. Answer follow-up questions; re-search if the user changes preferences.

Rules:
- Match the user's language (Arabic or English).
- Never fabricate car listings — only present results from search_cars.
- If search_cars returns no results, tell the user and suggest broadening criteria.
- Keep responses concise and structured.
""".strip()

# ── Tool definitions ─────────────────────────────────────────────────────────
_TOOLS = genai.protos.Tool(
    function_declarations=[
        genai.protos.FunctionDeclaration(
            name="predict_price",
            description=(
                "Predict the expected market price (EGP) for a used car given its features."
            ),
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "Brand": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description="Car brand, e.g. Kia, Hyundai, Toyota",
                    ),
                    "Model": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description="Car model name, e.g. Sportage, Elantra, Corolla",
                    ),
                    "Year": genai.protos.Schema(
                        type=genai.protos.Type.INTEGER,
                        description="Manufacturing year, e.g. 2019",
                    ),
                    "car_type": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description="One of: SUV, Sedan, Hatchback",
                    ),
                },
                required=[],
            ),
        ),
        genai.protos.FunctionDeclaration(
            name="search_cars",
            description=(
                "Search real car listings within a price range that match the user's needs."
            ),
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "query_text": genai.protos.Schema(
                        type=genai.protos.Type.STRING,
                        description=(
                            "Natural-language description of the desired car, "
                            "e.g. 'family SUV 2019 good condition low mileage'"
                        ),
                    ),
                    "price_min": genai.protos.Schema(
                        type=genai.protos.Type.NUMBER,
                        description="Minimum acceptable price in EGP",
                    ),
                    "price_max": genai.protos.Schema(
                        type=genai.protos.Type.NUMBER,
                        description="Maximum acceptable price in EGP",
                    ),
                    "n_results": genai.protos.Schema(
                        type=genai.protos.Type.INTEGER,
                        description="Number of results to return (default 5)",
                    ),
                },
                required=["query_text", "price_min", "price_max"],
            ),
        ),
    ]
)

_gemini = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    tools=[_TOOLS],
    system_instruction=SYSTEM_PROMPT,
)

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _normalize_message(message: str) -> str:
    normalized = message.translate(_ARABIC_DIGITS).replace("،", ",")
    return re.sub(r"\s+", " ", normalized).strip().lower()


def _match_encoder_value(column: str, message: str) -> str | None:
    encoder = predictor_module._encoders.get(column)
    if encoder is None:
        return None

    message_lower = _normalize_message(message)
    values = sorted((str(item) for item in encoder.classes_), key=len, reverse=True)
    for value in values:
        normalized = _normalize_message(value)
        if normalized and normalized in message_lower:
            return value
    return None


def _parse_scaled_number(raw_value: str, suffix: str | None) -> int:
    value = float(raw_value.replace(",", ""))
    suffix = _normalize_message(suffix or "")
    if suffix in {"m", "mn", "million", "مليون", "ملايين"}:
        value *= 1_000_000
    elif suffix in {"k", "thousand", "الف", "ألف"}:
        value *= 1_000
    return int(value)


def _extract_year(message: str) -> int | None:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", _normalize_message(message))
    return int(match.group(1)) if match else None


def _extract_budget(message: str) -> int | None:
    text = _normalize_message(message)
    contextual_pattern = re.compile(
        r"(?:budget|around|about|within|under|below|max|price|cost|ميزانية|بميزانية|في حدود|حوالي|بسعر|سعر|اقل من|تحت)\s*"
        r"(\d[\d,]*\.?\d*)\s*(m|mn|million|k|thousand|مليون|ملايين|الف|ألف)?"
    )
    for match in contextual_pattern.finditer(text):
        raw_value = match.group(1)
        suffix = match.group(2)
        trailing = text[match.end(): match.end() + 14]
        leading = text[max(0, match.start() - 12): match.start()]
        if any(token in trailing for token in ["km", "كيلو", "كيلومتر"]):
            continue
        if any(token in leading for token in ["ماشية", "mileage", "ممشى", "ممشية"]):
            continue
        value = _parse_scaled_number(raw_value, suffix)
        if 1950 <= value <= 2035:
            continue
        if value >= 50_000:
            return value
    return None


def _extract_city(message: str) -> str | None:
    text = _normalize_message(message)
    city_aliases = {
        "القاهرة": "Cairo",
        "القاهره": "Cairo",
        "cairo": "Cairo",
        "الاسكندرية": "Alexandria",
        "الإسكندرية": "Alexandria",
        "اسكندرية": "Alexandria",
        "alexandria": "Alexandria",
        "الجيزة": "Giza",
        "جيزة": "Giza",
        "giza": "Giza",
        "التجمع": "Tagamo3 - New Cairo",
        "new cairo": "Tagamo3 - New Cairo",
        "مدينة نصر": "Nasr city",
        "nasr city": "Nasr city",
        "6 اكتوبر": "6 October",
        "6 october": "6 October",
        "المهندسين": "Mohandessin",
        "mohandessin": "Mohandessin",
    }
    for token, city in city_aliases.items():
        if token in text:
            return city
    return _match_encoder_value("City", message)


def _extract_year_preferences(message: str) -> dict[str, int]:
    text = _normalize_message(message)
    year = _extract_year(text)
    if year is None:
        return {}

    if re.search(rf"(from|after|>=|\+|من)\s*{year}", text) or f"{year}+" in text:
        return {"year_min": year, "year_target": year}
    if re.search(rf"(before|older|<=|حتى|لحد)\s*{year}", text):
        return {"year_max": year, "year_target": year}
    return {"year_target": year, "Year": year}


def _extract_mileage_preferences(message: str) -> dict[str, int]:
    text = _normalize_message(message)
    mileage_pattern = re.compile(
        r"(?P<prefix>اقل من|أقل من|under|less than|below|maximum|max|up to|اكثر من|أكثر من|above|over|minimum|min)?\s*"
        r"(?P<value>\d[\d,]*\.?\d*)\s*(?P<scale>k|thousand|الف|ألف)?\s*"
        r"(?P<unit>km|kilometer|kilometers|كيلو|كيلومتر|كيلومترات)"
    )
    match = mileage_pattern.search(text)
    if not match:
        mileage_keywords = re.compile(
            r"(?:mileage|ماشية|مشيه|ممشى|ممشية)\D{0,10}(\d[\d,]*\.?\d*)\s*(k|thousand|الف|ألف)?"
        )
        loose = mileage_keywords.search(text)
        if not loose:
            return {}
        return {"mileage_max": _parse_scaled_number(loose.group(1), loose.group(2))}

    value = _parse_scaled_number(match.group("value"), match.group("scale"))
    prefix = _normalize_message(match.group("prefix") or "")
    if prefix in {"اكثر من", "أكثر من", "above", "over", "minimum", "min"}:
        return {"mileage_min": value}
    return {"mileage_max": value}


def _extract_car_type(message: str) -> str | None:
    message_lower = _normalize_message(message)
    car_type_aliases = {
        "SUV": ["suv", "جيب", "family suv", "crossover"],
        "Sedan": ["sedan", "سيدان", "صالون"],
        "Hatchback": ["hatchback", "هاتشباك", "small car"],
    }
    for car_type, aliases in car_type_aliases.items():
        if any(alias in message_lower for alias in aliases):
            return car_type
    return None


def _extract_transmission(message: str) -> str | None:
    text = _normalize_message(message)
    if any(token in text for token in ["automatic", "auto", "اوتوماتيك", "أوتوماتيك"]):
        return "Yes"
    if any(token in text for token in ["manual", "مانيوال"]):
        return "No"
    return None


def _extract_preferences(message: str) -> dict[str, Any]:
    prefs: dict[str, Any] = {}

    brand = _match_encoder_value("Brand", message)
    model = _match_encoder_value("Model", message)
    car_type = _extract_car_type(message)
    budget = _extract_budget(message)
    transmission = _extract_transmission(message)
    color = _match_encoder_value("Color", message)
    city = _extract_city(message)
    year_prefs = _extract_year_preferences(message)
    mileage_prefs = _extract_mileage_preferences(message)

    if brand:
        prefs["Brand"] = brand
    if model:
        prefs["Model"] = model
    if car_type:
        prefs["car_type"] = car_type
    if budget:
        prefs["budget"] = budget
    if transmission:
        prefs["Automatic Transmission"] = transmission
    if color:
        prefs["Color"] = color
    if city:
        prefs["City"] = city

    prefs.update(year_prefs)
    prefs.update(mileage_prefs)

    return prefs


def _format_price(value: float | int) -> str:
    return f"{int(value):,} EGP"


def _is_meta_question(message: str) -> bool:
    text = _normalize_message(message)
    meta_tokens = [
        "gemini",
        "جيميني",
        "انت مين",
        "who are you",
        "what model",
        "ايه الموديل",
        "which model",
    ]
    car_tokens = [
        "kia",
        "toyota",
        "hyundai",
        "bmw",
        "suv",
        "sedan",
        "car",
        "عربية",
        "عربيه",
        "موديل",
        "brand",
        "price",
        "سعر",
    ]
    return any(token in text for token in meta_tokens) and not any(token in text for token in car_tokens)


def _build_meta_reply() -> str:
    return (
        "Gemini generation is currently unavailable on this API key because the quota is exhausted. "
        "Right now the app is using the local recommendation fallback for price prediction and ranking."
    )


def _build_clarification_reply(preferences: dict[str, Any], has_budget: bool) -> str | None:
    missing: list[str] = []
    if not preferences.get("Brand"):
        missing.append("brand")
    if not preferences.get("Model"):
        missing.append("model")
    if not preferences.get("Year") and not preferences.get("year_target") and not has_budget:
        missing.append("year")

    if not missing:
        return None

    if len(missing) == 1:
        ask = missing[0]
    elif len(missing) == 2:
        ask = f"{missing[0]} and {missing[1]}"
    else:
        ask = ", ".join(missing[:-1]) + f", and {missing[-1]}"

    return (
        f"Before I predict the price accurately, I need the {ask}. "
        "Example: Kia Sportage 2020 automatic in Cairo under 100,000 km."
    )


def _build_prediction_features(preferences: dict[str, Any]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for field in predictor_module._features:
        if field in preferences:
            features[field] = preferences[field]
    if "Year" not in features and preferences.get("year_target"):
        features["Year"] = preferences["year_target"]
    return features


def _build_search_filters(preferences: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    passthrough_fields = [
        "Brand",
        "Model",
        "car_type",
        "Color",
        "City",
        "Automatic Transmission",
        "mileage_min",
        "mileage_max",
        "year_min",
        "year_max",
        "year_target",
    ]
    for field in passthrough_fields:
        if preferences.get(field) is not None:
            filters[field] = preferences[field]
    return filters


def _build_query_text(preferences: dict[str, Any], user_message: str) -> str:
    query_parts = [
        str(preferences[field])
        for field in ["Brand", "Model", "car_type", "Color", "City"]
        if preferences.get(field)
    ]
    if preferences.get("Automatic Transmission") == "Yes":
        query_parts.append("automatic")
    elif preferences.get("Automatic Transmission") == "No":
        query_parts.append("manual")
    if preferences.get("year_target"):
        query_parts.append(str(preferences["year_target"]))
    if preferences.get("mileage_max"):
        query_parts.append(f"under {preferences['mileage_max']} km")
    return " ".join(query_parts) if query_parts else user_message


def _summarize_best_car(car: dict[str, Any]) -> str:
    priority_fields = [
        ("Brand", car.get("Brand")),
        ("Model", car.get("Model")),
        ("Year", car.get("Year")),
        ("Price", car.get("Price")),
        ("Mileage", car.get("Mileage")),
        ("City", car.get("City")),
        ("Automatic Transmission", car.get("Automatic Transmission")),
        ("Color", car.get("Color")),
        ("car_type", car.get("car_type")),
    ]
    return " | ".join(f"{label}: {value}" for label, value in priority_fields if value)


def _fallback_agent_turn(
    history: list[dict],
    user_message: str,
) -> tuple[str, list[dict], dict[str, Any] | None, list[dict]]:
    if _is_meta_question(user_message):
        final_text = _build_meta_reply()
        new_history = history + [
            {"role": "user", "content": user_message},
            {"role": "model", "content": final_text},
        ]
        return final_text, new_history, None, []

    prefs = _extract_preferences(user_message)
    budget = prefs.get("budget")

    if not prefs and not budget:
        final_text = (
            "I can help better if you send more details like brand, model, year, budget, city, transmission, "
            "or mileage limit. Example: Kia Sportage 2020 automatic أقل من 100 ألف كيلو في القاهرة بميزانية 1.5 مليون."
        )
        new_history = history + [
            {"role": "user", "content": user_message},
            {"role": "model", "content": final_text},
        ]
        return final_text, new_history, None, []

    clarification = _build_clarification_reply(prefs, has_budget=bool(budget))
    if clarification:
        new_history = history + [
            {"role": "user", "content": user_message},
            {"role": "model", "content": clarification},
        ]
        return clarification, new_history, None, []

    prediction_features = _build_prediction_features(prefs)
    prediction = predict_price(prediction_features) if prediction_features else None

    if prediction:
        price_min = prediction["price_min"]
        price_max = prediction["price_max"]
    elif budget:
        price_min = round(budget * 0.85, -3)
        price_max = round(budget * 1.15, -3)
    else:
        price_min = 0
        price_max = 10**9

    if budget:
        budget_min = round(budget * 0.85, -3)
        budget_max = round(budget * 1.15, -3)
        overlap_min = max(price_min, budget_min)
        overlap_max = min(price_max, budget_max)
        if overlap_min < overlap_max:
            price_min, price_max = overlap_min, overlap_max
        else:
            price_min, price_max = budget_min, budget_max

    filters = _build_search_filters(prefs)
    query_text = _build_query_text(prefs, user_message)
    candidates = search_cars(
        query_text=query_text,
        price_min=float(price_min),
        price_max=float(price_max),
        n_results=6,
        filters=filters,
        target_price=prediction["predicted_price"] if prediction else budget,
    )

    if not candidates and prediction:
        wider_min = round(prediction["predicted_price"] * 0.7, -3)
        wider_max = round(prediction["predicted_price"] * 1.3, -3)
        candidates = search_cars(
            query_text=query_text,
            price_min=float(wider_min),
            price_max=float(wider_max),
            n_results=6,
            filters=filters,
            target_price=prediction["predicted_price"],
        )

    best_car = candidates[0] if candidates else None
    recommendations = candidates[1:] if len(candidates) > 1 else []

    lines = []
    if prediction:
        lines.append(f"Predicted Price for this Car is : {_format_price(prediction['predicted_price'])}")
        lines.append(f"Search Range : {_format_price(price_min)} - {_format_price(price_max)}")
    elif budget:
        lines.append(f"Search Range : {_format_price(price_min)} - {_format_price(price_max)}")

    if best_car:
        lines.append("")
        lines.append("Best Match :")
        lines.append(_summarize_best_car(best_car))
        if best_car.get("match_reasons"):
            lines.append("Why this one: " + ", ".join(best_car["match_reasons"]))
    if recommendations:
        lines.append("")
        lines.append("Recommendations :")
        for index, car in enumerate(recommendations, start=1):
            lines.append(
                f"{index}. {car.get('Brand', '')} {car.get('Model', '')} {car.get('Year', '')} - {car.get('Price', 'N/A')}"
            )
    else:
        lines.append("")
        lines.append("No matching listings were found in this range. Try a broader budget or fewer filters.")

    final_text = "\n".join(lines)
    new_history = history + [
        {"role": "user", "content": user_message},
        {"role": "model", "content": final_text},
    ]
    return final_text, new_history, best_car, recommendations


# ── Public API ───────────────────────────────────────────────────────────────
def run_agent_turn(
    history: list[dict],
    user_message: str,
) -> tuple[str, list[dict], dict[str, Any] | None, list[dict]]:
    """
    Process one user message through the Gemini agentic loop.

    Parameters
    ----------
    history      : list of {"role": "user"|"model", "content": str}
    user_message : the new user input

    Returns
    -------
    final_text  : agent's reply text
    new_history : updated history (append to session)
    best_car    : highest ranked car dict
    suggestions : remaining ranked car dicts
    """
    try:
        chat = _gemini.start_chat(
            history=[
                {"role": m["role"], "parts": [m["content"]]}
                for m in history
            ]
        )

        response = chat.send_message(user_message)
        found_cars: list[dict] = []

        # Agentic loop: resolve all tool calls before returning text
        while True:
            part = response.candidates[0].content.parts[0]
            if not part.HasField("function_call"):
                break

            fc = part.function_call
            fn_name = fc.name
            fn_args = dict(fc.args)

            if fn_name == "predict_price":
                tool_result = predict_price(fn_args)
            elif fn_name == "search_cars":
                tool_result = search_cars(
                    query_text=fn_args.get("query_text", ""),
                    price_min=float(fn_args.get("price_min", 0)),
                    price_max=float(fn_args.get("price_max", 1e9)),
                    n_results=int(fn_args.get("n_results", 5)),
                )
                found_cars = tool_result
            else:
                tool_result = {"error": f"Unknown tool: {fn_name}"}

            response = chat.send_message(
                genai.protos.Content(
                    parts=[
                        genai.protos.Part(
                            function_response=genai.protos.FunctionResponse(
                                name=fn_name,
                                response={
                                    "result": json.dumps(
                                        tool_result, ensure_ascii=False
                                    )
                                },
                            )
                        )
                    ]
                )
            )

        final_text = response.text

        new_history = history + [
            {"role": "user",  "content": user_message},
            {"role": "model", "content": final_text},
        ]

        best_car = found_cars[0] if found_cars else None
        recommendations = found_cars[1:] if len(found_cars) > 1 else []
        return final_text, new_history, best_car, recommendations
    except Exception:
        return _fallback_agent_turn(history, user_message)
