import re
from dataclasses import dataclass

from bioagents.core.cluster import similarity
from bioagents.workflows.travel.classification import ClassifiedHypothesis
from bioagents.workflows.travel.models import ACTIVITY_TYPES, TravelPlan, TravelRequest


PLACEHOLDER_TITLES = {
    "morning plan",
    "afternoon plan",
    "evening plan",
    "activity",
    "planned activity",
    "verified-later activity block",
    "tbd",
    "to be decided",
}
PROHIBITED_ROUTE_PHRASES = [
    "minimize travel",
    "minimizing travel time",
    "optimal route",
    "shortest route",
    "most efficient route",
    "all locations are within walking distance",
    "exact journey duration",
    "verified proximity",
    "avoids backtracking",
    "closest option",
]
MONEY_PATTERN = re.compile(
    r"[$€£¥]|\b(?:USD|EUR|GBP|CAD|JPY)\b|\b\d+(?:[.,]\d+)?\s*(?:USD|EUR|GBP|CAD|JPY)\b",
    re.IGNORECASE,
)
CURRENCY_SYMBOLS = {
    "USD": "$",
    "CAD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
}
CURRENCY_CODES = {"USD", "EUR", "GBP", "CAD", "JPY"}
CONVERSION_PATTERN = re.compile(r"\b(converted|conversion|convert)\b|\bfrom\s+(?:euros?|pounds?|yen|cad|usd|eur|gbp|jpy)\b", re.IGNORECASE)
REQUESTED_AMOUNT_PATTERN = re.compile(
    r"(?:[$€£¥]\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(USD|EUR|GBP|CAD|JPY)\b)",
    re.IGNORECASE,
)
TOTAL_CLAIM_PATTERN = re.compile(r"\b(?:estimated\s+)?(?:total|expenditure|overall|trip)\b", re.IGNORECASE)
MONETARY_CONTRADICTION_TOLERANCE_RATIO = 0.05
MONETARY_CONTRADICTION_TOLERANCE_ABSOLUTE = 50.0


@dataclass
class ValidationIssue:
    path: str
    message: str
    category: str

    def format(self) -> str:
        return f"{self.path}: {self.message}"


def validate_travel_plan(
    plan: TravelPlan,
    request: TravelRequest,
    insights: list[ClassifiedHypothesis],
    strict_llm: bool = True,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    valid_ids = {insight.id for insight in insights}
    _validate_structure(plan, request, valid_ids, issues)
    _validate_budget(plan, request, issues)
    _validate_text(plan, request, issues)
    _validate_semantics(plan, issues, strict_llm)
    return issues


def dominant_category(issues: list[ValidationIssue]) -> str:
    if not issues:
        return ""
    priority = [
        "currency_validation_failed",
        "budget_validation_failed",
        "semantic_validation_failed",
        "schema_validation_failed",
    ]
    categories = {issue.category for issue in issues}
    for category in priority:
        if category in categories:
            return category
    return issues[0].category


def _validate_structure(
    plan: TravelPlan,
    request: TravelRequest,
    valid_ids: set[str],
    issues: list[ValidationIssue],
) -> None:
    if plan.schema_version != "1.0":
        issues.append(_issue("schema_version", "must be 1.0", "schema_validation_failed"))
    if plan.destination != request.destination:
        issues.append(_issue("destination", "must match requested destination", "schema_validation_failed"))
    if plan.currency != request.currency:
        issues.append(_issue("currency", "must match requested currency", "currency_validation_failed"))
    if plan.days != request.days or len(plan.itinerary) != request.days:
        issues.append(_issue("itinerary", "must contain exactly the requested number of days", "schema_validation_failed"))
    expected_days = list(range(1, request.days + 1))
    actual_days = [day.day for day in plan.itinerary]
    if actual_days != expected_days:
        issues.append(_issue("itinerary", "day numbers must be sequential from 1 through requested days", "schema_validation_failed"))
    for day_index, day in enumerate(plan.itinerary):
        if not day.activities:
            issues.append(_issue(f"itinerary[{day_index}].activities", "must contain at least one activity", "schema_validation_failed"))
        if len(day.theme) > 90:
            issues.append(_issue(f"itinerary[{day_index}].theme", "theme must be concise", "semantic_validation_failed"))
        for activity_index, activity in enumerate(day.activities):
            path = f"itinerary[{day_index}].activities[{activity_index}]"
            if activity.activity_type not in ACTIVITY_TYPES:
                issues.append(_issue(f"{path}.activity_type", "activity_type is not allowed", "schema_validation_failed"))
            if not activity.title.strip():
                issues.append(_issue(f"{path}.title", "title is required", "schema_validation_failed"))
            if activity.title.strip().lower() in PLACEHOLDER_TITLES:
                issues.append(_issue(f"{path}.title", "placeholder title is not allowed", "semantic_validation_failed"))
            for insight_id in activity.source_insight_ids:
                if insight_id not in valid_ids:
                    issues.append(_issue(f"{path}.source_insight_ids", f"unknown insight id {insight_id}", "schema_validation_failed"))
            if activity.estimated_cost is not None and activity.estimated_cost < 0:
                issues.append(_issue(f"{path}.estimated_cost", "activity cost must not be negative", "budget_validation_failed"))


def _validate_budget(plan: TravelPlan, request: TravelRequest, issues: list[ValidationIssue]) -> None:
    if abs(plan.requested_budget - request.budget) > 0.01:
        issues.append(_issue("requested_budget", "must equal requested budget", "budget_validation_failed"))
    categories: set[str] = set()
    total = 0.0
    for index, item in enumerate(plan.budget_breakdown):
        category = _normalize(item.category)
        if not category:
            issues.append(_issue(f"budget_breakdown[{index}].category", "category is required", "budget_validation_failed"))
        if category in categories:
            issues.append(_issue("budget_breakdown", f"duplicate category {item.category}", "budget_validation_failed"))
        categories.add(category)
        if item.estimated_cost < 0:
            issues.append(_issue(f"budget_breakdown[{index}].estimated_cost", "budget item cost must not be negative", "budget_validation_failed"))
        total += item.estimated_cost
    if request.include_lodging_in_budget and "lodging" not in categories:
        issues.append(_issue("budget_breakdown", "lodging must be included", "budget_validation_failed"))
    if not request.include_lodging_in_budget and "lodging" in categories:
        issues.append(_issue("budget_breakdown", "lodging must not be counted", "budget_validation_failed"))
    if request.include_flights_in_budget and "flights" not in categories:
        issues.append(_issue("budget_breakdown", "flights must be included", "budget_validation_failed"))
    if not request.include_flights_in_budget and "flights" in categories:
        issues.append(_issue("budget_breakdown", "flights must not be counted", "budget_validation_failed"))
    if plan.estimated_total > request.budget:
        issues.append(_issue("estimated_total", "must not exceed requested budget", "budget_validation_failed"))
    if plan.unallocated_budget < 0:
        issues.append(_issue("unallocated_budget", "must not be negative", "budget_validation_failed"))
    if abs(plan.estimated_total + plan.unallocated_budget - request.budget) > 0.01:
        issues.append(_issue("unallocated_budget", "estimated_total plus unallocated_budget must equal requested budget", "budget_validation_failed"))


def _validate_text(plan: TravelPlan, request: TravelRequest, issues: list[ValidationIssue]) -> None:
    for path, value in _text_fields(plan):
        if path == "currency":
            continue
        _validate_monetary_text(path, value, plan, request, issues)
        lowered = value.lower()
        for phrase in PROHIBITED_ROUTE_PHRASES:
            if phrase in lowered:
                issues.append(_issue(path, f"contains unsupported route certainty phrase '{phrase}'", "semantic_validation_failed"))
        for avoid in request.avoid:
            if avoid and avoid.lower() in lowered:
                issues.append(_issue(path, f"contradicts avoid constraint '{avoid}'", "semantic_validation_failed"))
    _validate_route_verification(plan, issues)


def _validate_monetary_text(
    path: str,
    value: str,
    plan: TravelPlan,
    request: TravelRequest,
    issues: list[ValidationIssue],
) -> None:
    if not MONEY_PATTERN.search(value) and not CONVERSION_PATTERN.search(value):
        return
    requested_currency = request.currency.upper()
    upper = value.upper()
    for code in CURRENCY_CODES - {requested_currency}:
        if re.search(rf"\b{code}\b", upper):
            issues.append(_issue(path, f"foreign currency code {code} is not allowed", "currency_validation_failed"))
    requested_symbol = CURRENCY_SYMBOLS.get(requested_currency)
    for code, symbol in CURRENCY_SYMBOLS.items():
        if code != requested_currency and symbol != requested_symbol and symbol in value:
            issues.append(_issue(path, f"foreign currency symbol {symbol} is not allowed", "currency_validation_failed"))
    if CONVERSION_PATTERN.search(value):
        issues.append(_issue(path, "currency conversion language is not allowed", "currency_validation_failed"))
    if TOTAL_CLAIM_PATTERN.search(value):
        for amount in _requested_currency_amounts(value, requested_currency):
            tolerance = max(
                MONETARY_CONTRADICTION_TOLERANCE_ABSOLUTE,
                plan.estimated_total * MONETARY_CONTRADICTION_TOLERANCE_RATIO,
            )
            if abs(amount - plan.estimated_total) > tolerance:
                issues.append(
                    _issue(
                        path,
                        f"prose amount {amount:.2f} conflicts with estimated_total {plan.estimated_total:.2f}",
                        "currency_validation_failed",
                    )
                )


def _requested_currency_amounts(value: str, requested_currency: str) -> list[float]:
    amounts: list[float] = []
    requested_symbol = CURRENCY_SYMBOLS.get(requested_currency)
    for match in REQUESTED_AMOUNT_PATTERN.finditer(value):
        symbol_amount, code_amount, code = match.groups()
        if symbol_amount is not None and requested_symbol and match.group(0).strip().startswith(requested_symbol):
            amounts.append(float(symbol_amount.replace(",", "")))
        elif code and code.upper() == requested_currency:
            amounts.append(float(code_amount.replace(",", "")))
    return amounts


def _validate_route_verification(plan: TravelPlan, issues: list[ValidationIssue]) -> None:
    text = " ".join(plan.verification_required).lower()
    coverage = {
        "routes": bool(re.search(r"\brout(?:e|es|ing)\b", text)),
        "distance": "distance" in text or "distances" in text,
        "accessibility": "accessibility" in text or "accessible" in text,
        "travel times": bool(re.search(r"\b(?:travel time|travel times|journey time|journey times|transit time|transit times|transit duration|transit durations)\b", text)),
    }
    for concept, present in coverage.items():
        if not present:
            issues.append(_issue("verification_required", f"missing semantic coverage for {concept}", "semantic_validation_failed"))


def _validate_semantics(plan: TravelPlan, issues: list[ValidationIssue], strict_llm: bool) -> None:
    seen_titles: dict[str, str] = {}
    descriptions: list[tuple[str, str]] = []
    for day_index, day in enumerate(plan.itinerary):
        for activity_index, activity in enumerate(day.activities):
            path = f"itinerary[{day_index}].activities[{activity_index}]"
            title_key = _normalize(activity.title)
            if title_key in seen_titles:
                issues.append(_issue(f"{path}.title", "duplicate activity title", "semantic_validation_failed"))
            seen_titles[title_key] = path
            if _looks_like_budget(activity.title + " " + activity.description):
                issues.append(_issue(path, "budget advice cannot be an itinerary activity", "semantic_validation_failed"))
            if activity.activity_type == "attraction" and _looks_like_generic_transport(activity.description):
                issues.append(_issue(path, "generic transport guidance cannot be a sightseeing activity", "semantic_validation_failed"))
            if activity.activity_type == "transport" and "airport" in (activity.title + " " + activity.description).lower():
                if day.day not in {1, plan.days}:
                    issues.append(_issue(path, "airport transfer can appear only on day 1 or final day", "semantic_validation_failed"))
            descriptions.append((f"{path}.description", activity.description))
    for index, (path, description) in enumerate(descriptions):
        key = _normalize(description)
        for other_path, other_description in descriptions[index + 1 :]:
            if key and key == _normalize(other_description):
                issues.append(_issue(other_path, "duplicate activity description", "semantic_validation_failed"))
            elif strict_llm and similarity(description, other_description) >= 0.92:
                issues.append(_issue(other_path, "near-identical activity description", "semantic_validation_failed"))


def _text_fields(plan: TravelPlan) -> list[tuple[str, str]]:
    fields = [
        ("destination", plan.destination),
        ("currency", plan.currency),
        ("summary", plan.summary),
    ]
    for name in ("assumptions", "local_transport_plan", "food_recommendations", "booking_priorities", "cautions", "verification_required", "swarm_insights"):
        for index, item in enumerate(getattr(plan, name)):
            fields.append((f"{name}[{index}]", item))
    for day_index, day in enumerate(plan.itinerary):
        fields.append((f"itinerary[{day_index}].theme", day.theme))
        for activity_index, activity in enumerate(day.activities):
            prefix = f"itinerary[{day_index}].activities[{activity_index}]"
            fields.extend(
                [
                    (f"{prefix}.time_of_day", activity.time_of_day),
                    (f"{prefix}.activity_type", activity.activity_type),
                    (f"{prefix}.title", activity.title),
                    (f"{prefix}.description", activity.description),
                    (f"{prefix}.location_or_area", activity.location_or_area or ""),
                    (f"{prefix}.transport_note", activity.transport_note or ""),
                    (f"{prefix}.reservation_note", activity.reservation_note or ""),
                ]
            )
    for index, item in enumerate(plan.budget_breakdown):
        fields.extend(
            [
                (f"budget_breakdown[{index}].category", item.category),
                (f"budget_breakdown[{index}].notes", item.notes or ""),
            ]
        )
    return fields


def _looks_like_budget(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("budget", "allocation", "reserve", "cost-control"))


def _looks_like_generic_transport(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("airport transfer", "local transport", "transit schedules"))


def _normalize(text: str) -> str:
    key = re.sub(r"\W+", " ", text).strip().lower()
    synonyms = {
        "hotel": "lodging",
        "accommodation": "lodging",
        "accommodations": "lodging",
        "flight": "flights",
        "airfare": "flights",
        "air travel": "flights",
        "transport": "local transport",
        "transportation": "local transport",
        "dining": "food",
        "meals": "food",
        "meal": "food",
        "activity": "activities",
        "attractions": "activities",
        "attraction": "activities",
    }
    return synonyms.get(key, key)


def _issue(path: str, message: str, category: str) -> ValidationIssue:
    return ValidationIssue(path=path, message=message, category=category)
