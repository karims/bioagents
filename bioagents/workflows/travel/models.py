from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = "1.0"
ACTIVITY_TYPES = {
    "attraction",
    "museum",
    "architecture",
    "neighborhood",
    "food",
    "wine",
    "transport",
    "rest",
    "shopping",
    "entertainment",
    "other",
}


def normalize_csv(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        items = value.split(",")
    return [str(item).strip() for item in items if str(item).strip()]


@dataclass
class TravelRequest:
    destination: str
    days: int
    budget: float
    currency: str = "USD"
    travelers: int = 1
    adults: int = 1
    children: int = 0
    interests: list[str] = field(default_factory=list)
    origin: str | None = None
    start_date: str | None = None
    trip_style: str = "leisure"
    pace: str = "balanced"
    lodging_preference: str = "hotel"
    local_transport: str = "mixed"
    airport_transfer: str = "unspecified"
    food_preferences: list[str] = field(default_factory=list)
    dietary_restrictions: list[str] = field(default_factory=list)
    must_see: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    accessibility_needs: list[str] = field(default_factory=list)
    nightlife: bool = False
    car_rental: bool = False
    include_flights_in_budget: bool = False
    include_lodging_in_budget: bool = True
    arrival_time: str | None = None
    departure_time: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        self.destination = self.destination.strip()
        self.currency = self.currency.strip().upper() or "USD"
        self.trip_style = self.trip_style.strip() or "leisure"
        self.pace = self.pace.strip()
        self.local_transport = self.local_transport.strip()
        self.airport_transfer = self.airport_transfer.strip()
        self.interests = normalize_csv(self.interests)
        self.food_preferences = normalize_csv(self.food_preferences)
        self.dietary_restrictions = normalize_csv(self.dietary_restrictions)
        self.must_see = normalize_csv(self.must_see)
        self.avoid = normalize_csv(self.avoid)
        self.accessibility_needs = normalize_csv(self.accessibility_needs)
        self._validate()

    def _validate(self) -> None:
        if not self.destination:
            raise ValueError("destination must not be empty")
        if len(self.currency) != 3 or not self.currency.isalpha():
            raise ValueError("currency must be a single three-letter alphabetic code")
        if self.days < 1:
            raise ValueError("days must be at least 1")
        if self.budget <= 0:
            raise ValueError("budget must be greater than 0")
        if self.travelers < 1:
            raise ValueError("travelers must be at least 1")
        if self.adults < 1:
            raise ValueError("adults must be at least 1")
        if self.children < 0:
            raise ValueError("children must not be negative")
        if self.adults + self.children != self.travelers:
            raise ValueError("adults plus children must equal travelers")
        if self.pace not in {"relaxed", "balanced", "packed"}:
            raise ValueError("pace must be one of: relaxed, balanced, packed")
        if self.local_transport not in {
            "walking",
            "public_transit",
            "taxi",
            "rideshare",
            "rental_car",
            "mixed",
        }:
            raise ValueError(
                "local_transport must be one of: walking, public_transit, taxi, rideshare, rental_car, mixed"
            )
        if self.airport_transfer not in {
            "unspecified",
            "public_transit",
            "taxi",
            "rideshare",
            "private_transfer",
            "rental_car",
        }:
            raise ValueError(
                "airport_transfer must be one of: unspecified, public_transit, taxi, rideshare, private_transfer, rental_car"
            )


@dataclass
class TravelActivity:
    time_of_day: str
    activity_type: str
    title: str
    description: str
    estimated_cost: float | None = None
    location_or_area: str | None = None
    transport_note: str | None = None
    reservation_note: str | None = None
    source_insight_ids: list[str] = field(default_factory=list)


@dataclass
class TravelDay:
    day: int
    theme: str
    activities: list[TravelActivity]


@dataclass
class BudgetItem:
    category: str
    estimated_cost: float
    notes: str | None = None


@dataclass
class TravelPlan:
    destination: str
    days: int
    travelers: int
    currency: str
    requested_budget: float
    estimated_total: float
    unallocated_budget: float
    summary: str
    assumptions: list[str]
    itinerary: list[TravelDay]
    budget_breakdown: list[BudgetItem]
    local_transport_plan: list[str]
    food_recommendations: list[str]
    booking_priorities: list[str]
    cautions: list[str]
    verification_required: list[str]
    swarm_insights: list[str]
    schema_version: str = SCHEMA_VERSION


def travel_plan_to_dict(plan: TravelPlan) -> dict[str, Any]:
    payload = asdict(plan)
    return {"schema_version": payload.pop("schema_version"), **payload}


def travel_plan_from_dict(payload: dict[str, Any]) -> TravelPlan:
    required = set(_travel_plan_properties().keys())
    missing = sorted(required - payload.keys())
    extra = sorted(payload.keys() - required)
    if missing:
        raise ValueError(f"TravelPlan missing required fields: {', '.join(missing)}")
    if extra:
        raise ValueError(f"TravelPlan has unexpected fields: {', '.join(extra)}")

    try:
        itinerary = [
            TravelDay(
                day=int(day["day"]),
                theme=str(day["theme"]),
                activities=[
                    TravelActivity(
                        time_of_day=str(activity["time_of_day"]),
                        activity_type=str(activity["activity_type"]),
                        title=str(activity["title"]),
                        description=str(activity["description"]),
                        estimated_cost=(
                            None
                            if activity.get("estimated_cost") is None
                            else float(activity["estimated_cost"])
                        ),
                        location_or_area=activity.get("location_or_area"),
                        transport_note=activity.get("transport_note"),
                        reservation_note=activity.get("reservation_note"),
                        source_insight_ids=[
                            str(item) for item in activity.get("source_insight_ids", [])
                        ],
                    )
                    for activity in day["activities"]
                ],
            )
            for day in payload["itinerary"]
        ]
        budget = [
            BudgetItem(
                category=str(item["category"]),
                estimated_cost=float(item["estimated_cost"]),
                notes=item.get("notes"),
            )
            for item in payload["budget_breakdown"]
        ]
        return TravelPlan(
            schema_version=str(payload["schema_version"]),
            destination=str(payload["destination"]),
            days=int(payload["days"]),
            travelers=int(payload["travelers"]),
            currency=str(payload["currency"]),
            requested_budget=float(payload["requested_budget"]),
            estimated_total=float(payload["estimated_total"]),
            unallocated_budget=float(payload["unallocated_budget"]),
            summary=str(payload["summary"]),
            assumptions=[str(item) for item in payload["assumptions"]],
            itinerary=itinerary,
            budget_breakdown=budget,
            local_transport_plan=[str(item) for item in payload["local_transport_plan"]],
            food_recommendations=[str(item) for item in payload["food_recommendations"]],
            booking_priorities=[str(item) for item in payload["booking_priorities"]],
            cautions=[str(item) for item in payload["cautions"]],
            verification_required=[str(item) for item in payload["verification_required"]],
            swarm_insights=[str(item) for item in payload["swarm_insights"]],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("TravelPlan has invalid nested structure") from exc


def build_travel_plan_json_schema(request: TravelRequest) -> dict[str, Any]:
    properties = _travel_plan_properties(request)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties.keys()),
    }


def preflight_json_schema(schema: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    _preflight_node(schema, "$", issues)
    return issues


def _preflight_node(schema: Any, path: str, issues: list[str]) -> None:
    if not isinstance(schema, dict):
        issues.append(f"{path}: schema node must be an object")
        return

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        issues.append(f"{path}: list-style nullable type is unsupported")
    if schema_type == "object":
        properties = schema.get("properties")
        required = schema.get("required")
        if not isinstance(properties, dict) or not properties:
            issues.append(f"{path}: object must define properties")
            properties = {}
        if schema.get("additionalProperties") is not False:
            issues.append(f"{path}: object must set additionalProperties=false")
        if not isinstance(required, list):
            issues.append(f"{path}: object must define required")
            required = []
        else:
            missing_required = sorted(set(properties) - set(required))
            unknown_required = sorted(set(required) - set(properties))
            if missing_required:
                issues.append(f"{path}: required is missing properties {missing_required}")
            if unknown_required:
                issues.append(f"{path}: required contains unknown properties {unknown_required}")
        for name, child in properties.items():
            _preflight_node(child, f"{path}.{name}", issues)
    elif schema_type == "array":
        if "items" not in schema:
            issues.append(f"{path}: array must define items")
        else:
            _preflight_node(schema["items"], f"{path}[]", issues)

    if "anyOf" in schema:
        any_of = schema["anyOf"]
        if not isinstance(any_of, list) or not any_of:
            issues.append(f"{path}: anyOf must be a non-empty list")
        else:
            for index, child in enumerate(any_of):
                _preflight_node(child, f"{path}.anyOf[{index}]", issues)

    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        issues.append(f"{path}: enum must be a non-empty list")
    if "const" in schema:
        _preflight_const_type(schema, path, issues)


def _preflight_const_type(schema: dict[str, Any], path: str, issues: list[str]) -> None:
    schema_type = schema.get("type")
    if not isinstance(schema_type, str):
        issues.append(f"{path}: const fields must include explicit type")
        return
    value = schema["const"]
    valid = (
        (schema_type == "string" and isinstance(value, str))
        or (schema_type == "integer" and isinstance(value, int) and not isinstance(value, bool))
        or (schema_type == "number" and isinstance(value, int | float) and not isinstance(value, bool))
        or (schema_type == "boolean" and isinstance(value, bool))
        or (schema_type == "null" and value is None)
    )
    if not valid:
        issues.append(f"{path}: const value does not match type {schema_type}")


def _travel_plan_properties(request: TravelRequest | None = None) -> dict[str, Any]:
    destination_schema = {"type": "string", "minLength": 1}
    days_schema = {"type": "integer", "minimum": 1}
    travelers_schema = {"type": "integer", "minimum": 1}
    currency_schema = {"type": "string", "minLength": 3, "maxLength": 3}
    budget_schema = {"type": "number", "minimum": 0}
    if request is not None:
        destination_schema = {"type": "string", "const": request.destination}
        days_schema = {"type": "integer", "const": request.days}
        travelers_schema = {"type": "integer", "const": request.travelers}
        currency_schema = {"type": "string", "const": request.currency}
        budget_schema = {"type": "number", "const": request.budget}
    return {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "destination": destination_schema,
        "days": days_schema,
        "travelers": travelers_schema,
        "currency": currency_schema,
        "requested_budget": budget_schema,
        "estimated_total": {"type": "number", "minimum": 0},
        "unallocated_budget": {"type": "number", "minimum": 0},
        "summary": {"type": "string", "minLength": 1},
        "assumptions": _string_array_schema(),
        "itinerary": {
            "type": "array",
            "minItems": request.days if request else 1,
            "maxItems": request.days if request else 30,
            "items": _travel_day_schema(),
        },
        "budget_breakdown": {
            "type": "array",
            "minItems": 1,
            "items": _budget_item_schema(),
        },
        "local_transport_plan": _string_array_schema(),
        "food_recommendations": _string_array_schema(),
        "booking_priorities": _string_array_schema(),
        "cautions": _string_array_schema(),
        "verification_required": _string_array_schema(),
        "swarm_insights": _string_array_schema(),
    }


def _travel_day_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "day": {"type": "integer", "minimum": 1},
            "theme": {"type": "string", "minLength": 1},
            "activities": {"type": "array", "minItems": 1, "items": _activity_schema()},
        },
        "required": ["day", "theme", "activities"],
    }


def _activity_schema() -> dict[str, Any]:
    nullable_string = _nullable({"type": "string"})
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "time_of_day": {"type": "string", "minLength": 1},
            "activity_type": {"type": "string", "enum": sorted(ACTIVITY_TYPES)},
            "title": {"type": "string", "minLength": 1},
            "description": {"type": "string", "minLength": 1},
            "estimated_cost": _nullable({"type": "number", "minimum": 0}),
            "location_or_area": nullable_string,
            "transport_note": nullable_string,
            "reservation_note": nullable_string,
            "source_insight_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "time_of_day",
            "activity_type",
            "title",
            "description",
            "estimated_cost",
            "location_or_area",
            "transport_note",
            "reservation_note",
            "source_insight_ids",
        ],
    }


def _budget_item_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "category": {"type": "string", "minLength": 1},
            "estimated_cost": {"type": "number", "minimum": 0},
            "notes": _nullable({"type": "string"}),
        },
        "required": ["category", "estimated_cost", "notes"],
    }


def _string_array_schema() -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string", "minLength": 1}}


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}
