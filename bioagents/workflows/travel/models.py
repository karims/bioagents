from dataclasses import dataclass, field
from typing import Any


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
    title: str
    description: str
    estimated_cost: float | None = None
    location_or_area: str | None = None
    transport_note: str | None = None
    reservation_note: str | None = None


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
    summary: str
    assumptions: list[str]
    itinerary: list[TravelDay]
    budget_breakdown: list[BudgetItem]
    estimated_total: float
    local_transport_plan: list[str]
    food_recommendations: list[str]
    booking_priorities: list[str]
    cautions: list[str]
    verification_required: list[str]
    swarm_insights: list[str]


def travel_plan_from_dict(payload: dict[str, Any]) -> TravelPlan:
    required = {
        "destination",
        "days",
        "travelers",
        "currency",
        "summary",
        "assumptions",
        "itinerary",
        "budget_breakdown",
        "estimated_total",
        "local_transport_plan",
        "food_recommendations",
        "booking_priorities",
        "cautions",
        "verification_required",
        "swarm_insights",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"TravelPlan missing required fields: {', '.join(missing)}")

    itinerary = [
        TravelDay(
            day=int(day["day"]),
            theme=str(day["theme"]),
            activities=[
                TravelActivity(
                    time_of_day=str(activity["time_of_day"]),
                    title=str(activity["title"]),
                    description=str(activity["description"]),
                    estimated_cost=activity.get("estimated_cost"),
                    location_or_area=activity.get("location_or_area"),
                    transport_note=activity.get("transport_note"),
                    reservation_note=activity.get("reservation_note"),
                )
                for activity in day.get("activities", [])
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
        destination=str(payload["destination"]),
        days=int(payload["days"]),
        travelers=int(payload["travelers"]),
        currency=str(payload["currency"]),
        summary=str(payload["summary"]),
        assumptions=[str(item) for item in payload["assumptions"]],
        itinerary=itinerary,
        budget_breakdown=budget,
        estimated_total=float(payload["estimated_total"]),
        local_transport_plan=[str(item) for item in payload["local_transport_plan"]],
        food_recommendations=[str(item) for item in payload["food_recommendations"]],
        booking_priorities=[str(item) for item in payload["booking_priorities"]],
        cautions=[str(item) for item in payload["cautions"]],
        verification_required=[str(item) for item in payload["verification_required"]],
        swarm_insights=[str(item) for item in payload["swarm_insights"]],
    )
