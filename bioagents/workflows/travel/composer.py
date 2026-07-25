import json
from dataclasses import asdict

from bioagents.core.models import Hypothesis
from bioagents.llm.provider import Provider
from bioagents.workflows.travel.formatting import format_travel_request
from bioagents.workflows.travel.models import (
    BudgetItem,
    TravelActivity,
    TravelDay,
    TravelPlan,
    TravelRequest,
    travel_plan_from_dict,
)


class TravelPlanComposer:
    def __init__(self, provider: Provider | None = None):
        self.provider = provider

    def compose(self, request: TravelRequest, hypotheses: list[Hypothesis]) -> TravelPlan:
        if self.provider is not None:
            try:
                return travel_plan_from_dict(json.loads(self.provider.generate(self._prompt(request, hypotheses))))
            except Exception:
                pass
        return self._fallback_plan(request, hypotheses)

    def _prompt(self, request: TravelRequest, hypotheses: list[Hypothesis]) -> str:
        return (
            "Create a travel plan as strict JSON matching these top-level fields: "
            "destination, days, travelers, currency, summary, assumptions, itinerary, "
            "budget_breakdown, estimated_total, local_transport_plan, food_recommendations, "
            "booking_priorities, cautions, verification_required, swarm_insights.\n"
            "Itinerary must contain exactly the requested number of days. Each day has day, theme, activities. "
            "Each activity has time_of_day, title, description, estimated_cost, location_or_area, "
            "transport_note, reservation_note.\n"
            "Budget items have category, estimated_cost, notes. Keep estimates within budget when reasonable. "
            "Treat venue names, costs, schedules, transportation, and availability as estimates requiring verification. "
            "Never claim bookings or reservations were made.\n"
            f"Request:\n{format_travel_request(request)}\n"
            f"Ranked swarm insights:\n{json.dumps([asdict(h) for h in hypotheses], indent=2)}"
        )

    def _fallback_plan(self, request: TravelRequest, hypotheses: list[Hypothesis]) -> TravelPlan:
        insights = [hypothesis.text for hypothesis in hypotheses]
        itinerary = [
            TravelDay(
                day=day,
                theme=self._theme_for_day(day, request, insights),
                activities=[
                    self._activity("morning", day, request, insights, 0),
                    self._activity("afternoon", day, request, insights, 1),
                    self._activity("evening", day, request, insights, 2),
                ],
            )
            for day in range(1, request.days + 1)
        ]
        budget = self._budget(request)
        return TravelPlan(
            destination=request.destination,
            days=request.days,
            travelers=request.travelers,
            currency=request.currency,
            summary=(
                f"{request.days}-day {request.pace} trip to {request.destination} "
                "built from ranked swarm insights."
            ),
            assumptions=[
                "Costs are rough estimates.",
                "Live opening hours, availability, transit details, and reservations must be verified.",
            ],
            itinerary=itinerary,
            budget_breakdown=budget,
            estimated_total=sum(item.estimated_cost for item in budget),
            local_transport_plan=[
                f"Use {request.local_transport} for local travel unless live conditions suggest otherwise.",
                f"Airport transfer preference: {request.airport_transfer}.",
            ],
            food_recommendations=self._food_recommendations(request),
            booking_priorities=[
                "Verify lodging, high-demand attractions, restaurants, and transport before committing.",
            ],
            cautions=[
                "This plan does not make bookings or verify real-time availability.",
                "Adjust timing after checking current local schedules and travel times.",
            ],
            verification_required=[
                "Prices",
                "Opening hours",
                "Ticket availability",
                "Restaurant availability",
                "Transit schedules",
            ],
            swarm_insights=insights,
        )

    def _theme_for_day(self, day: int, request: TravelRequest, insights: list[str]) -> str:
        if day == 1 and request.arrival_time:
            return "Arrival and easy orientation"
        if day == request.days and request.departure_time:
            return "Departure-friendly highlights"
        if insights:
            return insights[(day - 1) % len(insights)]
        return f"{request.destination} highlights"

    def _activity(
        self,
        time_of_day: str,
        day: int,
        request: TravelRequest,
        insights: list[str],
        offset: int,
    ) -> TravelActivity:
        insight = insights[(day + offset - 1) % len(insights)] if insights else "Explore a suitable area"
        cost = round((request.budget / max(request.days, 1)) * 0.08, 2)
        return TravelActivity(
            time_of_day=time_of_day,
            title=f"{time_of_day.title()} plan",
            description=insight,
            estimated_cost=cost,
            location_or_area=request.destination,
            transport_note=f"Use {request.local_transport}; verify routes and timing locally.",
            reservation_note="Verify availability before relying on this recommendation.",
        )

    def _budget(self, request: TravelRequest) -> list[BudgetItem]:
        lodging_share = 0.35 if request.include_lodging_in_budget else 0.0
        flight_share = 0.25 if request.include_flights_in_budget else 0.0
        food_share = 0.2
        transport_share = 0.1
        activity_share = max(0.0, 1.0 - lodging_share - flight_share - food_share - transport_share)
        shares = [
            ("lodging", lodging_share, "Estimate only; verify nightly rates and taxes."),
            ("flights", flight_share, "Included only because the request asks to include flights."),
            ("food", food_share, "Estimate for meals and food experiences."),
            ("local_transport", transport_share, "Estimate for transfers and local mobility."),
            ("activities", activity_share, "Estimate for attractions, tickets, and experiences."),
        ]
        return [
            BudgetItem(category=category, estimated_cost=round(request.budget * share, 2), notes=notes)
            for category, share, notes in shares
            if share > 0
        ]

    def _food_recommendations(self, request: TravelRequest) -> list[str]:
        if request.food_preferences:
            return [
                f"Prioritize {preference}; verify availability and dietary fit."
                for preference in request.food_preferences
            ]
        return ["Choose dining areas near the day's activities and verify dietary fit."]
