from bioagents.workflows.travel.models import TravelRequest


def format_travel_request(request: TravelRequest) -> str:
    return "\n".join(
        [
            f"Destination: {request.destination}",
            f"Origin: {request.origin or 'unspecified'}",
            f"Duration: {request.days} days",
            f"Start date: {request.start_date or 'unspecified'}",
            f"Travelers: {request.travelers} total, {request.adults} adults, {request.children} children",
            f"Budget: {request.budget:.2f} {request.currency}",
            f"Budget includes flights: {request.include_flights_in_budget}",
            f"Budget includes lodging: {request.include_lodging_in_budget}",
            f"Trip style: {request.trip_style}",
            f"Pace: {request.pace}",
            f"Lodging preference: {request.lodging_preference}",
            f"Local transport: {request.local_transport}",
            f"Airport transfer: {request.airport_transfer}",
            f"Car rental: {request.car_rental}",
            f"Interests: {_join(request.interests)}",
            f"Food preferences: {_join(request.food_preferences)}",
            f"Dietary restrictions: {_join(request.dietary_restrictions)}",
            f"Must see: {_join(request.must_see)}",
            f"Avoid: {_join(request.avoid)}",
            f"Accessibility needs: {_join(request.accessibility_needs)}",
            f"Nightlife: {request.nightlife}",
            f"Arrival time: {request.arrival_time or 'unspecified'}",
            f"Departure time: {request.departure_time or 'unspecified'}",
            f"Notes: {request.notes or 'none'}",
        ]
    )


def _join(values: list[str]) -> str:
    return ", ".join(values) if values else "none"
