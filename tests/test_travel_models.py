import pytest

from bioagents.workflows.travel.models import TravelRequest, normalize_csv


def test_travel_request_validates_required_values() -> None:
    request = TravelRequest(
        destination="Paris, France",
        days=5,
        budget=5000,
        travelers=2,
        adults=2,
        interests="art,wine",
    )

    assert request.destination == "Paris, France"
    assert request.interests == ["art", "wine"]
    assert request.currency == "USD"


def test_normalize_csv_cleans_values() -> None:
    assert normalize_csv("art, wine, , architecture ") == ["art", "wine", "architecture"]


def test_travel_request_rejects_inconsistent_travelers() -> None:
    with pytest.raises(ValueError, match="adults plus children"):
        TravelRequest(destination="Paris", days=3, budget=1000, travelers=3, adults=2)


def test_travel_request_rejects_invalid_pace() -> None:
    with pytest.raises(ValueError, match="pace"):
        TravelRequest(destination="Paris", days=3, budget=1000, pace="rushed")


def test_travel_request_rejects_invalid_transport_values() -> None:
    with pytest.raises(ValueError, match="local_transport"):
        TravelRequest(destination="Paris", days=3, budget=1000, local_transport="hoverboard")

    with pytest.raises(ValueError, match="airport_transfer"):
        TravelRequest(destination="Paris", days=3, budget=1000, airport_transfer="teleport")


def test_travel_request_normalizes_lowercase_currency() -> None:
    request = TravelRequest(destination="Paris", days=3, budget=1000, currency="usd")

    assert request.currency == "USD"


def test_travel_request_rejects_invalid_or_multiple_currency() -> None:
    with pytest.raises(ValueError, match="currency"):
        TravelRequest(destination="Paris", days=3, budget=1000, currency="US")

    with pytest.raises(ValueError, match="currency"):
        TravelRequest(destination="Paris", days=3, budget=1000, currency="USD,EUR")
