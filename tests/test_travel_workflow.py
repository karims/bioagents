import json
from dataclasses import asdict
from pathlib import Path

import pytest
from typer.testing import CliRunner

import bioagents.cli.main as cli_main
from bioagents.cli.main import app
from bioagents.core.models import Hypothesis
from bioagents.core.registry import get_agent, resolve_agents
from bioagents.core.runtime import SwarmRuntime
from bioagents.core.task import Task, load_task
from bioagents.llm.provider import MockProvider, MockStructuredProvider, StructuredGenerationResult
from bioagents.llm.travel_prompts import build_itinerary_prompt
from bioagents.registry.agents import AGENT_REGISTRY
from bioagents.workflows.travel.composer import CompositionError, TravelPlanComposer
from bioagents.workflows.travel.classification import classify_hypotheses, sanitize_hypothesis_text
from bioagents.workflows.travel.models import TravelPlan, TravelRequest
from bioagents.workflows.travel.models import build_travel_plan_json_schema
from bioagents.workflows.travel.models import preflight_json_schema
from bioagents.workflows.travel.workflow import TravelPlannerWorkflow


def _request(**overrides) -> TravelRequest:
    values = {
        "destination": "Paris, France",
        "origin": "Toronto, Canada",
        "days": 3,
        "budget": 3000,
        "travelers": 2,
        "adults": 2,
        "interests": ["art", "wine"],
        "food_preferences": ["bakeries"],
        "dietary_restrictions": ["no pork"],
        "local_transport": "public_transit",
        "airport_transfer": "taxi",
        "must_see": ["Louvre Museum"],
    }
    values.update(overrides)
    return TravelRequest(**values)


def _valid_payload(**overrides) -> dict:
    payload = {
        "schema_version": "1.0",
        "destination": "Paris, France",
        "days": 3,
        "travelers": 2,
        "currency": "USD",
        "requested_budget": 3000,
        "estimated_total": 2600,
        "unallocated_budget": 400,
        "summary": "A compact estimate-based plan.",
        "assumptions": ["Costs are estimates represented in numeric fields."],
        "itinerary": [
            {
                "day": 1,
                "theme": "Art orientation",
                "activities": [
                    {
                        "time_of_day": "morning",
                        "activity_type": "museum",
                        "title": "Museum district visit",
                        "description": "Visit an art area after verifying tickets.",
                        "estimated_cost": 100,
                        "location_or_area": "central Paris",
                        "transport_note": "Verify routes, distances, and travel times.",
                        "reservation_note": "Verify availability.",
                        "source_insight_ids": [],
                    }
                ],
            },
            {
                "day": 2,
                "theme": "Architecture and food",
                "activities": [
                    {
                        "time_of_day": "afternoon",
                        "activity_type": "architecture",
                        "title": "Architecture walk",
                        "description": "Explore architecture after checking accessibility and timing.",
                        "estimated_cost": 50,
                        "location_or_area": "Paris",
                        "transport_note": "Verify routes, distances, accessibility, and travel times.",
                        "reservation_note": "Verify availability.",
                        "source_insight_ids": [],
                    }
                ],
            },
            {
                "day": 3,
                "theme": "Food and flexible time",
                "activities": [
                    {
                        "time_of_day": "evening",
                        "activity_type": "food",
                        "title": "Dining area exploration",
                        "description": "Choose a dining area after checking dietary fit.",
                        "estimated_cost": 100,
                        "location_or_area": "Paris",
                        "transport_note": "Verify routes, distances, accessibility, and travel times.",
                        "reservation_note": "Verify availability.",
                        "source_insight_ids": [],
                    }
                ],
            },
        ],
        "budget_breakdown": [
            {"category": "lodging", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
        "local_transport_plan": ["Use public transit after route verification."],
        "food_recommendations": ["Verify dietary fit."],
        "booking_priorities": ["Verify tickets and restaurants."],
        "cautions": ["No bookings are made."],
        "verification_required": [
            "Prices",
            "Availability",
            "Routes, distances, accessibility, and travel times",
        ],
        "swarm_insights": ["Group activities approximately."],
    }
    payload.update(overrides)
    return payload


def _clean_provider_env() -> dict[str, str]:
    return {
        "BIOAGENTS_LLM_PROVIDER": "",
        "BIOAGENTS_OLLAMA_MODEL": "",
        "BIOAGENTS_OLLAMA_BASE_URL": "",
        "BIOAGENTS_OPENAI_API_KEY": "",
        "BIOAGENTS_OPENAI_MODEL": "",
        "BIOAGENTS_OPENAI_BASE_URL": "",
        "BIOAGENTS_LLM_API_KEY": "",
        "BIOAGENTS_LLM_MODEL": "",
        "BIOAGENTS_LLM_BASE_URL": "",
    }


def test_travel_agents_are_registered() -> None:
    names = [
        "destination_researcher_agent",
        "itinerary_planner_agent",
        "budget_optimizer_agent",
        "transport_planner_agent",
        "food_experience_agent",
        "feasibility_evaluator_agent",
    ]

    assert all(name in AGENT_REGISTRY for name in names)
    assert [get_agent(name).name for name in names] == names


def test_travel_planning_resolves_expected_agents() -> None:
    agents = resolve_agents(None, "travel_planning", provider=None)

    assert [agent.name for agent in agents] == [
        "destination_researcher_agent",
        "itinerary_planner_agent",
        "budget_optimizer_agent",
        "transport_planner_agent",
        "food_experience_agent",
        "feasibility_evaluator_agent",
    ]


def test_travel_agents_fallback_output_is_structured() -> None:
    agent = get_agent("destination_researcher_agent", provider=None)

    submissions = agent.act(TravelPlannerWorkflow(_request()).to_task(), _EmptyBoard())

    assert submissions[0].hypothesis.source == "destination_researcher_agent"
    assert submissions[0].hypothesis.text


def test_travel_workflow_runs_without_provider() -> None:
    workflow = TravelPlannerWorkflow(_request(), provider=None, max_steps=2, top_k=4)

    plan = workflow.run()

    assert isinstance(plan, TravelPlan)
    assert workflow.composer_mode == "deterministic_fallback"
    assert workflow.composer_error == "provider_unavailable"
    assert len(plan.itinerary) == 3
    assert plan.swarm_insights
    json.dumps(asdict(plan))


def test_successful_fake_provider_reports_llm_composer_mode() -> None:
    workflow = TravelPlannerWorkflow(
        _request(),
        provider=MockProvider(json.dumps(_valid_payload())),
        max_steps=1,
        top_k=3,
    )

    plan = workflow.run(mode="mock")

    assert workflow.composer_mode == "llm_structured"
    assert workflow.composer_error is None
    assert plan.summary == "A compact estimate-based plan."


def test_invalid_provider_json_fails_by_default() -> None:
    workflow = TravelPlannerWorkflow(
        _request(),
        provider=MockProvider("not json"),
        max_steps=1,
    )

    with pytest.raises(CompositionError, match="invalid_json"):
        workflow.run(mode="mock")
    assert workflow.composer_error == "invalid_json"


def test_invalid_provider_json_uses_fallback_when_allowed() -> None:
    workflow = TravelPlannerWorkflow(
        _request(),
        provider=MockProvider("not json"),
        max_steps=1,
    )

    plan = workflow.run(mode="mock", allow_fallback=True)

    assert workflow.composer_mode == "deterministic_fallback"
    assert workflow.composer_error == "invalid_json"
    assert len(plan.itinerary) == 3


def test_composer_parses_plain_and_fenced_json() -> None:
    composer = TravelPlanComposer(MockProvider(json.dumps(_valid_payload())))

    plain = composer.compose_result(_request(), [])
    fenced = TravelPlanComposer(MockProvider(f"```json\n{json.dumps(_valid_payload())}\n```")).compose_result(
        _request(),
        [],
    )

    assert plain.mode == "llm_structured"
    assert fenced.mode == "llm_structured"


def test_travel_plan_json_schema_is_strict() -> None:
    schema = build_travel_plan_json_schema(_request())
    activity_schema = schema["properties"]["itinerary"]["items"]["properties"]["activities"]["items"]

    assert schema["additionalProperties"] is False
    assert activity_schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["properties"]["schema_version"] == {"type": "string", "const": "1.0"}
    assert schema["properties"]["currency"]["const"] == "USD"
    assert schema["properties"]["currency"]["type"] == "string"
    assert schema["properties"]["days"]["const"] == 3
    assert schema["properties"]["days"]["type"] == "integer"
    assert schema["properties"]["itinerary"]["minItems"] == 3
    assert schema["properties"]["itinerary"]["maxItems"] == 3
    assert "museum" in activity_schema["properties"]["activity_type"]["enum"]
    assert activity_schema["properties"]["estimated_cost"]["anyOf"] == [
        {"type": "number", "minimum": 0},
        {"type": "null"},
    ]
    assert not preflight_json_schema(schema)


def test_schema_preflight_rejects_openai_incompatible_shapes() -> None:
    schema = build_travel_plan_json_schema(_request())
    schema["properties"]["summary"] = {"type": ["string", "null"]}

    assert any("list-style nullable type" in issue for issue in preflight_json_schema(schema))

    schema = build_travel_plan_json_schema(_request())
    schema["required"].remove("summary")

    assert any("required is missing properties" in issue for issue in preflight_json_schema(schema))


def test_fake_native_structured_provider_succeeds_without_text_parsing() -> None:
    provider = MockStructuredProvider(
        [
            StructuredGenerationResult(
                parsed=_valid_payload(),
                raw_text=None,
                mode="json_schema",
                provider_name="mock",
                structured_output_used=True,
            )
        ]
    )

    result = TravelPlanComposer(provider).compose_result(_request(), [])

    assert result.mode == "llm_structured"
    assert result.structured_output_used is True


def test_provider_refusal_and_empty_response_are_categorized() -> None:
    refusal = MockStructuredProvider(
        [
            StructuredGenerationResult(
                parsed=None,
                raw_text="refused",
                mode="refusal",
                provider_name="mock",
                structured_output_used=True,
            )
        ]
    )
    empty = MockStructuredProvider(
        [
            StructuredGenerationResult(
                parsed=None,
                raw_text="",
                mode="json_schema",
                provider_name="mock",
                structured_output_used=True,
            )
        ]
    )

    with pytest.raises(CompositionError, match="provider_refusal"):
        TravelPlanComposer(refusal).compose_result(_request(), [])
    with pytest.raises(CompositionError, match="empty_response"):
        TravelPlanComposer(empty).compose_result(_request(), [])


def test_invalid_first_output_valid_repair_returns_llm_repaired() -> None:
    invalid = _valid_payload(summary="This is the optimal route.")
    provider = MockStructuredProvider(
        [
            StructuredGenerationResult(invalid, json.dumps(invalid), "json_schema", "mock", True),
            StructuredGenerationResult(_valid_payload(), json.dumps(_valid_payload()), "json_schema", "mock", True),
        ]
    )

    result = TravelPlanComposer(provider, repair_attempts=1).compose_result(_request(), [])

    assert result.mode == "llm_repaired"
    assert result.repair_attempted is True
    assert result.repair_succeeded is True
    assert result.validation_errors


def test_invalid_first_and_invalid_repair_fail_once() -> None:
    invalid = _valid_payload(summary="This is the optimal route.")
    provider = MockStructuredProvider(
        [
            StructuredGenerationResult(invalid, json.dumps(invalid), "json_schema", "mock", True),
            StructuredGenerationResult(invalid, json.dumps(invalid), "json_schema", "mock", True),
        ]
    )

    with pytest.raises(CompositionError) as exc:
        TravelPlanComposer(provider, repair_attempts=1).compose_result(_request(), [])

    assert exc.value.category == "repair_failed"
    assert exc.value.repair_attempted is True
    assert exc.value.initial_validation_errors
    assert exc.value.repair_validation_errors


def test_repair_attempts_zero_disables_repair() -> None:
    invalid = _valid_payload(summary="This is the optimal route.")
    provider = MockStructuredProvider(
        [
            StructuredGenerationResult(invalid, json.dumps(invalid), "json_schema", "mock", True),
            StructuredGenerationResult(_valid_payload(), json.dumps(_valid_payload()), "json_schema", "mock", True),
        ]
    )

    with pytest.raises(CompositionError) as exc:
        TravelPlanComposer(provider, repair_attempts=0).compose_result(_request(), [])

    assert exc.value.repair_attempted is False


def test_debug_output_is_written_only_when_requested(tmp_path) -> None:
    debug = tmp_path / "debug" / "composer.json"
    provider = MockStructuredProvider(
        [
            StructuredGenerationResult(
                parsed=_valid_payload(),
                raw_text=json.dumps(_valid_payload()),
                mode="json_schema",
                provider_name="mock",
                structured_output_used=True,
            )
        ]
    )

    TravelPlanComposer(provider).compose_result(_request(), [])
    assert not debug.exists()

    TravelPlanComposer(provider, debug_output=debug).compose_result(_request(), [])
    payload = json.loads(debug.read_text())
    assert payload["final_mode"] == "llm_structured"
    assert payload["provider_mode"] in {None, "json_schema"}
    assert "api_key" not in json.dumps(payload).lower()


def test_invalid_schema_fails_preflight_before_provider_call(monkeypatch) -> None:
    invalid_schema = build_travel_plan_json_schema(_request())
    invalid_schema["properties"]["summary"] = {"type": ["string", "null"]}

    class _Provider:
        mode_name = "mock"

        def generate(self, prompt: str) -> str:
            raise AssertionError("provider should not be called")

        def generate_structured(self, prompt: str, schema: dict, schema_name: str):
            raise AssertionError("provider should not be called")

    monkeypatch.setattr(
        "bioagents.workflows.travel.composer.build_travel_plan_json_schema",
        lambda request: invalid_schema,
    )

    with pytest.raises(CompositionError) as exc:
        TravelPlanComposer(_Provider()).compose_result(_request(), [])

    assert exc.value.category == "invalid_schema"


def test_composer_fails_malformed_or_missing_structure() -> None:
    with pytest.raises(CompositionError, match="invalid_json"):
        TravelPlanComposer(MockProvider("{bad json"), repair_attempts=0).compose_result(_request(), [])

    with pytest.raises(CompositionError, match="structural_validation_failed"):
        TravelPlanComposer(
            MockProvider(json.dumps({"destination": "Paris"})),
            repair_attempts=0,
        ).compose_result(_request(), [])

    bad_activity = _valid_payload(
        itinerary=[{"day": 1, "theme": "Bad", "activities": [{"title": "Missing fields"}]}]
    )
    with pytest.raises(CompositionError, match="structural_validation_failed"):
        TravelPlanComposer(
            MockProvider(json.dumps(bad_activity)),
            repair_attempts=0,
        ).compose_result(_request(), [])


def test_currency_validation_rejects_foreign_currency_markers() -> None:
    payload = _valid_payload(summary="A plan with €50 museum estimate.")

    with pytest.raises(CompositionError, match="currency_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])

    ok = TravelPlanComposer(MockProvider(json.dumps(_valid_payload(summary="A plan with estimates."))))
    assert ok.compose_result(_request(), []).mode == "llm_structured"


def test_requested_currency_prose_is_allowed_when_consistent() -> None:
    payload = _valid_payload(
        summary="Estimated total expenditure is 2600 USD.",
        assumptions=["The plan remains within the requested budget in USD.", "A daily food estimate may vary."],
    )

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])

    assert result.mode == "llm_structured"


def test_requested_currency_symbol_is_allowed_when_consistent() -> None:
    payload = _valid_payload(summary="Estimated total expenditure is $2600.")

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])

    assert result.mode == "llm_structured"


def test_conversion_language_and_contradictory_total_fail() -> None:
    conversion = _valid_payload(summary="Estimated total is 2600 USD converted from euros.")
    contradictory = _valid_payload(summary="Estimated total expenditure is 1000 USD.")

    with pytest.raises(CompositionError, match="currency_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(conversion)), repair_attempts=0).compose_result(_request(), [])
    with pytest.raises(CompositionError, match="currency_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(contradictory)), repair_attempts=0).compose_result(_request(), [])


def test_budget_validation_rules() -> None:
    over_budget = _valid_payload(estimated_total=3100)
    normalized = TravelPlanComposer(MockProvider(json.dumps(over_budget)), repair_attempts=0).compose_result(_request(), [])
    assert normalized.plan.estimated_total == 2600
    assert normalized.plan.unallocated_budget == 400
    assert normalized.budget_normalized is True

    mismatched = _valid_payload(estimated_total=2500)
    result = TravelPlanComposer(MockProvider(json.dumps(mismatched)), repair_attempts=0).compose_result(_request(), [])
    assert result.plan.estimated_total == 2600
    assert result.plan.unallocated_budget == 400
    assert result.budget_normalized is True

    negative = _valid_payload(
        budget_breakdown=[
            {"category": "food", "estimated_cost": -1, "notes": "Bad."},
            {"category": "activities", "estimated_cost": 2601, "notes": "Bad."},
        ],
    )
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(negative)), repair_attempts=0).compose_result(_request(), [])


def test_budget_normalization_uses_breakdown_as_authority() -> None:
    payload = _valid_payload(
        estimated_total=4730,
        unallocated_budget=270,
        requested_budget=5000,
        budget_breakdown=[
            {"category": "Lodging", "estimated_cost": 1600, "notes": "Estimate."},
            {"category": "Food", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "Transport", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "Attractions", "estimated_cost": 144, "notes": "Estimate."},
            {"category": "Wine Tasting", "estimated_cost": 120, "notes": "Estimate."},
        ],
    )
    request = _request(days=3, budget=5000)

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=1).compose_result(request, [])

    assert result.mode == "llm_structured"
    assert result.repair_attempted is False
    assert result.budget_normalized is True
    assert result.plan.estimated_total == 2864
    assert result.plan.unallocated_budget == 2136


def test_required_lodging_present_does_not_normalize_category() -> None:
    result = TravelPlanComposer(MockProvider(json.dumps(_valid_payload())), repair_attempts=0).compose_result(_request(), [])

    assert result.budget_categories_normalized is False
    assert [item.category for item in result.plan.budget_breakdown].count("lodging") == 1


def test_required_lodging_missing_adds_zero_cost_pending_placeholder_before_arithmetic() -> None:
    payload = _valid_payload(
        estimated_total=9999,
        unallocated_budget=0,
        budget_breakdown=[
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
    )
    provider = _CountingStructuredProvider(payload)

    result = TravelPlanComposer(provider, repair_attempts=1).compose_result(_request(), [])

    lodging = result.plan.budget_breakdown[-1]
    assert result.mode == "llm_structured"
    assert result.repair_attempted is False
    assert provider.calls == 1
    assert result.budget_categories_normalized is True
    assert lodging.category == "Lodging"
    assert lodging.estimated_cost == 0.0
    assert "requires estimation" in lodging.notes
    assert result.plan.estimated_total == 1600.0
    assert result.plan.unallocated_budget == 1400.0
    assert any("Lodging is included as a pending estimate" in item for item in result.plan.assumptions)


def test_lodging_synonym_accommodation_is_recognized() -> None:
    payload = _valid_payload(
        budget_breakdown=[
            {"category": "accommodation", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
    )

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])

    assert result.budget_categories_normalized is False
    assert [item.category for item in result.plan.budget_breakdown] == [
        "accommodation",
        "food",
        "local_transport",
        "activities",
    ]


def test_required_flights_missing_adds_zero_cost_pending_placeholder() -> None:
    payload = _valid_payload()

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=1).compose_result(
        _request(include_flights_in_budget=True),
        [],
    )

    flights = result.plan.budget_breakdown[-1]
    assert result.budget_categories_normalized is True
    assert flights.category == "Flights"
    assert flights.estimated_cost == 0.0
    assert "requires estimation" in flights.notes
    assert result.plan.estimated_total == 2600.0
    assert any("Flights are included as a pending estimate" in item for item in result.plan.assumptions)


def test_excluded_required_categories_are_not_added() -> None:
    no_lodging = _valid_payload(
        budget_breakdown=[
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
    )
    no_flights = _valid_payload()

    lodging_result = TravelPlanComposer(MockProvider(json.dumps(no_lodging)), repair_attempts=0).compose_result(
        _request(include_lodging_in_budget=False),
        [],
    )
    flights_result = TravelPlanComposer(MockProvider(json.dumps(no_flights)), repair_attempts=0).compose_result(
        _request(include_flights_in_budget=False),
        [],
    )

    assert lodging_result.budget_categories_normalized is False
    assert "Lodging" not in [item.category for item in lodging_result.plan.budget_breakdown]
    assert flights_result.budget_categories_normalized is False
    assert "Flights" not in [item.category for item in flights_result.plan.budget_breakdown]


def test_budget_normalization_rounds_and_rejects_duplicates_and_over_budget() -> None:
    rounded = _valid_payload(
        budget_breakdown=[
            {"category": "lodging", "estimated_cost": 1000.005, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 599.994, "notes": "Estimate."},
            {"category": "transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
    )
    result = TravelPlanComposer(MockProvider(json.dumps(rounded)), repair_attempts=0).compose_result(_request(), [])
    assert [item.estimated_cost for item in result.plan.budget_breakdown] == [1000.01, 599.99, 300.0, 700.0]
    assert result.plan.estimated_total == 2600.0

    duplicate = _valid_payload(
        budget_breakdown=[
            {"category": "lodging", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "hotel", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
        ],
    )
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(duplicate)), repair_attempts=1).compose_result(_request(), [])

    over_budget = _valid_payload(
        budget_breakdown=[
            {"category": "lodging", "estimated_cost": 2500, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 1000, "notes": "Estimate."},
        ],
    )
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(over_budget)), repair_attempts=1).compose_result(_request(), [])


def test_budget_inclusion_flags_are_respected() -> None:
    flight_payload = _valid_payload(
        budget_breakdown=[
            {"category": "flights", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "food", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 1600, "notes": "Estimate."},
        ]
    )
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(flight_payload)), repair_attempts=0).compose_result(_request(), [])

    lodging_payload = _valid_payload(
        budget_breakdown=[
            {"category": "lodging", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 1600, "notes": "Estimate."},
        ]
    )
    no_lodging_request = _request(include_lodging_in_budget=False)
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(lodging_payload)), repair_attempts=0).compose_result(no_lodging_request, [])


def test_budget_category_synonyms_are_respected() -> None:
    lodging_synonym = _valid_payload(
        budget_breakdown=[
            {"category": "hotel", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "dining", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "transportation", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "attractions", "estimated_cost": 700, "notes": "Estimate."},
        ]
    )
    assert TravelPlanComposer(MockProvider(json.dumps(lodging_synonym)), repair_attempts=0).compose_result(_request(), []).mode == "llm_structured"

    flight_synonym = _valid_payload(
        budget_breakdown=[
            {"category": "hotel", "estimated_cost": 1000, "notes": "Estimate."},
            {"category": "airfare", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "dining", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "attractions", "estimated_cost": 500, "notes": "Estimate."},
        ]
    )
    assert TravelPlanComposer(MockProvider(json.dumps(flight_synonym)), repair_attempts=0).compose_result(
        _request(include_flights_in_budget=True),
        [],
    ).mode == "llm_structured"

    excluded_flight = _valid_payload(
        budget_breakdown=[
            {"category": "airfare", "estimated_cost": 500, "notes": "Estimate."},
            {"category": "hotel", "estimated_cost": 1000, "notes": "Estimate."},
        ]
    )
    with pytest.raises(CompositionError, match="budget_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(excluded_flight)), repair_attempts=0).compose_result(_request(), [])


def test_deterministic_fallback_classifies_insights_and_balances_budget() -> None:
    hypotheses = [
        Hypothesis(text="Visit an art district.", source="destination_researcher_agent"),
        Hypothesis(text="Reserve 30 percent for meals.", source="budget_optimizer_agent"),
        Hypothesis(text="Use transit after checking schedules.", source="transport_planner_agent"),
        Hypothesis(text="Try bakeries near activities.", source="food_experience_agent"),
        Hypothesis(text="Avoid overcrowded days.", source="feasibility_evaluator_agent"),
    ]

    plan = TravelPlanComposer().compose_result(_request(), hypotheses).plan
    activity_text = " ".join(activity.description for day in plan.itinerary for activity in day.activities)

    assert "Reserve 30 percent for meals." not in activity_text
    assert "Use transit after checking schedules." in plan.local_transport_plan
    assert "Try bakeries near activities." in plan.food_recommendations
    assert "Avoid overcrowded days." in plan.cautions
    assert round(sum(item.estimated_cost for item in plan.budget_breakdown), 2) == plan.estimated_total
    assert round(plan.estimated_total + plan.unallocated_budget, 2) == 3000


def test_deterministic_fallback_does_not_repeat_generic_days() -> None:
    plan = TravelPlanComposer().compose_result(_request(days=4, budget=4000), []).plan
    descriptions = [activity.description for day in plan.itinerary for activity in day.activities]

    assert len(descriptions) == len(set(descriptions))


def test_semantic_validation_rejects_placeholders_and_route_claims() -> None:
    placeholder = _valid_payload(
        itinerary=[
            {
                "day": 1,
                "theme": "Bad placeholder",
                "activities": [
                    {
                        "time_of_day": "morning",
                        "title": "Morning plan",
                        "description": "Placeholder.",
                        "estimated_cost": 100,
                        "location_or_area": "Paris",
                        "transport_note": "Verify.",
                        "reservation_note": "Verify.",
                    }
                ],
            },
            {"day": 2, "theme": "Day", "activities": []},
            {"day": 3, "theme": "Day", "activities": []},
        ],
    )
    with pytest.raises(CompositionError, match="structural_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(placeholder)), repair_attempts=0).compose_result(_request(), [])

    route_claim = _valid_payload(summary="This is the optimal route.")
    with pytest.raises(CompositionError, match="semantic_validation_failed"):
        TravelPlanComposer(MockProvider(json.dumps(route_claim)), repair_attempts=0).compose_result(_request(), [])


def test_route_claims_are_absent_from_prompts_and_fallback_output() -> None:
    prompt = build_itinerary_prompt(Task(task_type="travel_planning", data="x"), _EmptyBoard(), [], [])
    composer_prompt = TravelPlanComposer()._prompt(
        _request(),
        [],
        build_travel_plan_json_schema(_request()),
    )
    plan = TravelPlanComposer().compose_result(_request(), []).plan
    text = json.dumps(asdict(plan)).lower() + prompt.lower() + composer_prompt.lower()

    for phrase in ["minimizes travel", "optimal route", "shortest route", "most efficient route"]:
        assert phrase not in text
    assert "Routes, distances, accessibility, and travel times" in plan.verification_required


def test_route_verification_can_be_split_across_entries() -> None:
    payload = _valid_payload(
        verification_required=[
            "Check public transport routes.",
            "Assess distances between activities.",
            "Confirm accessibility at venues.",
            "Verify expected travel times.",
        ]
    )

    assert TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), []).mode == "llm_structured"


def test_verification_normalization_keeps_complete_entries_unchanged() -> None:
    payload = _valid_payload(
        verification_required=[
            "Check public transport routes.",
            "Assess distances between activities.",
            "Confirm accessibility at venues.",
            "Verify expected travel times.",
        ]
    )

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])

    assert result.verification_normalized is False
    assert result.plan.verification_required == payload["verification_required"]


def test_verification_normalization_appends_missing_concepts_without_repair() -> None:
    payload = _valid_payload(verification_required=["Check public transport routes."])
    provider = _CountingStructuredProvider(payload)

    result = TravelPlanComposer(provider, repair_attempts=1).compose_result(_request(), [])

    assert result.mode == "llm_structured"
    assert result.repair_attempted is False
    assert provider.calls == 1
    assert result.verification_normalized is True
    assert result.plan.verification_required == [
        "Check public transport routes.",
        "Verify distances between planned activities.",
        "Confirm accessibility requirements and venue access.",
        "Verify expected travel times.",
    ]


def test_verification_normalization_recognizes_synonyms_and_avoids_duplicates() -> None:
    synonyms = _valid_payload(
        verification_required=[
            "Review routing options.",
            "Confirm distance assumptions.",
            "Check accessible venue details.",
            "Verify transit time.",
        ]
    )
    result = TravelPlanComposer(MockProvider(json.dumps(synonyms)), repair_attempts=0).compose_result(_request(), [])
    assert result.mode == "llm_structured"
    assert result.verification_normalized is False

    missing_distance = _valid_payload(
        verification_required=[
            "Check public transport routes.",
            "Confirm accessibility at venues.",
            "Verify expected travel times.",
        ]
    )
    result = TravelPlanComposer(MockProvider(json.dumps(missing_distance)), repair_attempts=0).compose_result(_request(), [])
    assert result.plan.verification_required.count("Verify expected travel times.") == 1
    assert result.plan.verification_required[-1] == "Verify distances between planned activities."


def test_transport_and_lodging_cleanup_is_conservative() -> None:
    payload = _valid_payload(
        itinerary=[
            {
                **_valid_payload()["itinerary"][0],
                "activities": [
                    {
                        **_valid_payload()["itinerary"][0]["activities"][0],
                        "transport_note": "Short walk from the museum. Accessible routes available. Easily accessible via metro.",
                    }
                ],
            },
            *_valid_payload()["itinerary"][1:],
        ],
        budget_breakdown=[
            {"category": "lodging", "estimated_cost": 1000, "notes": "Assumed hotel stay for 5 nights."},
            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
        ],
    )

    result = TravelPlanComposer(MockProvider(json.dumps(payload)), repair_attempts=0).compose_result(_request(), [])
    note = result.plan.itinerary[0].activities[0].transport_note

    assert "Verify walking distance from the museum." in note
    assert "Verify accessible routes." in note
    assert "Verify the most suitable metro route." in note
    assert result.plan.budget_breakdown[0].notes == (
        "Estimated hotel stay; confirm the required number of nights from arrival and departure dates."
    )


def test_generic_run_supports_travel_demo() -> None:
    runtime = SwarmRuntime.from_config(task_type="travel_planning", provider=None)

    hypotheses = runtime.run(load_task(Path("demos/travel_paris.json")))

    assert hypotheses


def test_travel_plan_cli_outputs_json_and_fallback_telemetry() -> None:
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "travel-plan",
            "--destination",
            "Paris, France",
            "--days",
            "2",
            "--budget",
            "2000",
            "--travelers",
            "2",
            "--interests",
            "art,wine",
            "--top-k",
            "3",
            "--max-steps",
            "1",
        ],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert "policy=bee" in result.stdout
    assert "composer_mode=deterministic_fallback" in result.stdout
    assert "composer_error=provider_unavailable" in result.stdout
    payload = json.loads(result.stdout[result.stdout.find("{\n") :])
    assert payload["currency"] == "USD"
    assert len(payload["itinerary"]) == 2


def test_travel_plan_cli_fails_on_configured_provider_composer_failure(monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.setattr(cli_main, "get_provider_from_env", lambda: ("mock", MockProvider("not json")))

    result = runner.invoke(
        app,
        ["travel-plan", "--destination", "Paris, France", "--days", "1", "--budget", "1200", "--max-steps", "1"],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 1
    assert "composer_error=invalid_json" in result.stdout
    assert "{\n" not in result.stdout


def test_travel_plan_cli_allows_fallback_on_configured_provider_failure(monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.setattr(cli_main, "get_provider_from_env", lambda: ("mock", MockProvider("not json")))

    result = runner.invoke(
        app,
        [
            "travel-plan",
            "--destination",
            "Paris, France",
            "--days",
            "1",
            "--budget",
            "1200",
            "--allow-fallback",
            "--max-steps",
            "1",
        ],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert "composer_mode=deterministic_fallback" in result.stdout
    assert "composer_error=invalid_json" in result.stdout


def test_travel_plan_cli_writes_composer_debug_output(monkeypatch, tmp_path) -> None:
    runner = CliRunner()
    debug = tmp_path / "debug" / "composer.json"
    monkeypatch.setattr(
        cli_main,
        "get_provider_from_env",
        lambda: (
            "mock",
            MockStructuredProvider(
                [
                    StructuredGenerationResult(
                        parsed=_valid_payload(days=1, itinerary=[
                            {
                                "day": 1,
                                "theme": "Art",
                                "activities": [
                                    {
                                        "time_of_day": "morning",
                                        "activity_type": "museum",
                                        "title": "Museum district visit",
                                        "description": "Visit an art area after verifying tickets.",
                                        "estimated_cost": 100,
                                        "location_or_area": "central Paris",
                                        "transport_note": "Verify routes, distances, accessibility, and travel times.",
                                        "reservation_note": "Verify availability.",
                                        "source_insight_ids": [],
                                    }
                                ],
                            }
                        ], verification_required=["Availability"], budget_breakdown=[
                            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
                            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
                            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
                        ]),
                        raw_text=None,
                        mode="json_schema",
                        provider_name="mock",
                        structured_output_used=True,
                    )
                ]
            ),
        ),
    )

    result = runner.invoke(
        app,
        [
            "travel-plan",
            "--destination",
            "Paris, France",
            "--days",
            "1",
            "--budget",
            "3000",
            "--travelers",
            "2",
            "--composer-debug-output",
            str(debug),
        ],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert debug.exists()
    payload = json.loads(debug.read_text())
    assert payload["final_mode"] == "llm_structured"
    assert "budget_category_normalization" in payload
    assert payload["budget_category_normalization"] == {
        "missing_required_categories": ["lodging"],
        "appended_categories": [
            {
                "category": "Lodging",
                "estimated_cost": 0,
                "notes": "Lodging cost requires estimation after arrival, departure, and hotel details are confirmed.",
            }
        ],
        "changed": True,
    }
    assert payload["budget_categories_normalized"] is True
    assert "budget_normalization" in payload
    assert "verification_normalization" in payload
    assert payload["budget_normalization"]["provider_estimated_total"] == 2600
    assert payload["budget_normalization"]["computed_estimated_total"] == 1600.0
    assert payload["verification_normalization"]["original_entries"] == ["Availability"]
    assert payload["verification_normalization"]["missing_concepts"] == [
        "route",
        "distance",
        "accessibility",
        "travel_time",
    ]
    assert payload["verification_normalization"]["appended_entries"] == [
        "Verify routes and transit options.",
        "Verify distances between planned activities.",
        "Confirm accessibility requirements and venue access.",
        "Verify expected travel times.",
    ]
    assert payload["verification_normalization"]["changed"] is True
    assert payload["verification_normalized"] is True
    assert payload["initial_validation"]["errors"] == []
    assert payload["repair_validation"]["errors"] == []
    assert "api_key" not in json.dumps(payload).lower()


def test_travel_plan_cli_reports_llm_composer_success(monkeypatch) -> None:
    runner = CliRunner()
    monkeypatch.setattr(
        cli_main,
        "get_provider_from_env",
        lambda: (
            "mock",
            MockProvider(
                json.dumps(
                    _valid_payload(
                        days=1,
                        verification_required=["Availability"],
                        budget_breakdown=[
                            {"category": "food", "estimated_cost": 600, "notes": "Estimate."},
                            {"category": "local_transport", "estimated_cost": 300, "notes": "Estimate."},
                            {"category": "activities", "estimated_cost": 700, "notes": "Estimate."},
                        ],
                        itinerary=[
                            {
                                "day": 1,
                                "theme": "Art",
                                "activities": [
                                    {
                                        "time_of_day": "morning",
                                        "activity_type": "museum",
                                        "title": "Museum district visit",
                                        "description": "Visit an art area after verifying tickets.",
                                        "estimated_cost": 100,
                                        "location_or_area": "central Paris",
                                        "transport_note": "Verify routes, distances, accessibility, and travel times.",
                                        "reservation_note": "Verify availability.",
                                        "source_insight_ids": [],
                                    }
                                ],
                            }
                        ],
                    )
                )
            ),
        ),
    )

    result = runner.invoke(
        app,
        ["travel-plan", "--destination", "Paris, France", "--days", "1", "--budget", "3000", "--travelers", "2"],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert "composer_mode=llm_structured" in result.stdout
    assert "composer_provider_mode=" in result.stdout
    assert "composer_budget_categories_normalized=true" in result.stdout
    assert "composer_budget_normalized=true" in result.stdout
    assert "composer_verification_normalized=true" in result.stdout
    assert "composer_initial_validation_error_count=0" in result.stdout
    assert "composer_repair_validation_error_count=0" in result.stdout


def test_hypothesis_sanitization_preserves_original_and_cleans_prices() -> None:
    hypotheses = [
        Hypothesis(
            text="Musée de l’Orangerie entry fee is approximately €12 per person.",
            source="budget_optimizer_agent",
        ),
        Hypothesis(
            text="Les Deux Magots average meal costs around 30-40 EUR for lunch.",
            source="food_experience_agent",
        ),
    ]

    classified = classify_hypotheses(hypotheses, "USD")

    assert classified[0].original_text == "Musée de l’Orangerie entry fee is approximately €12 per person."
    assert classified[0].composition_text == "Admission price should be estimated separately in the requested currency."
    assert classified[1].original_text.startswith("Les Deux Magots")
    assert classified[1].composition_text == "Meal pricing should be estimated separately in the requested currency."
    assert "price requires re-estimation" not in json.dumps([asdict(item) for item in classified])


def test_sanitization_keeps_proper_nouns_and_replaces_route_claims() -> None:
    text = "Château de Versailles is the optimal route after Palais Garnier."

    sanitized = sanitize_hypothesis_text(text, "USD")

    assert "Château de Versailles" in sanitized
    assert "Palais Garnier" in sanitized
    assert "optimal route" not in sanitized.lower()


def test_travel_plan_cli_writes_output_file(tmp_path) -> None:
    runner = CliRunner()
    output = tmp_path / "plans" / "paris.json"

    result = runner.invoke(
        app,
        [
            "travel-plan",
            "--destination",
            "Paris, France",
            "--days",
            "1",
            "--budget",
            "1200",
            "--output",
            str(output),
            "--max-steps",
            "1",
        ],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert output.exists()
    assert json.loads(output.read_text())["days"] == 1


def test_travel_plan_cli_policy_override() -> None:
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "travel-plan",
            "--destination",
            "Paris, France",
            "--days",
            "1",
            "--budget",
            "1200",
            "--policy",
            "default",
            "--max-steps",
            "1",
        ],
        env=_clean_provider_env(),
    )

    assert result.exit_code == 0
    assert "policy=default" in result.stdout


class _EmptyBoard:
    def get_all(self) -> list[object]:
        return []


class _CountingStructuredProvider:
    mode_name = "mock"

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return json.dumps(self.payload)

    def generate_structured(self, prompt: str, schema: dict, schema_name: str) -> StructuredGenerationResult:
        self.calls += 1
        return StructuredGenerationResult(
            parsed=self.payload,
            raw_text=json.dumps(self.payload),
            mode="json_schema",
            provider_name="mock",
            structured_output_used=True,
        )
