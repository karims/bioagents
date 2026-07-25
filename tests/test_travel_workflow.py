import json
from dataclasses import asdict
from pathlib import Path

from typer.testing import CliRunner

from bioagents.cli.main import app
from bioagents.core.registry import get_agent, resolve_agents
from bioagents.core.runtime import SwarmRuntime
from bioagents.core.task import load_task
from bioagents.llm.provider import MockProvider
from bioagents.registry.agents import AGENT_REGISTRY
from bioagents.workflows.travel.composer import TravelPlanComposer
from bioagents.workflows.travel.models import TravelPlan, TravelRequest
from bioagents.workflows.travel.workflow import TravelPlannerWorkflow


def _request() -> TravelRequest:
    return TravelRequest(
        destination="Paris, France",
        origin="Toronto, Canada",
        days=3,
        budget=3000,
        travelers=2,
        adults=2,
        interests=["art", "wine"],
        food_preferences=["bakeries"],
        dietary_restrictions=["no pork"],
        local_transport="public_transit",
        airport_transfer="taxi",
        must_see=["Louvre Museum"],
    )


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
    plan = TravelPlannerWorkflow(_request(), provider=None, max_steps=2, top_k=4).run()

    assert isinstance(plan, TravelPlan)
    assert len(plan.itinerary) == 3
    assert plan.swarm_insights
    json.dumps(asdict(plan))


def test_travel_workflow_runs_with_fake_provider() -> None:
    plan = TravelPlannerWorkflow(
        _request(),
        provider=MockProvider("Use one compact neighborhood cluster per day."),
        max_steps=1,
        top_k=3,
    ).run(mode="mock")

    assert len(plan.itinerary) == 3
    assert plan.swarm_insights


def test_composer_parses_valid_fake_json() -> None:
    payload = {
        "destination": "Paris, France",
        "days": 1,
        "travelers": 2,
        "currency": "USD",
        "summary": "A compact verified-later plan.",
        "assumptions": ["Costs are estimates."],
        "itinerary": [
            {
                "day": 1,
                "theme": "Art and food",
                "activities": [
                    {
                        "time_of_day": "morning",
                        "title": "Museum area",
                        "description": "Visit a major art area after verifying tickets.",
                        "estimated_cost": 50,
                        "location_or_area": "central Paris",
                        "transport_note": "Verify transit.",
                        "reservation_note": "Verify availability.",
                    }
                ],
            }
        ],
        "budget_breakdown": [{"category": "activities", "estimated_cost": 50, "notes": "Estimate."}],
        "estimated_total": 50,
        "local_transport_plan": ["Verify transit routes."],
        "food_recommendations": ["Verify dietary fit."],
        "booking_priorities": ["Book major attractions after checking availability."],
        "cautions": ["No bookings are made."],
        "verification_required": ["Prices", "Availability"],
        "swarm_insights": ["Cluster activities."],
    }

    plan = TravelPlanComposer(MockProvider(json.dumps(payload))).compose(_request(), [])

    assert plan.summary == "A compact verified-later plan."
    assert len(plan.itinerary) == 1


def test_composer_falls_back_on_malformed_provider_json() -> None:
    plan = TravelPlanComposer(MockProvider("not json")).compose(_request(), [])

    assert len(plan.itinerary) == 3
    assert "Live opening hours, availability, transit details, and reservations must be verified." in plan.assumptions
    assert "This plan does not make bookings or verify real-time availability." in plan.cautions


def test_generic_run_supports_travel_demo() -> None:
    runtime = SwarmRuntime.from_config(task_type="travel_planning", provider=None)

    hypotheses = runtime.run(load_task(Path("demos/travel_paris.json")))

    assert hypotheses


def test_travel_plan_cli_outputs_json() -> None:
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
    payload = json.loads(result.stdout[result.stdout.find("{\n") :])
    assert payload["destination"] == "Paris, France"
    assert len(payload["itinerary"]) == 2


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
