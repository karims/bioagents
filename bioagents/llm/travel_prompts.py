from typing import Any

from bioagents.core.task import Task


def _board_summary(board: Any) -> str:
    hypotheses = board.get_all()
    if not hypotheses:
        return "none"
    return "; ".join(hypothesis.text for hypothesis in hypotheses[:5])


def _agent_history(board: Any, agent_name: str) -> str:
    hypotheses = board.get_all()
    same = [hypothesis.text for hypothesis in hypotheses if hypothesis.source == agent_name]
    other = [hypothesis.text for hypothesis in hypotheses if hypothesis.source != agent_name]
    return (
        f"Previous hypotheses from this agent: {'; '.join(same[-3:]) if same else 'none'}\n"
        f"Relevant hypotheses from other agents: {'; '.join(other[-5:]) if other else 'none'}\n"
    )


def _skills_line(skills: list[str], descriptions: list[str]) -> str:
    if not skills:
        return "Skills: none\n"
    return "Skills: " + ", ".join(
        f"{skill} ({description})" for skill, description in zip(skills, descriptions)
    ) + "\n"


def _travel_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
    focus: str,
    agent_name: str,
) -> str:
    return (
        f"Task type: {task.task_type}\n"
        f"Objective: {task.objective or ''}\n"
        f"Agent role: {agent_name}\n"
        f"Travel request:\n{task.data}\n"
        f"Current board: {_board_summary(board)}\n"
        f"{_agent_history(board, agent_name)}"
        f"{_skills_line(skills, descriptions)}"
        "Route data limitation: no map, routing, distance, or live transit API is available. "
        "Bee policy guidance: explore distinct options when evidence is sparse; refine or challenge existing evidence when the board is populated. "
        f"{focus} Treat costs as estimates. Do not claim live availability, current opening hours, "
        "or completed reservations unless supplied in the input. Do not produce a complete itinerary. "
        "Do not repeat the same recommendation from an earlier step. Add, refine, or challenge a genuinely distinct idea. "
        "Use only the requested currency context, avoid alternative currencies and conversion, and avoid currency symbols or codes in prose. "
        "Do not make route-optimization, precise timing, or verified-proximity claims. "
        "Use approximate grouping language and require route verification. "
        "Return exactly one concise plain-text recommendation or concern. No markdown, bullets, code, explanation, or quotes."
    )


def build_destination_research_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one destination-specific experience, neighborhood, or attraction aligned with the interests, travelers, pace, must-see items, and avoid constraints.",
        "destination_researcher_agent",
    )


def build_itinerary_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one sequencing or day-planning insight that groups activities by general neighborhood or commonly understood proximity, subject to route verification, and avoids overcrowding.",
        "itinerary_planner_agent",
    )


def build_budget_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one practical budget allocation or cost-control insight that respects whether flights and lodging are included.",
        "budget_optimizer_agent",
    )


def build_transport_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one local transportation or airport-transfer recommendation based on mobility preferences, accessibility, car rental, and traveler count.",
        "transport_planner_agent",
    )


def build_food_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Propose one dining area, food experience, meal strategy, or restaurant category that fits preferences and restrictions.",
        "food_experience_agent",
    )


def build_feasibility_prompt(
    task: Task,
    board: Any,
    skills: list[str],
    descriptions: list[str],
) -> str:
    return _travel_prompt(
        task,
        board,
        skills,
        descriptions,
        "Identify one concrete issue from the board, such as conflicting budget estimates, over-budget allocations, excluded categories being counted, mixed currency, airport transfers used as normal activities, budget advice used as itinerary content, excessive daily load, unsupported routing certainty, ignored dietary or accessibility constraints, or duplicate recommendations. Prefer critiquing an existing hypothesis; if correcting, state the specific inconsistency being resolved.",
        "feasibility_evaluator_agent",
    )
