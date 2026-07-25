SKILLS = {
    "analyze": "Inspect the input and identify notable issues or patterns.",
    "summarize": "Compress the situation into a concise takeaway.",
    "rewrite": "Suggest a clearer or safer revision.",
    "evaluate_risk": "Point out likely failure modes or impact.",
    "suggest_strategy": "Recommend a practical next step or plan.",
    "identify_tradeoffs": "Highlight benefits, costs, or tensions.",
    "discover_experiences": "Find relevant places, areas, or experiences for a trip.",
    "build_itinerary": "Sequence activities into a feasible travel day or trip.",
    "allocate_budget": "Distribute estimated trip costs across useful categories.",
    "plan_transport": "Recommend practical local mobility and transfer options.",
    "recommend_food": "Suggest dining areas, meal strategies, or food experiences.",
    "check_feasibility": "Check timing, geography, budget, and accessibility realism.",
    "check_constraints": "Compare recommendations against stated user constraints.",
    "identify_booking_priorities": "Identify items that should be verified or booked early.",
}


def get_skill_description(name: str) -> str:
    try:
        return SKILLS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown skill: {name}") from exc


def get_skill_descriptions(names: list[str]) -> list[str]:
    return [get_skill_description(name) for name in names]
