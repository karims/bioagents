from bioagents.agents.code_analysis.bug_detector import BugDetectorAgent
from bioagents.agents.code_analysis.performance_analyzer import PerformanceAnalyzerAgent
from bioagents.agents.evaluation.critic_evaluator import CriticEvaluatorAgent
from bioagents.agents.reasoning.solution_generator import SolutionGeneratorAgent
from bioagents.agents.reasoning.strategy_planner import StrategyPlannerAgent
from bioagents.agents.travel.budget_optimizer import BudgetOptimizerAgent
from bioagents.agents.travel.destination_researcher import DestinationResearcherAgent
from bioagents.agents.travel.feasibility_evaluator import FeasibilityEvaluatorAgent
from bioagents.agents.travel.food_experience_planner import FoodExperiencePlannerAgent
from bioagents.agents.travel.itinerary_planner import ItineraryPlannerAgent
from bioagents.agents.travel.transport_planner import TransportPlannerAgent

AGENT_REGISTRY = {
    "bug_agent": BugDetectorAgent,
    "performance_agent": PerformanceAnalyzerAgent,
    "solution_agent": SolutionGeneratorAgent,
    "strategy_agent": StrategyPlannerAgent,
    "critic_agent": CriticEvaluatorAgent,
    "destination_researcher_agent": DestinationResearcherAgent,
    "itinerary_planner_agent": ItineraryPlannerAgent,
    "budget_optimizer_agent": BudgetOptimizerAgent,
    "transport_planner_agent": TransportPlannerAgent,
    "food_experience_agent": FoodExperiencePlannerAgent,
    "feasibility_evaluator_agent": FeasibilityEvaluatorAgent,
}
