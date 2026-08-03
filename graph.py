# graph.py
from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import (
    research_node,
    tailoring_node,
    outreach_node,
    qa_node,
    chief_of_staff_node,
)

graph = StateGraph(AgentState)

graph.add_node("research", research_node)
graph.add_node("tailoring", tailoring_node)
graph.add_node("outreach", outreach_node)
graph.add_node("qa", qa_node)
graph.add_node("chief_of_staff", chief_of_staff_node)

graph.set_entry_point("research")
graph.add_edge("research", "tailoring")
graph.add_edge("tailoring", "outreach")
graph.add_edge("outreach", "qa")
graph.add_edge("qa", "chief_of_staff")
graph.add_edge("chief_of_staff", END)

crew = graph.compile()
