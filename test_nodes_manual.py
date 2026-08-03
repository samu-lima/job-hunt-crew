# test_nodes_manual.py
#
# Manual, step-by-step validation of each agent node — used during
# development before formalizing the flow as a LangGraph StateGraph
# (see graph.py / main.py for the production entry point).

from job_posting import SAMPLE_JOB_POSTING
from nodes import (
    research_node,
    tailoring_node,
    outreach_node,
    qa_node,
    chief_of_staff_node,
)

if __name__ == "__main__":
    state = {"job_posting": SAMPLE_JOB_POSTING}

    state.update(research_node(state))
    print("=== RESEARCH ===")
    print(state["company_research"])

    state.update(tailoring_node(state))
    print("\n=== TAILORING ===")
    print(state["tailoring_suggestions"])

    state.update(outreach_node(state))
    print("\n=== OUTREACH ===")
    print(state["outreach_message"])

    state.update(qa_node(state))
    print("\n=== QA REVIEW ===")
    print(state["qa_review"])

    state.update(chief_of_staff_node(state))
    print("\n=== FINAL OUTPUT (Chief of Staff) ===")
    print(state["final_output"])
