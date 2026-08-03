# state.py
from typing import TypedDict, Optional

class AgentState(TypedDict):
    job_posting: str
    company_research: Optional[str]
    tailoring_suggestions: Optional[str]
    outreach_message: Optional[str]
    qa_review: Optional[str]
    final_output: Optional[str]
