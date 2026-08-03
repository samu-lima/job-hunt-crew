# nodes.py
from llm_client import chat
from tools import web_search
from profile_context import PROFILE_FACTS

def research_node(state: dict) -> dict:
    job_posting = state["job_posting"]

    search_query_prompt = [
        {"role": "system", "content": "Extract a short, effective web search query (max 10 words) to research the company or role type described in this job posting. Return ONLY the query, nothing else."},
        {"role": "user", "content": job_posting}
    ]
    search_query = chat(search_query_prompt, max_tokens=30)

    search_results = web_search(search_query)

    summary_prompt = [
        {"role": "system", "content": "Summarize the following search results into 3-4 concise bullet points relevant to someone applying for this job. Focus on facts, not speculation."},
        {"role": "user", "content": f"Job posting:\n{job_posting}\n\nSearch results:\n{search_results}"}
    ]
    research_summary = chat(summary_prompt, max_tokens=400)

    return {"company_research": research_summary}


# teste rápido, no final do nodes.py ou num arquivo separado
if __name__ == "__main__":
    from job_posting import SAMPLE_JOB_POSTING

    state = {"job_posting": SAMPLE_JOB_POSTING}
    result = research_node(state)
    print(result["company_research"])
