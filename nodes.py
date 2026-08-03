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

def tailoring_node(state: dict) -> dict:
    job_posting = state["job_posting"]
    company_research = state.get("company_research", "")

    prompt = [
        {"role": "system", "content": f"""You are a resume tailoring assistant. Given a job posting and a candidate's real professional profile, suggest 4-6 specific bullet points the candidate should highlight or emphasize for this application.

        Only use facts from the candidate profile below — do not invent experience, skills, or achievements not listed there. If the posting asks for something not covered by the profile, note that as a gap instead of fabricating a match.

        {PROFILE_FACTS}"""},
        {"role": "user", "content": f"Job posting:\n{job_posting}\n\nCompany research:\n{company_research}"}
    ]

    suggestions = chat(prompt, max_tokens=600)
    return {"tailoring_suggestions": suggestions}


def outreach_node(state: dict) -> dict:
    job_posting = state["job_posting"]
    tailoring_suggestions = state.get("tailoring_suggestions", "")

    prompt = [
        {"role": "system", "content": """You are drafting a short, professional outreach message (for LinkedIn or email) to accompany a job application.

        Keep it under 150 words. Be specific to the role, not generic. Reference 1-2 concrete points from the candidate's background provided below — do not invent anything beyond what's given. Avoid corporate buzzwords and overly enthusiastic tone; aim for confident and direct."""},
        {"role": "user", "content": f"Job posting:\n{job_posting}\n\nCandidate's relevant background:\n{tailoring_suggestions}"}
    ]

    message = chat(prompt, max_tokens=300)
    return {"outreach_message": message}

if __name__ == "__main__":
    from job_posting import SAMPLE_JOB_POSTING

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
