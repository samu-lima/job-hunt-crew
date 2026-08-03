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

        "Never state a total number of years of experience (e.g. '4 years', '5+ years') unless that exact figure is explicitly written in the candidate profile. The profile only lists individual role dates — do not sum or estimate a total from them."
        "Never state an aggregate duration of experience (e.g. 'X years', 'over X years', '3+ years') —
        even if it seems approximately correct. Always reference specific roles and their real date
        ranges instead (e.g. 'at Michelin (Aug 2023–Dec 2023)'), letting the reader calculate duration
        themselves if needed."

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

def qa_node(state: dict) -> dict:
    tailoring_suggestions = state.get("tailoring_suggestions", "")
    outreach_message = state.get("outreach_message", "")

    prompt = [
        {"role": "system", "content": f"""You are auditing AI-generated job application content for factual accuracy against a candidate's real profile.

        For each claim, check TWO things:
        1. Does this fact exist anywhere in the candidate profile? (Facts from the "RECENT INDEPENDENT PROJECTS" section count as valid.)
        2. Is it attributed to the CORRECT employer or project? A true fact attached to the wrong company/project is still a hallucination — e.g. if the profile says "used Databricks Jobs orchestration at Project X" and the content claims that happened "at Company Y", that is a misattribution error, even though the underlying fact is real.

        Only flag a claim as an issue if:
        - It's a specific number (years of experience, metrics) not stated in the profile, OR
        - It's a skill, tool, company, or achievement that appears nowhere in the profile, OR
        - It's a real fact from the profile, but attributed to the wrong employer/project (misattribution)

        Do NOT flag claims that accurately restate something already listed in the profile under the correct employer/project.

        Respond in this format:
        status: PASS or FAIL
        issues: <for each issue, quote the exact phrase AND specify whether it's "invented" (not in profile at all) or "misattributed" (real fact, wrong employer/project — state the correct one), or "none">

        {PROFILE_FACTS}"""},
        {"role": "user", "content": f"Tailoring suggestions:\n{tailoring_suggestions}\n\nOutreach message:\n{outreach_message}"}
    ]

    review = chat(prompt, max_tokens=600)
    return {"qa_review": review}

def chief_of_staff_node(state: dict) -> dict:
    tailoring_suggestions = state.get("tailoring_suggestions", "")
    outreach_message = state.get("outreach_message", "")
    qa_review = state.get("qa_review", "")

    qa_passed = "status: PASS" in qa_review

    prompt = [
        {"role": "system", "content": """You are consolidating a job application package for final delivery.

        Produce a clean, final summary with three sections:
        1. Resume highlights (from tailoring suggestions)
        2. Outreach message (ready to send)
        3. QA status (pass/fail, and if fail, what needs manual review)

        Keep the tailoring and outreach content as-is — do not rewrite them, just organize them clearly."""},
        {"role": "user", "content": f"Tailoring suggestions:\n{tailoring_suggestions}\n\nOutreach message:\n{outreach_message}\n\nQA review:\n{qa_review}"}
    ]

    consolidated = chat(prompt, max_tokens=800)

    status_line = "✅ READY TO SEND" if qa_passed else "⚠️ NEEDS MANUAL REVIEW — QA flagged issues"

    final_output = f"{status_line}\n\n{consolidated}"

    return {"final_output": final_output}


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

    state.update(qa_node(state))
    print("\n=== QA REVIEW ===")
    print(state["qa_review"])

    state.update(chief_of_staff_node(state))
    print("\n=== FINAL OUTPUT (Chief of Staff) ===")
    print(state["final_output"])
