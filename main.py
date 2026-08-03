# main.py
from graph import crew
from job_posting import SAMPLE_JOB_POSTING

def run_crew(job_posting: str) -> str:
    result = crew.invoke({"job_posting": job_posting})
    return result["final_output"]

if __name__ == "__main__":
    output = run_crew(SAMPLE_JOB_POSTING)
    print(output)
