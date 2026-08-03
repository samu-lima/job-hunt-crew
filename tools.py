# tools.py
from ddgs import DDGS

MAX_QUERY_LENGTH = 200
MAX_RESULT_LENGTH = 300
SEARCH_TIMEOUT = 10

def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web and returns a concatenated summary of results."""
    query = query.strip()[:MAX_QUERY_LENGTH]

    if not query:
        return "No search query provided."

    try:
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Search failed: {e}"

    if not results:
        return "No results found."

    formatted = []
    for r in results:
        title = r.get("title", "")[:150]
        body = r.get("body", "")[:MAX_RESULT_LENGTH]
        href = r.get("href", "")
        formatted.append(f"- {title}: {body} (source: {href})")

    return "\n".join(formatted)


if __name__ == "__main__":
    result = web_search("Databricks lakehouse architecture")
    print(result)
