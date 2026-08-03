# llm_client.py
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://localhost:8080/v1"
)

DEFAULT_MODEL = "qwen2.5"

def chat(messages: list, model: str = DEFAULT_MODEL, max_tokens: int = 1024) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens
    )
    content = response.choices[0].message.content
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content.strip() if content else ""


if __name__ == "__main__":
    resposta = chat([{"role": "user", "content": "Hello, are you working?"}])
    print(resposta)
