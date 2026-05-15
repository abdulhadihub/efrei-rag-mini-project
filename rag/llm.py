import os
from openai import OpenAI

# Using DeepSeek because it's cheap and uses an OpenAI-compatible API.
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


def _get_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY environment variable is not set. "
            "Ensure it is defined in your .env file."
        )
    return OpenAI(base_url=DEEPSEEK_BASE_URL, api_key=api_key)


def generate(
    prompt: str,
    system_prompt: str | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    client = _get_client()
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "AuthenticationError" in error_msg:
            return "Error: DeepSeek API key is invalid or missing."
        elif "429" in error_msg or "RateLimitError" in error_msg:
            return "Error: Rate limit exceeded. Please wait and try again."
        elif "timeout" in error_msg.lower() or "Timeout" in error_msg:
            return "Error: Request timed out. Please try again."
        return f"Error: Unable to generate response. {error_msg}"
