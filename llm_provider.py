"""Provider-agnostic LLM interface. Set LLM_PROVIDER=openai|gemini in .env to switch."""
import os
from typing import TypeVar, Type
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROVIDER = os.environ.get("LLM_PROVIDER", "openai").lower()

if PROVIDER == "openai":
    from openai import OpenAI
    _client = OpenAI()
    _MODEL = "gpt-4o-mini"
elif PROVIDER == "gemini":
    from google import genai
    _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    _MODEL = "gemini-flash-latest"
else:
    raise ValueError(f"Unknown LLM_PROVIDER: {PROVIDER}. Use 'openai' or 'gemini'.")


def chat(system: str, user: str, response_model: Type[T] | None = None) -> T | str:
    """
    Provider-agnostic chat call.
    - Returns a validated Pydantic instance if response_model is given.
    - Otherwise returns the raw text string.
    """
    if PROVIDER == "openai":
        return _openai_chat(system, user, response_model)
    return _gemini_chat(system, user, response_model)


def _openai_chat(system: str, user: str, response_model):
    kwargs = {
        "model": _MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if response_model is not None:
        kwargs["response_format"] = response_model
        resp = _client.beta.chat.completions.parse(**kwargs)
        return resp.choices[0].message.parsed
    resp = _client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


def _gemini_chat(system: str, user: str, response_model):
    config = {"temperature": 0, "system_instruction": system}
    if response_model is not None:
        config["response_mime_type"] = "application/json"
        config["response_schema"] = response_model
    resp = _client.models.generate_content(model=_MODEL, contents=user, config=config)
    if response_model is not None:
        return resp.parsed
    return resp.text
