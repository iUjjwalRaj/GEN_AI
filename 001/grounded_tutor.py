"""
Grounded Tutor -- v1 (Session 01: Structured JSON outputs)
Now running on Google's Gemini API instead of OpenAI.

Ask it a question. It MUST answer in a fixed JSON shape:
    {"answer": str, "confidence": "high"|"medium"|"low", "topic": str}

This is the seed of the project we grow all course. Session 2 adds
validation + retry (guardrails). Session 3 adds memory. Sessions 5-7
add retrieval so it answers from real documents instead of just the
model's own memory (RAG).
"""

import json
import logging
import os
import re
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_PATH = os.path.join(SCRIPT_DIR, "tutor_log.jsonl")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv()

MODEL = os.getenv("MODEL_NAME", "gemini-2.5-flash")
_client = None

SYSTEM_PROMPT = """You are Grounded Tutor, a terse study assistant.

Reply with ONLY a single JSON object -- no markdown fences, no text
before or after it. The object must have exactly these keys:

{
  "answer": "<your answer, max 3 sentences>",
  "confidence": "<one of: high, medium, low>",
  "topic": "<a 1-3 word tag for what this question is about>"
}

If you are not sure of the answer, say so inside "answer" and set
"confidence" to "low". Never invent facts to sound confident.
"""


def _get_api_key() -> str | None:
    """Return the configured Gemini API key from the environment."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_client() -> genai.Client:
    """Lazily initialize and return the Gemini API client."""
    global _client
    if _client is None:
        api_key = _get_api_key()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is not set. "
                "Add it to 001/.env or export it in your shell."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _strip_code_fences(text: str) -> str:
    """Strip surrounding markdown code fences if the model included them."""
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def ask_tutor(question: str) -> dict:
    """Query Gemini with structured JSON instructions and parse the response."""
    response = get_client().models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    raw = (response.text or "").strip()
    cleaned = _strip_code_fences(raw)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logging.error("model did not return valid JSON: %r", raw)
        return {"answer": raw, "confidence": "low", "topic": "parse_error"}

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
    completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

    logging.info(
        "topic=%s confidence=%s prompt_tokens=%d completion_tokens=%d",
        data.get("topic"),
        data.get("confidence"),
        prompt_tokens,
        completion_tokens,
    )
    return data


def log_interaction(question: str, result: dict, path: str = DEFAULT_LOG_PATH) -> None:
    """Append a question-and-answer interaction record as JSONL."""
    record = {"question": question, **result}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main():
    """Run the interactive Grounded Tutor CLI loop."""
    if not _get_api_key():
        print(
            "Error: GEMINI_API_KEY or GOOGLE_API_KEY is not set. "
            "Create a .env file from 001/.env.example or export the variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Grounded Tutor -- ask a question ('quit' to stop)")
    while True:
        try:
            question = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        result = ask_tutor(question)
        log_interaction(question, result)
        print(f"\n[{result.get('confidence', '?').upper()}] ({result.get('topic', '?')})")
        print(result.get("answer", "<no answer field>"))


if __name__ == "__main__":
    main()
