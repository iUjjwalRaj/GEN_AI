"""Gemini-powered Multi-Query Expansion service."""

import json
import re

from app.logging_config import get_logger
from app.services.gemini_client import GeminiClient

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are an industrial maintenance and manufacturing operations search expert. "
    "Your job is to rewrite a user's question into diverse, high-precision technical search queries "
    "for retrieving passages from Apex Manufacturing Industries SOPs, maintenance manuals, "
    "safety protocols, quality standards, and PLC/VFD fault guides."
)


def parse_expanded_queries(raw_text: str, min_queries: int = 3, max_queries: int = 5) -> list[str]:
    """Parse Gemini output into 3-5 clean, deduplicated search queries."""
    queries: list[str] = []

    # Try JSON array extraction first
    json_match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, list):
                queries = [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            queries = []

    # Fallback: line-by-line parsing (numbered/bulleted)
    if not queries:
        for line in raw_text.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"').strip("'")
            if cleaned and len(cleaned) > 5:
                queries.append(cleaned)

    # Deduplicate preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for q in queries:
        norm = q.lower()
        if norm not in seen:
            seen.add(norm)
            deduped.append(q)

    if len(deduped) < min_queries:
        raise ValueError(
            f"Expected at least {min_queries} expanded queries from Gemini, got {len(deduped)}: {raw_text!r}"
        )

    return deduped[:max_queries]


class MultiQueryExpander:
    """Generates 3-5 diverse search queries per user question using Gemini."""

    def __init__(self, gemini_client: GeminiClient | None = None) -> None:
        self.gemini_client = gemini_client or GeminiClient()

    def expand(self, question: str, num_queries: int = 4) -> list[str]:
        """Expand a user question into 3-5 diverse technical search queries."""
        clamped = max(3, min(5, num_queries))
        prompt = (
            f"Generate exactly {clamped} diverse search queries for the following industrial operations question.\n"
            "Vary the phrasing across: (1) formal technical/ISO terminology, (2) equipment/component names or fault codes, "
            "(3) diagnostic/troubleshooting steps, and (4) safety or specification thresholds.\n"
            "Return ONLY a JSON array of strings, with no markdown fences or extra commentary.\n\n"
            f"User Question: {question}"
        )
        raw = self.gemini_client.generate_text(
            prompt=prompt,
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.4,
        )
        expanded = parse_expanded_queries(raw, min_queries=3, max_queries=clamped)
        logger.info(
            "Expanded user question",
            extra={"extra_fields": {"question": question, "num_expanded": len(expanded)}},
        )
        return expanded
