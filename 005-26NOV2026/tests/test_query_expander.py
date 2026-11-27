"""Unit tests for Gemini query expansion and error handling."""

import pytest
from app.services.gemini_client import GeminiAPIError, GeminiClient
from app.services.query_expander import MultiQueryExpander, parse_expanded_queries


class MockGeminiClient:
    def __init__(self, response: str) -> None:
        self.response = response

    def generate_text(self, prompt: str, system_instruction: str | None = None, temperature: float = 0.2) -> str:
        return self.response


def test_parse_expanded_queries_json_and_dedup():
    raw = '["spindle vibration ISO 10816-3", "HSK-A63 bearing temperature", "spindle vibration ISO 10816-3", "chiller coolant flow rate"]'
    parsed = parse_expanded_queries(raw, min_queries=3, max_queries=5)
    assert len(parsed) == 3
    assert parsed[0] == "spindle vibration ISO 10816-3"


def test_multi_query_expander_returns_3_to_5_queries():
    mock = MockGeminiClient(
        '["CNC spindle axial vibration RMS limit", "bearing thermal excursion chiller flow", "HSK-A63 lubrication mist pressure", "ISO 10816-3 spindle chatter"]'
    )
    expander = MultiQueryExpander(gemini_client=mock)  # type: ignore[arg-type]
    queries = expander.expand("My spindle is shaking and getting hot", num_queries=4)
    assert 3 <= len(queries) <= 5


def test_gemini_client_raises_when_unconfigured():
    client = GeminiClient(api_key="")
    with pytest.raises(GeminiAPIError):
        client.generate_text("Hello")
