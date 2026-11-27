"""Google Gemini API client wrapper with strict error handling."""

from google import genai
from google.genai import types

from app.config import Settings, get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


class GeminiAPIError(RuntimeError):
    """Raised when Gemini API is unconfigured or fails."""


class GeminiClient:
    """Thin, observable wrapper around the official google-genai SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        self.api_key = api_key if api_key is not None else cfg.gemini_api_key
        self.model = model or cfg.gemini_model
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            self._client = None
        else:
            self._client = genai.Client(api_key=self.api_key)

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise GeminiAPIError(
                "GEMINI_API_KEY is not configured. Set a valid GEMINI_API_KEY in .env to call Google Gemini."
            )
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Call Gemini to generate text. Raises GeminiAPIError on failure."""
        client = self._require_client()
        try:
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_instruction,
            )
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if not text:
                raise GeminiAPIError("Gemini returned an empty response.")
            return text
        except GeminiAPIError:
            raise
        except Exception as exc:
            logger.error(
                "Gemini API call failed",
                extra={"extra_fields": {"model": self.model, "error": str(exc)}},
            )
            raise GeminiAPIError(f"Gemini API call failed: {exc}") from exc
