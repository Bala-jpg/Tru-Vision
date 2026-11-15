try:
    from google import genai
except ImportError:
    genai = None

from app.config import settings
from app.core.phrase_cache import cache_phrase, lookup_phrase


class CorrectionService:
    def __init__(self):
        self.model_name = settings.GEMINI_MODEL
        self._client = (
            genai.Client(api_key=settings.GEMINI_API_KEY)
            if genai and settings.GEMINI_API_KEY
            else None
        )

    async def correct_sentence(self, raw_text: str) -> str:
        """
        Corrects a raw classified sign text sequence to grammatically correct English.
        Utilizes a hybrid correction pipeline:
        1. Checks local static phrase cache for matching key phrases (0ms LLM latency).
        2. Falls back to Gemini Flash API for sentence correction.
        """
        if not raw_text or not raw_text.strip():
            return ""

        # Step 1: Check cache
        cached = lookup_phrase(raw_text)
        if cached:
            return cached

        # Step 2: Fallback to Gemini LLM
        if not self._client:
            # Local fallback format if no API key is loaded
            return raw_text.capitalize() + "."

        prompt = (
            "You are a translation assistant for Indian Sign Language (ISL). "
            "You will be given a sequence of words produced by gesture classification models. "
            "Your task is to rephrase these words into a natural, grammatically correct English sentence "
            "without adding any extra conversational filler, greeting, or meta-commentary. "
            "Only output the corrected sentence.\n\n"
            f"Words: {raw_text}\n"
            "Corrected:"
        )

        try:
            # The SDK call is synchronous; move network I/O off FastAPI's event loop.
            import asyncio

            response = await asyncio.to_thread(
                self._client.models.generate_content,
                model=self.model_name,
                contents=prompt,
                config={"max_output_tokens": 64},
            )
            corrected = response.text.strip()
            cache_phrase(raw_text, corrected)
            return corrected
        except Exception as e:
            # Graceful fallback on API issues
            print(f"Gemini API correction failed: {e}")
            return raw_text.capitalize() + "."
