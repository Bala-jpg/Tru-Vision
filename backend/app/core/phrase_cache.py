from collections import OrderedDict

# Static cache maps common gesture outputs/short phrases to corrected sentences
# to bypass Gemini LLM invocation, saving latency and cost.
PHRASE_CACHE = {
    "hello": "Hello.",
    "thank you": "Thank you.",
    "sorry": "Sorry.",
    "need help": "I need help.",
    "water": "Can I have some water, please?",
    "yes": "Yes.",
    "no": "No.",
    "wait": "Please wait.",
    "stop": "Please stop.",
    "meeting": "The meeting is starting.",
    "tomorrow": "Tomorrow.",
    "me join": "I will join.",
    "tomorrow meeting me join": "I will join the meeting tomorrow.",
}
_MEMORY_CACHE: OrderedDict[str, str] = OrderedDict()
_MEMORY_CACHE_LIMIT = 512


def lookup_phrase(phrase: str) -> str | None:
    """
    Looks up a phrase (case-insensitive, trimmed) in the local cache.
    Returns the corrected sentence if matched, else None.
    """
    if not phrase:
        return None
    normalized = phrase.strip().lower()
    cached = PHRASE_CACHE.get(normalized)
    if cached is not None:
        return cached
    cached = _MEMORY_CACHE.get(normalized)
    if cached is not None:
        _MEMORY_CACHE.move_to_end(normalized)
    return cached


def cache_phrase(phrase: str, corrected: str) -> None:
    """Remember a successful model correction with a small process-local LRU."""
    normalized = phrase.strip().lower()
    if not normalized or not corrected.strip():
        return
    _MEMORY_CACHE[normalized] = corrected.strip()
    _MEMORY_CACHE.move_to_end(normalized)
    while len(_MEMORY_CACHE) > _MEMORY_CACHE_LIMIT:
        _MEMORY_CACHE.popitem(last=False)
