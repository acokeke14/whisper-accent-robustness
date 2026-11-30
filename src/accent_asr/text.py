"""Text normalisation before scoring.

Whisper writes "Mr. Smith's 3 dogs" while a reference may say "mister smiths
three dogs". Scoring raw text would count those as errors, so both sides go
through Whisper's own English normaliser (the one OpenAI used for its
published WERs): lower case, punctuation removed, numbers and spellings
standardised.
"""
import re


def basic_normalise(text):
    """Fallback without transformers: lower case, strip punctuation, collapse spaces."""
    text = text.lower().replace("'", "")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def whisper_normaliser(tokenizer=None):
    """Return a function applying Whisper's English normaliser."""
    if tokenizer is None:
        from transformers import WhisperTokenizer
        tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-tiny")
    if hasattr(tokenizer, "normalize"):
        return lambda text: tokenizer.normalize(text).strip()
    try:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        normaliser = EnglishTextNormalizer(tokenizer.english_spelling_normalizer)
        return lambda text: normaliser(text).strip()
    except (ImportError, AttributeError):
        print("Warning: Whisper normaliser unavailable; using basic normalisation")
        return basic_normalise
