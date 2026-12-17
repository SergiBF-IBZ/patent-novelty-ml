"""Token and passage boundaries used by the retained retrieval experiments."""

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKENS = re.compile(r"[a-z0-9][a-z0-9-]{2,}")

SENTENCES = re.compile(r"(?<=[.!?])\s+")


def terms(text):
    return set(TOKENS.findall(text.lower())).difference(ENGLISH_STOP_WORDS)


CLAIM_SPLIT = re.compile(r";|\n+|\bwherein\b", re.IGNORECASE)
