"""Fuzzy matching for name and address fields."""

import logging
import re
from enum import Enum

logger = logging.getLogger(__name__)

# Common address abbreviation mappings
ADDRESS_ABBREVIATIONS: dict[str, str] = {
    "street": "st",
    "avenue": "ave",
    "boulevard": "blvd",
    "drive": "dr",
    "lane": "ln",
    "road": "rd",
    "court": "ct",
    "place": "pl",
    "circle": "cir",
    "apartment": "apt",
    "suite": "ste",
    "building": "bldg",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
}

# Common name prefixes/suffixes to strip
NAME_NOISE = {"mr", "mrs", "ms", "dr", "jr", "sr", "ii", "iii", "iv"}


class NameMatchStrategy(Enum):
    """Supported strategies for fuzzy name comparison."""

    JACCARD = "jaccard"
    LEVENSHTEIN = "levenshtein"


class FuzzyComparator:
    """Specialized fuzzy matching for names and addresses."""

    def __init__(
        self, name_strategy: NameMatchStrategy = NameMatchStrategy.JACCARD
    ) -> None:
        self._name_strategy = name_strategy

    @property
    def name_strategy(self) -> NameMatchStrategy:
        return self._name_strategy

    def compare_names(self, name_a: str, name_b: str) -> float:
        """Compare two person names with tolerance for ordering and prefixes.

        Uses the configured strategy (Jaccard or Levenshtein) to compute
        similarity after cleaning and normalizing name tokens.
        """
        tokens_a = self._clean_name_tokens(name_a)
        tokens_b = self._clean_name_tokens(name_b)

        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0

        if self._name_strategy == NameMatchStrategy.JACCARD:
            return self._jaccard_token_similarity(tokens_a, tokens_b)
        return self._levenshtein_name_similarity(tokens_a, tokens_b)

    def compare_addresses(self, addr_a: str, addr_b: str) -> float:
        """Compare two addresses with abbreviation normalization."""
        norm_a = self._normalize_address(addr_a)
        norm_b = self._normalize_address(addr_b)

        if norm_a == norm_b:
            return 1.0

        tokens_a = set(norm_a.split())
        tokens_b = set(norm_b.split())
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b

        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _jaccard_token_similarity(
        tokens_a: list[str], tokens_b: list[str]
    ) -> float:
        """Compute Jaccard similarity over token sets."""
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _levenshtein_distance(s: str, t: str) -> int:
        """Compute the Levenshtein edit distance between two strings.

        Uses the standard dynamic-programming algorithm with O(min(m, n))
        space via a single-row buffer.
        """
        if s == t:
            return 0
        if not s:
            return len(t)
        if not t:
            return len(s)

        # Ensure s is the shorter string for space efficiency
        if len(s) > len(t):
            s, t = t, s

        prev_row = list(range(len(s) + 1))
        for j, t_char in enumerate(t):
            curr_row = [j + 1] + [0] * len(s)
            for i, s_char in enumerate(s):
                cost = 0 if s_char == t_char else 1
                curr_row[i + 1] = min(
                    curr_row[i] + 1,       # insertion
                    prev_row[i + 1] + 1,   # deletion
                    prev_row[i] + cost,     # substitution
                )
            prev_row = curr_row

        return prev_row[-1]

    @classmethod
    def _levenshtein_name_similarity(
        cls, tokens_a: list[str], tokens_b: list[str]
    ) -> float:
        """Compute normalized Levenshtein similarity for name tokens.

        Sorts tokens alphabetically so that reordered names (e.g.
        "Smith John" vs "John Smith") are compared fairly, then computes
        1 - (edit_distance / max_length) on the joined strings.
        """
        joined_a = " ".join(sorted(tokens_a))
        joined_b = " ".join(sorted(tokens_b))

        if joined_a == joined_b:
            return 1.0

        max_len = max(len(joined_a), len(joined_b))
        distance = cls._levenshtein_distance(joined_a, joined_b)
        return 1.0 - (distance / max_len)

    @staticmethod
    def _clean_name_tokens(name: str) -> list[str]:
        """Tokenize a name, removing noise words and normalizing."""
        tokens = re.findall(r"[a-z]+", name.lower())
        return [t for t in tokens if t not in NAME_NOISE]

    @staticmethod
    def _normalize_address(address: str) -> str:
        """Normalize an address by expanding/collapsing abbreviations."""
        addr = address.lower().strip()
        # Remove punctuation
        addr = re.sub(r"[.,#]", " ", addr)
        addr = " ".join(addr.split())

        # Expand abbreviations to canonical short form
        for full, abbr in ADDRESS_ABBREVIATIONS.items():
            addr = re.sub(rf"\b{full}\b", abbr, addr)
            # Also collapse the abbreviated form
            addr = re.sub(rf"\b{abbr}\.\b", abbr, addr)

        return addr
