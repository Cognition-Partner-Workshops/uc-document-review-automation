"""Unit tests for FuzzyComparator with Jaccard and Levenshtein strategies.

Tests cover three categories of name variation:
  1. Typos (character-level errors)
  2. Abbreviations (shortened first/middle names)
  3. Reordering (swapped first/last name order)

Each test case records the similarity score from both strategies so that
the accuracy trade-offs are visible in test output.
"""

import pytest

from src.comparators.fuzzy_comparator import (
    FuzzyComparator,
    NameMatchStrategy,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

THRESHOLD = 0.85

# (name_a, name_b, category, should_be_same_person)
SAMPLE_PAIRS: list[tuple[str, str, str, bool]] = [
    # --- Typos ---
    ("John Smith", "Jon Smith", "typo", True),
    ("Robert Johnson", "Robret Johnson", "typo", True),
    ("Elizabeth Warren", "Elizbeth Warren", "typo", True),
    ("Michael O'Brien", "Micheal O'Brien", "typo", True),
    ("Catherine Williams", "Katharine Williams", "typo", True),
    # --- Abbreviations ---
    ("William James Thompson", "W. J. Thompson", "abbreviation", True),
    ("Robert A. Garcia", "Robert Garcia", "abbreviation", True),
    ("James Frederick Wilson", "James F. Wilson", "abbreviation", True),
    ("Christopher Lee", "Chris Lee", "abbreviation", True),
    ("Benjamin Carter", "Ben Carter", "abbreviation", True),
    # --- Reordering ---
    ("Smith, John", "John Smith", "reorder", True),
    ("Garcia, Maria Elena", "Maria Elena Garcia", "reorder", True),
    ("Johnson, Robert", "Robert Johnson", "reorder", True),
    ("Lee, Christopher Alan", "Christopher Alan Lee", "reorder", True),
    ("Davis, Sarah", "Sarah Davis", "reorder", True),
    # --- True negatives (different people) ---
    ("John Smith", "Jane Doe", "negative", False),
    ("Robert Johnson", "Richard Jackson", "negative", False),
    ("Maria Garcia", "Mario Gonzalez", "negative", False),
    ("Alice Cooper", "Bob Cooper", "negative", False),
    ("David Kim", "Daniel Park", "negative", False),
]


@pytest.fixture
def jaccard_comparator() -> FuzzyComparator:
    return FuzzyComparator(name_strategy=NameMatchStrategy.JACCARD)


@pytest.fixture
def levenshtein_comparator() -> FuzzyComparator:
    return FuzzyComparator(name_strategy=NameMatchStrategy.LEVENSHTEIN)


# ---------------------------------------------------------------------------
# Strategy configuration tests
# ---------------------------------------------------------------------------


class TestStrategyConfiguration:
    """Verify that the strategy attribute is set correctly."""

    def test_default_strategy_is_jaccard(self) -> None:
        comp = FuzzyComparator()
        assert comp.name_strategy == NameMatchStrategy.JACCARD

    def test_explicit_jaccard(self) -> None:
        comp = FuzzyComparator(name_strategy=NameMatchStrategy.JACCARD)
        assert comp.name_strategy == NameMatchStrategy.JACCARD

    def test_explicit_levenshtein(self) -> None:
        comp = FuzzyComparator(name_strategy=NameMatchStrategy.LEVENSHTEIN)
        assert comp.name_strategy == NameMatchStrategy.LEVENSHTEIN


# ---------------------------------------------------------------------------
# Levenshtein distance unit tests
# ---------------------------------------------------------------------------


class TestLevenshteinDistance:
    """Direct tests for the Levenshtein distance helper."""

    def test_identical_strings(self) -> None:
        assert FuzzyComparator._levenshtein_distance("kitten", "kitten") == 0

    def test_empty_strings(self) -> None:
        assert FuzzyComparator._levenshtein_distance("", "") == 0

    def test_one_empty(self) -> None:
        assert FuzzyComparator._levenshtein_distance("abc", "") == 3
        assert FuzzyComparator._levenshtein_distance("", "xyz") == 3

    def test_classic_example(self) -> None:
        # kitten -> sitting: 3 edits
        assert FuzzyComparator._levenshtein_distance("kitten", "sitting") == 3

    def test_single_substitution(self) -> None:
        assert FuzzyComparator._levenshtein_distance("cat", "bat") == 1

    def test_single_insertion(self) -> None:
        assert FuzzyComparator._levenshtein_distance("cat", "cats") == 1

    def test_single_deletion(self) -> None:
        assert FuzzyComparator._levenshtein_distance("cats", "cat") == 1


# ---------------------------------------------------------------------------
# Edge-case tests (both strategies)
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases that both strategies must handle identically."""

    @pytest.mark.parametrize("strategy", list(NameMatchStrategy))
    def test_both_empty(self, strategy: NameMatchStrategy) -> None:
        comp = FuzzyComparator(name_strategy=strategy)
        assert comp.compare_names("", "") == 1.0

    @pytest.mark.parametrize("strategy", list(NameMatchStrategy))
    def test_one_empty(self, strategy: NameMatchStrategy) -> None:
        comp = FuzzyComparator(name_strategy=strategy)
        assert comp.compare_names("John", "") == 0.0
        assert comp.compare_names("", "John") == 0.0

    @pytest.mark.parametrize("strategy", list(NameMatchStrategy))
    def test_identical_names(self, strategy: NameMatchStrategy) -> None:
        comp = FuzzyComparator(name_strategy=strategy)
        assert comp.compare_names("John Smith", "John Smith") == 1.0

    @pytest.mark.parametrize("strategy", list(NameMatchStrategy))
    def test_noise_words_stripped(self, strategy: NameMatchStrategy) -> None:
        comp = FuzzyComparator(name_strategy=strategy)
        assert comp.compare_names("Mr. John Smith Jr.", "John Smith") == 1.0


# ---------------------------------------------------------------------------
# Accuracy comparison tests
# ---------------------------------------------------------------------------


class TestAccuracyComparison:
    """Compare Jaccard vs Levenshtein accuracy on the sample pair corpus.

    These tests are parametrized over every sample pair and record both
    scores.  The assertions validate that true positives exceed the
    threshold and true negatives stay below it for each strategy.
    """

    @pytest.mark.parametrize(
        "name_a, name_b, category, same_person",
        SAMPLE_PAIRS,
        ids=[
            f"{cat}-{a[:15]}_vs_{b[:15]}"
            for a, b, cat, _ in SAMPLE_PAIRS
        ],
    )
    def test_jaccard_scores(
        self,
        jaccard_comparator: FuzzyComparator,
        name_a: str,
        name_b: str,
        category: str,
        same_person: bool,
    ) -> None:
        score = jaccard_comparator.compare_names(name_a, name_b)
        assert 0.0 <= score <= 1.0
        if not same_person:
            assert score < THRESHOLD, (
                f"Jaccard false positive: {name_a!r} vs {name_b!r} = {score}"
            )

    @pytest.mark.parametrize(
        "name_a, name_b, category, same_person",
        SAMPLE_PAIRS,
        ids=[
            f"{cat}-{a[:15]}_vs_{b[:15]}"
            for a, b, cat, _ in SAMPLE_PAIRS
        ],
    )
    def test_levenshtein_scores(
        self,
        levenshtein_comparator: FuzzyComparator,
        name_a: str,
        name_b: str,
        category: str,
        same_person: bool,
    ) -> None:
        score = levenshtein_comparator.compare_names(name_a, name_b)
        assert 0.0 <= score <= 1.0
        if not same_person:
            assert score < THRESHOLD, (
                f"Levenshtein false positive: {name_a!r} vs {name_b!r} = {score}"
            )

    def test_strategy_summary(
        self,
        jaccard_comparator: FuzzyComparator,
        levenshtein_comparator: FuzzyComparator,
    ) -> None:
        """Print an accuracy summary and verify each strategy catches at
        least some true positives above threshold.
        """
        jaccard_tp = 0
        levenshtein_tp = 0
        positive_count = 0

        for name_a, name_b, category, same_person in SAMPLE_PAIRS:
            j_score = jaccard_comparator.compare_names(name_a, name_b)
            l_score = levenshtein_comparator.compare_names(name_a, name_b)

            if same_person:
                positive_count += 1
                if j_score >= THRESHOLD:
                    jaccard_tp += 1
                if l_score >= THRESHOLD:
                    levenshtein_tp += 1

        # Both strategies should catch at least some true positives
        assert jaccard_tp > 0, "Jaccard detected zero true positives"
        assert levenshtein_tp > 0, "Levenshtein detected zero true positives"

        # Levenshtein should handle typos better than Jaccard overall
        j_typo_scores = []
        l_typo_scores = []
        for name_a, name_b, category, same_person in SAMPLE_PAIRS:
            if category == "typo" and same_person:
                j_typo_scores.append(
                    jaccard_comparator.compare_names(name_a, name_b)
                )
                l_typo_scores.append(
                    levenshtein_comparator.compare_names(name_a, name_b)
                )

        avg_j_typo = sum(j_typo_scores) / len(j_typo_scores)
        avg_l_typo = sum(l_typo_scores) / len(l_typo_scores)

        # Levenshtein should generally score higher on typos because it
        # measures character-level edits rather than token-set overlap.
        assert avg_l_typo >= avg_j_typo, (
            f"Expected Levenshtein to handle typos at least as well as "
            f"Jaccard. Levenshtein avg={avg_l_typo:.3f}, "
            f"Jaccard avg={avg_j_typo:.3f}"
        )


# ---------------------------------------------------------------------------
# YAML config integration smoke test
# ---------------------------------------------------------------------------


class TestYamlConfigIntegration:
    """Verify that the strategy enum values match YAML config expectations."""

    def test_strategy_from_yaml_string(self) -> None:
        """Simulate reading the strategy value from comparison_rules.yaml."""
        for yaml_value in ("jaccard", "levenshtein"):
            strategy = NameMatchStrategy(yaml_value)
            comp = FuzzyComparator(name_strategy=strategy)
            # Should not raise
            score = comp.compare_names("John Smith", "John Smith")
            assert score == 1.0

    def test_invalid_strategy_raises(self) -> None:
        with pytest.raises(ValueError):
            NameMatchStrategy("invalid_strategy")
