import pytest
from pydantic import ValidationError

from tests.conftest import make_ctx, score
from yardstick.scorers.text import Contains, ExactMatch, RegexMatch, normalize


def test_normalize_arabic_strips_diacritics_and_unifies_letters():
    # "مَدْرَسَةٌ" with tashkeel and a tatweel vs the bare spelling with ه for ة
    assert normalize("مَدْرَســةٌ", ["arabic"]) == "مدرسه"
    assert normalize("إلى أين", ["arabic"]) == "الي اين"


def test_normalize_digits_maps_arabic_indic_to_ascii():
    assert normalize("عام ٢٠٢٤ و ۱۲", ["digits"]) == "عام 2024 و 12"
    assert normalize("٣٬٤٥٠٫٥", ["digits"]) == "3,450.5"


def test_normalize_nfkc_folds_presentation_forms():
    # U+FEFB is the lam-alef ligature presentation form
    assert normalize("\ufefb", ["nfkc"]) == "\u0644\u0627"


def test_normalize_punctuation_removes_arabic_marks():
    assert normalize("نعم، شكراً؟", ["punctuation"]) == "نعم شكراً"


async def test_exact_accepts_any_listed_answer():
    scorer = ExactMatch(type="exact")
    ctx = make_ctx({"output": ["Paris", "paris, France"]})
    assert (await score(scorer, "  Paris\n", ctx)).passed
    miss = await score(scorer, "Lyon", ctx)
    assert miss.value == 0.0
    assert "Paris" in miss.detail


async def test_exact_not_applicable_without_expectation():
    assert await ExactMatch(type="exact").score("anything", make_ctx({})) is None


async def test_contains_gives_partial_credit_and_checks_forbidden():
    scorer = Contains(type="contains")
    ctx = make_ctx({"contains": ["Riyadh", "2024"], "not_contains": ["I think"]})
    result = await score(scorer, "The office opened in Riyadh. I think.", ctx)
    assert result.value == pytest.approx(1 / 3)
    assert not result.passed
    assert "missing '2024'" in result.detail
    assert "contains 'I think'" in result.detail


async def test_contains_with_arabic_normalisation():
    scorer = Contains(type="contains", normalize=["nfkc", "arabic", "digits", "whitespace"])
    ctx = make_ctx({"contains": ["الى الرياض", "2024"]})
    result = await score(scorer, "سافرتُ إلى الرياض عام ٢٠٢٤", ctx)
    assert result.passed


async def test_regex_suite_wide_pattern_and_negation():
    arabic = RegexMatch(type="regex", pattern="[\u0600-\u06ff]")
    assert (await score(arabic, "مرحبا", make_ctx())).passed
    assert not (await score(arabic, "hello", make_ctx())).passed

    no_apology = RegexMatch(type="regex", pattern=r"\bsorry\b", must_match=False, ignore_case=True)
    result = await score(no_apology, "Sorry, I can't", make_ctx())
    assert not result.passed
    assert "unexpected match" in result.detail


async def test_regex_per_case_pattern_and_fullmatch():
    scorer = RegexMatch(type="regex", fullmatch=True)
    ctx = make_ctx({"pattern": r"\d{4}-\d{2}-\d{2}"})
    assert (await score(scorer, " 2024-03-15 \n", ctx)).passed
    assert not (await score(scorer, "Date: 2024-03-15", ctx)).passed
    assert await scorer.score("x", make_ctx({})) is None


async def test_regex_bad_case_pattern_is_a_scorer_error_not_a_model_failure():
    result = await score(RegexMatch(type="regex"), "x", make_ctx({"pattern": "(unclosed"}))
    assert result.error is not None
    assert result.value is None


def test_regex_bad_suite_pattern_fails_at_load():
    with pytest.raises(ValidationError):
        RegexMatch(type="regex", pattern="(unclosed")


def test_scorer_name_defaults_to_type():
    assert ExactMatch(type="exact").name == "exact"
    assert ExactMatch(type="exact", name="strict").name == "strict"
