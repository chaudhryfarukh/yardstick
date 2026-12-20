import pytest
from pydantic import TypeAdapter, ValidationError

from tests.conftest import make_ctx, score
from yardstick.scorers import Scorer
from yardstick.scorers.overlap import (
    Bleu,
    ChrF,
    chrf,
    sentence_bleu,
    tokenize_13a,
    tokenize_intl,
)

# Every expected value below was computed with sacrebleu 2.6.0 (sentence_chrf,
# CHRF(word_order=2).sentence_score and sentence_bleu with default settings).
CASES = [
    # hypothesis, references, chrF, chrF++, BLEU 13a, BLEU intl
    ("The cat sat on the mat.", ["The cat is on the mat."],
     67.1727, 69.4370, 48.8923, 48.8923),
    ("There is a cat on the mat.", ["The cat is on the mat.", "A cat sits on the mat."],
     57.0377, 59.2471, 38.2603, 38.2603),
    ("أعد تشغيل الخادوم، ثم حدّث الملف؟", ["أعد تشغيل الخادم بعد تحديث ملف الإعدادات."],
     41.1104, 36.0193, 11.6317, 11.0448),
    ("لا تضع كل البيض في سلة واحدة", ["لا تضع كل البيض في سلة واحدة."],
     96.0312, 94.2938, 86.6878, 86.6878),
    ("Price: $1,234.50 (incl. VAT) -- 3-4 days",
     ["The price is $1,234.50 including VAT, delivery 3-4 days"],
     35.9363, 35.1404, 21.9728, 9.2384),
    ("Hi", ["Hello there, how are you?"], 2.9070, 1.9380, 0.0, 0.0),
    ("", ["Something"], 0.0, 0.0, 0.0, 0.0),
]  # fmt: skip


@pytest.mark.parametrize(("hyp", "refs", "chrf_", "chrfpp", "bleu", "bleu_intl"), CASES)
def test_metrics_match_sacrebleu(hyp, refs, chrf_, chrfpp, bleu, bleu_intl):
    assert chrf(hyp, refs) == pytest.approx(chrf_, abs=1e-4)
    assert chrf(hyp, refs, word_order=2) == pytest.approx(chrfpp, abs=1e-4)
    assert sentence_bleu(hyp, refs) == pytest.approx(bleu, abs=1e-4)
    assert sentence_bleu(hyp, refs, tokenize="intl") == pytest.approx(bleu_intl, abs=1e-4)


def test_tokenizers():
    assert tokenize_13a("It costs $1,234.50, (approx.)") == [
        "It", "costs", "$", "1,234.50", ",", "(", "approx", ".", ")",
    ]  # fmt: skip
    # 13a only knows ASCII punctuation; intl splits off the Arabic comma and question mark.
    assert tokenize_13a("نعم، لماذا؟") == ["نعم،", "لماذا؟"]
    assert tokenize_intl("نعم، لماذا؟") == ["نعم", "،", "لماذا", "؟"]


def test_identical_text_scores_100_and_unrelated_text_scores_low():
    text = "The parcel was not delivered because the address was incomplete."
    assert chrf(text, [text]) == pytest.approx(100)
    assert sentence_bleu(text, [text]) == pytest.approx(100)
    assert chrf("Bananas are yellow.", [text]) < 20
    assert sentence_bleu("Bananas are yellow.", [text]) < 5  # only the full stop matches


async def test_chrf_scorer_uses_the_best_reference_and_normalises():
    scorer = ChrF(pass_at=0.6, normalize=("nfkc", "arabic"))
    # Diacritics and the alef form differ from the reference; the arabic step removes both.
    ctx = make_ctx(expected={"reference": ["قطعة أثرية", "لا تضع كل البيض في سلة واحدة."]})
    result = await score(scorer, "لا تَضَع كل البيض في سلّة واحدة.", ctx)
    assert result.value == pytest.approx(1.0)
    assert result.passed


async def test_bleu_scorer_reports_a_miss_and_skips_cases_without_a_reference():
    scorer = Bleu(pass_at=0.5)
    ctx = make_ctx(expected={"reference": "The cat is on the mat."})
    result = await score(scorer, "The cat sat on the mat.", ctx)
    assert result.value == pytest.approx(0.488923, abs=1e-6)
    assert not result.passed
    assert result.detail == "bleu 0.489 is below 0.5"
    assert await scorer.score("anything", make_ctx(expected={})) is None


def test_overlap_scorers_need_an_explicit_pass_threshold():
    adapter: TypeAdapter[Scorer] = TypeAdapter(Scorer)
    with pytest.raises(ValidationError, match="pass_at"):
        adapter.validate_python({"type": "chrf"})
    scorer = adapter.validate_python({"type": "bleu", "pass_at": 0.3, "tokenize": "intl"})
    assert isinstance(scorer, Bleu)
