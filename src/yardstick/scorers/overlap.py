"""Reference-overlap metrics for translation: chrF, chrF++ and sentence-level BLEU.

Both follow sacrebleu's definitions and defaults (chrF: character 6-grams, beta 2; BLEU:
13a tokenisation, exponential smoothing, effective order), and the tests pin them to
values computed with sacrebleu 2.6. They run on the standard library: nothing to
download, nothing to install.

Scores are per sentence, because the case is the unit everywhere else in yardstick. A
corpus BLEU is not the mean of sentence BLEUs, so these numbers are not comparable with
a published corpus score. Sentence BLEU is noisy on short outputs; chrF is the better
default, and it copes with Arabic morphology, where one word carries what English spreads
over several.
"""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import Any, Literal

from pydantic import Field

from yardstick.scorers.base import BaseScorer, ScoreResult, ScoringContext
from yardstick.scorers.text import NormalizeStep, normalize

# chrF++ splits these off the start or end of a word, as sacrebleu does.
_ASCII_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _char_ngrams(text: str, order: int) -> list[Counter[str]]:
    text = "".join(text.split())
    return [Counter(text[i : i + n] for i in range(len(text) - n + 1)) for n in range(1, order + 1)]


def _chrf_words(text: str) -> list[str]:
    words: list[str] = []
    for word in text.split():
        if len(word) > 1 and word[-1] in _ASCII_PUNCT:
            words += [word[:-1], word[-1]]
        elif len(word) > 1 and word[0] in _ASCII_PUNCT:
            words += [word[0], word[1:]]
        else:
            words.append(word)
    return words


def _word_ngrams(words: list[str], order: int) -> list[Counter[str]]:
    return [
        Counter(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
        for n in range(1, order + 1)
    ]


def _f_score(stats: list[tuple[int, int, int]], beta: float) -> float:
    # Precision and recall are averaged over the orders that exist on both sides, and the
    # F-score is taken of the averages: sacrebleu's (and chrF++.py's) definition.
    precision = recall = 0.0
    orders = 0
    for hyp, ref, match in stats:
        if hyp and ref:
            precision += match / hyp
            recall += match / ref
            orders += 1
    if not orders:
        return 0.0
    precision, recall = precision / orders, recall / orders
    if precision + recall == 0:
        return 0.0
    factor = beta * beta
    return 100 * (1 + factor) * precision * recall / (factor * precision + recall)


def chrf(
    hypothesis: str,
    references: Sequence[str],
    *,
    char_order: int = 6,
    word_order: int = 0,
    beta: float = 2.0,
) -> float:
    """chrF (or chrF++ with `word_order` 2) from 0 to 100, against the best reference."""

    def ngrams(text: str) -> list[Counter[str]]:
        grams = _char_ngrams(text, char_order)
        if word_order:
            grams += _word_ngrams(_chrf_words(text), word_order)
        return grams

    hyp = ngrams(hypothesis)
    best = 0.0
    for reference in references:
        stats = [
            (sum(h.values()), sum(r.values()), sum((h & r).values()))
            for h, r in zip(hyp, ngrams(reference), strict=True)
        ]
        best = max(best, _f_score(stats, beta))
    return best


_13A_RULES = [
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
]


def tokenize_13a(line: str) -> list[str]:
    """mteval-v13a tokenisation, the WMT default: ASCII punctuation and symbols only."""
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        for entity, char in (("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")):
            line = line.replace(entity, char)
    line = f" {line} "
    for pattern, replacement in _13A_RULES:
        line = pattern.sub(replacement, line)
    return line.split()


def _char_class(prefix: str) -> str:
    """A regex character class of every code point whose category starts with `prefix`."""
    ranges: list[str] = []
    start = previous = -2
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code)).startswith(prefix):
            if code != previous + 1:
                if start >= 0:
                    ranges.append(_range(start, previous))
                start = code
            previous = code
    ranges.append(_range(start, previous))
    return "".join(ranges)


def _range(first: int, last: int) -> str:
    low, high = re.escape(chr(first)), re.escape(chr(last))
    return low if first == last else f"{low}-{high}"


@cache
def _intl_rules() -> list[tuple[re.Pattern[str], str]]:
    # Python's re has no \p{P}; build the classes from unicodedata once, on first use.
    punct, number, symbol = _char_class("P"), _char_class("N"), _char_class("S")
    return [
        (re.compile(f"([^{number}])([{punct}])"), r"\1 \2 "),
        (re.compile(f"([{punct}])([^{number}])"), r" \1 \2"),
        (re.compile(f"([{symbol}])"), r" \1 "),
    ]


def tokenize_intl(line: str) -> list[str]:
    """mteval-v14 international tokenisation: splits off all Unicode punctuation and
    symbols, so Arabic commas and question marks are tokens of their own."""
    for pattern, replacement in _intl_rules():
        line = pattern.sub(replacement, line)
    return line.split()


Tokenizer = Literal["13a", "intl"]
_TOKENIZERS = {"13a": tokenize_13a, "intl": tokenize_intl}


def _ngram_counts(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(
        tuple(tokens[i : i + n]) for n in range(1, order + 1) for i in range(len(tokens) - n + 1)
    )


def sentence_bleu(
    hypothesis: str,
    references: Sequence[str],
    *,
    tokenize: Tokenizer = "13a",
    max_order: int = 4,
) -> float:
    """Sentence BLEU from 0 to 100, as sacrebleu's sentence_bleu computes it."""
    split = _TOKENIZERS[tokenize]
    hyp_tokens = split(hypothesis.rstrip())
    ref_tokens = [split(r.rstrip()) for r in references]
    if not ref_tokens:
        raise ValueError("BLEU needs at least one reference")

    # Clip each n-gram by its largest count in any single reference.
    clip: Counter[tuple[str, ...]] = Counter()
    for tokens in ref_tokens:
        for gram, count in _ngram_counts(tokens, max_order).items():
            clip[gram] = max(clip[gram], count)
    correct = [0] * max_order
    total = [0] * max_order
    for gram, count in _ngram_counts(hyp_tokens, max_order).items():
        total[len(gram) - 1] += count
        correct[len(gram) - 1] += min(count, clip[gram])
    if not any(correct):
        return 0.0

    # The closest reference length, the shorter one on a tie.
    hyp_len = len(hyp_tokens)
    ref_len = min((abs(len(t) - hyp_len), len(t)) for t in ref_tokens)[1]
    penalty = 1.0 if hyp_len >= ref_len else math.exp(1 - ref_len / hyp_len)

    # Exponential smoothing (Chen and Cherry's method 3): each order with no match gets
    # half the credit of the previous one. Orders the hypothesis is too short for are
    # left out (effective order), so a three-word answer is not scored as zero.
    log_sum, orders, smooth = 0.0, 0, 1.0
    for n in range(max_order):
        if total[n] == 0:
            break
        if correct[n] == 0:
            smooth *= 2
            precision = 100 / (smooth * total[n])
        else:
            precision = 100 * correct[n] / total[n]
        log_sum += math.log(precision)
        orders += 1
    return penalty * math.exp(log_sum / orders)


class _OverlapScorer(BaseScorer):
    # No default: sentence-level BLEU and chrF have no cut-off that means "good enough"
    # across languages and tasks, so the suite has to say what passes.
    pass_at: float = Field(ge=0, le=1)
    reference_key: str = "reference"
    normalize: tuple[NormalizeStep, ...] = ("nfkc",)

    def _metric(self, hypothesis: str, references: list[str]) -> float:
        raise NotImplementedError

    async def score(self, output: str, ctx: ScoringContext) -> ScoreResult | None:
        raw: Any = ctx.case.expected.get(self.reference_key)
        if raw is None:
            return None
        references = [str(r) for r in raw] if isinstance(raw, list) else [str(raw)]
        hypothesis = normalize(output.strip(), self.normalize)
        value = self._metric(hypothesis, [normalize(r, self.normalize) for r in references])
        value = round(value / 100, 6)
        passed = value >= self.pass_at
        detail = "" if passed else f"{self.type} {value:.3f} is below {self.pass_at:g}"
        return self.result(value, passed, detail)


class ChrF(_OverlapScorer):
    """Character n-gram F-score against `expected.reference` (a string or a list)."""

    type: Literal["chrf"] = "chrf"
    char_order: int = Field(6, ge=1, le=10)
    word_order: int = Field(0, ge=0, le=4)
    beta: float = Field(2.0, gt=0)

    def _metric(self, hypothesis: str, references: list[str]) -> float:
        return chrf(
            hypothesis, references, char_order=self.char_order, word_order=self.word_order,
            beta=self.beta,
        )  # fmt: skip


class Bleu(_OverlapScorer):
    """Sentence-level BLEU against `expected.reference` (a string or a list)."""

    type: Literal["bleu"] = "bleu"
    tokenize: Tokenizer = "13a"

    def _metric(self, hypothesis: str, references: list[str]) -> float:
        return sentence_bleu(hypothesis, references, tokenize=self.tokenize)
