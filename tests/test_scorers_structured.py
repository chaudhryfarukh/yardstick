import pytest
from pydantic import ValidationError

from tests.conftest import make_ctx, score
from yardstick.scorers.structured import JsonFields, JsonSchema, Numeric, extract_json, parse_number

SCHEMA = {
    "type": "object",
    "required": ["vendor", "total"],
    "properties": {"vendor": {"type": "string"}, "total": {"type": "number"}},
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Here is the result:\n{"a": 1}\nLet me know if you need more.',
        'Sure! ```\n{"a": 1}\n```',
    ],
)
def test_extract_json_accepts_common_wrappings(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_skips_braces_that_are_not_json():
    assert extract_json('Use {curly} braces. {"ok": true}') == {"ok": True}


def test_extract_json_raises_when_nothing_parses():
    with pytest.raises(ValueError, match="no JSON"):
        extract_json("I could not find an invoice.")


def test_parse_number_handles_separators_and_arabic_digits():
    assert parse_number("Total: 1,250.50 SAR") == 1250.5
    assert parse_number("المجموع ٣٬٤٥٠٫٥ ريال") == 3450.5
    assert parse_number("no digits") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Gesamtbetrag: 1.234,50 EUR", 1234.5),
        ("1,234.50", 1234.5),
        ("12,5 kg", 12.5),
        ("1,250", 1250),
        ("1.250", 1.25),
        ("1.234.567", 1234567),
        ("-0,75", -0.75),
        ("total 750.", 750),
        ("الإجمالي: ١٬٢٤٢٫٠٠ ريال", 1242),
    ],
)
def test_parse_number_reads_either_decimal_mark(text, expected):
    assert parse_number(text) == pytest.approx(expected)


async def test_json_schema_valid_and_invalid():
    scorer = JsonSchema(type="json_schema", json_schema=SCHEMA)
    ok = await score(scorer, '{"vendor": "Acme", "total": 12.5}', make_ctx())
    assert ok.passed

    bad = await score(scorer, '{"vendor": "Acme", "total": "12.5", "extra": 1}', make_ctx())
    assert not bad.passed
    assert "$.total" in bad.detail or "total" in bad.detail


async def test_json_schema_on_prose_is_a_model_failure():
    result = await score(JsonSchema(type="json_schema", json_schema=SCHEMA), "no", make_ctx())
    assert result.value == 0.0
    assert result.error is None


def test_invalid_schema_rejected_at_load():
    with pytest.raises(ValidationError, match="invalid JSON Schema"):
        JsonSchema(type="json_schema", json_schema={"type": "not-a-type"})


async def test_json_fields_partial_credit_with_tolerance_and_normalisation():
    scorer = JsonFields(type="json_fields", abs_tol=0.01)
    ctx = make_ctx(
        {
            "fields": {
                "vendor": "ACME Trading LLC",
                "total": 1250.5,
                "currency": "SAR",
                "due_date": None,
                "address": {"city": "Jeddah"},
            }
        }
    )
    output = (
        '{"vendor": "acme  trading llc", "total": "1,250.50", "currency": "USD",'
        ' "address": {"city": "Jeddah"}}'
    )
    result = await score(scorer, output, ctx)
    assert result.value == pytest.approx(4 / 5)
    assert not result.passed
    assert "currency" in result.detail


async def test_json_fields_null_expectation_catches_hallucinated_values():
    scorer = JsonFields(type="json_fields")
    ctx = make_ctx({"fields": {"due_date": None}})
    result = await score(scorer, '{"due_date": "2024-04-01"}', ctx)
    assert not result.passed
    assert (await score(scorer, '{"due_date": null}', ctx)).passed


async def test_json_fields_lists_ordered_and_unordered():
    ctx = make_ctx({"fields": {"items": ["pens", "paper"]}})
    reversed_output = '{"items": ["Paper", "Pens"]}'
    assert not (await score(JsonFields(type="json_fields"), reversed_output, ctx)).passed
    unordered = JsonFields(type="json_fields", unordered_lists=True)
    assert (await score(unordered, reversed_output, ctx)).passed


async def test_json_fields_compares_objects_inside_lists():
    want = [{"sku": "A-1", "qty": 2}, {"sku": "B-7", "qty": 1, "note": None}]
    ctx = make_ctx({"fields": {"lines": want}})
    scorer = JsonFields(type="json_fields", unordered_lists=True)
    good = '{"lines": [{"sku": "b-7", "qty": 1.0}, {"sku": "A-1", "qty": 2, "extra": "ok"}]}'
    assert (await score(scorer, good, ctx)).passed
    wrong_qty = '{"lines": [{"sku": "A-1", "qty": 3}, {"sku": "B-7", "qty": 1}]}'
    assert not (await score(scorer, wrong_qty, ctx)).passed
    invented_note = '{"lines": [{"sku": "A-1", "qty": 2}, {"sku": "B-7", "qty": 1, "note": "x"}]}'
    assert not (await score(scorer, invented_note, ctx)).passed
    assert not (await score(scorer, '{"lines": ["A-1", "B-7"]}', ctx)).passed


async def test_json_fields_does_not_treat_true_as_one():
    ctx = make_ctx({"fields": {"paid": True}})
    assert not (await score(JsonFields(type="json_fields"), '{"paid": 1}', ctx)).passed


async def test_numeric_from_json_path_pattern_and_text():
    ctx = make_ctx({"value": 99.5})
    by_path = Numeric(type="numeric", json_path="totals.gross", abs_tol=0.01)
    assert (await score(by_path, '{"totals": {"gross": 99.499}}', ctx)).passed

    by_pattern = Numeric(type="numeric", pattern=r"ANSWER:\s*(\S+)")
    assert (await score(by_pattern, "work: 12 + 87.5\nANSWER: 99.5", ctx)).passed

    last = await score(Numeric(type="numeric"), "I get 99.6", ctx)
    assert not last.passed
    assert "want 99.5" in last.detail


async def test_numeric_relative_tolerance():
    ctx = make_ctx({"value": 1000})
    assert (await score(Numeric(type="numeric", rel_tol=0.01), "1009", ctx)).passed
    assert not (await score(Numeric(type="numeric", rel_tol=0.01), "1011", ctx)).passed


def test_numeric_pattern_needs_a_group():
    with pytest.raises(ValidationError, match="capture group"):
        Numeric(type="numeric", pattern=r"\d+")
