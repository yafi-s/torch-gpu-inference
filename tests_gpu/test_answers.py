import pytest

from bench.answers import extract, last_number, same


@pytest.mark.parametrize(
    "line,expected",
    [
        ("#### 40", "40"),
        ("#### $ 1,123", "1123"),
        ("\n  ####-8.4 \n", "-8.4"),
        ("#### 00.000", "0.000"),
        ("#### +851.1", "851.1"),
        ("#### -2,000", "-2000"),
        ("#### 75 crates", None),
        ("#### 1,23", None),
        ("#### 3.14\nin total", None),
        ("12 + 13 = 25", None),
        ("#### NaN", None),
        ("", None),
    ],
)
def test_primary(line, expected):
    assert extract(line) == expected


def test_diagnostic():
    assert last_number("Working.\nAnswer: $45.00.") == "45.00"
    assert last_number("#### 1,200 apples.") == "1200"
    assert last_number("The answer is 4.\nConfirmed.") is None
    assert same("1.00", "1")
    assert not same(None, None)
