import pytest

from finsight.calculator import CalcError, calculate
from finsight.query_parse import parse


def test_calculator_basic():
    assert calculate("(5,363 - 4,869) / 4,869 * 100") == pytest.approx(10.1458, rel=1e-4)
    assert calculate("-$1,577") == -1577


@pytest.mark.parametrize("bad", ["__import__('os')", "a + 1", "1/0", "2**1000", "open('x')"])
def test_calculator_rejects(bad):
    with pytest.raises(CalcError):
        calculate(bad)


@pytest.mark.parametrize(
    "q,company,year",
    [
        ("What is the FY2018 capital expenditure amount for 3M?", "3M", 2018),
        ("Are JnJ's FY2022 financials that of a high growth company?", "Johnson & Johnson", 2022),
        ("Does AMEX have an improving operating margin profile as of 2022?", "American Express", 2022),
        ("What is Coca Cola's FY2021 COGS % margin?", "Coca-Cola", 2021),
        ("Was there any drop in Cash between FY 2023 and Q2 of FY2024?", None, 2024),
    ],
)
def test_query_parse(q, company, year):
    m = parse(q)
    assert (m.company, m.year) == (company, year)


def test_keyword_query():
    from finsight.query_parse import keyword_query

    q = "What is the FY2018 capital expenditure for 3M? Give a response to the question by relying on the details shown in the cash flow statement."
    assert keyword_query(q) == "What is the 2018 capital expenditure for 3M?"
    assert keyword_query("Give me nothing else") == "Give me nothing else"  # never returns empty
