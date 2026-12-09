from rulejury.grade import clean, grade, parse_number


def test_number_takes_last_number_of_last_line():
    g = {"type": "number", "answer": 3800}
    assert grade(g, "3800")
    assert grade(g, "1500 + 300 + 2000 = 3800")
    assert grade(g, "Answer: 3,800 g")
    assert not grade(g, "3.8")
    assert not grade(g, "3800\nTotal = 38")


def test_number_does_not_read_european_decimal_comma_as_thousands():
    assert parse_number("1250,5") == 5.0  # only groups of exactly three digits are thousands
    assert parse_number("1,250") == 1250.0


def test_number_handles_empty_and_words():
    g = {"type": "number", "answer": 5}
    assert not grade(g, "")
    assert not grade(g, "five")
    assert grade(g, "5 days.")


def test_exact_ignores_case_quotes_and_trailing_period():
    g = {"type": "exact", "answer": "castors"}
    assert grade(g, "Castors.")
    assert grade(g, "'castors'")
    assert grade(g, "**castors**")
    assert not grade(g, "The castors")


def test_month_accepts_name_or_short_form():
    g = {"type": "month", "answer": "April"}
    assert grade(g, "April")
    assert grade(g, "april 2025")
    assert grade(g, "Apr")
    assert not grade(g, "March")
    assert not grade(g, "Aprilish")


def test_json_must_be_bare_and_equal():
    g = {"type": "json", "answer": {"city": "Lyon", "population": 1200000}}
    assert grade(g, '{"city": "Lyon", "population": 1200000}')
    assert not grade(g, '```json\n{"city": "Lyon", "population": 1200000}\n```')
    assert not grade(g, '{"city": "Lyon", "population": "1,200,000"}')
    assert not grade(g, "not json")


def test_clean_strips_answer_label():
    assert clean("Some text\nFinal answer: 42.") == "42"
