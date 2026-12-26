from ranges import parse_range


def test_single_values():
    assert parse_range("4,7") == [4, 7]


def test_inclusive_range():
    assert parse_range("1-3") == [1, 2, 3]


def test_mixed():
    assert parse_range("1-2, 5") == [1, 2, 5]
