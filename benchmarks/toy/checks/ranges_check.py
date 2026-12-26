from ranges import parse_range


def test_hidden_ranges():
    assert parse_range("3-5,9,10-11") == [3, 4, 5, 9, 10, 11]
    assert parse_range("2-2") == [2]
