from textstats import word_frequencies


def test_hidden_frequencies():
    assert word_frequencies("A a B") == {"a": 2, "b": 1}
