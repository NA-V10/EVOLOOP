from textstats import word_count, word_frequencies


def test_word_count():
    assert word_count("a b  c") == 3


def test_word_frequencies_case_insensitive():
    assert word_frequencies("The cat the hat") == {"the": 2, "cat": 1, "hat": 1}


def test_word_frequencies_empty():
    assert word_frequencies("") == {}
