from codeperf.measure.check import expected_by_majority, outputs_match


def test_float_and_whitespace_tolerance():
    assert outputs_match(b"1 2\r\n3.0000001\n", b"1 2\n3.0\n")
    assert not outputs_match(b"1 2\n", b"1 3\n")
    assert not outputs_match(b"1 2", b"1 2 3")

def test_integers_compare_exactly():
    assert not outputs_match(b"999999937", b"999999938")
    assert not outputs_match(b"123456789012", b"123456789013")
    assert outputs_match(b"+5 007", b"5 7")
    assert outputs_match(b"3.0000001", b"3")


def test_majority_needs_three_and_strict_majority():
    assert expected_by_majority({"a": b"1", "b": b"1"}) is None
    assert expected_by_majority({"a": b"1", "b": b"1", "c": b"2"}) == b"1"
    assert expected_by_majority({"a": b"1", "b": b"2", "c": b"3"}) is None
