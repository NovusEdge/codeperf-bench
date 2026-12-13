from codeperf.select.split import assign_split


def test_split_is_stable_and_near_share():
    ids = [f"p{i:05d}" for i in range(3000)]
    s = [assign_split(i) for i in ids]
    assert s == [assign_split(i) for i in ids] and 0.27 < s.count("dev") / len(s) < 0.33
