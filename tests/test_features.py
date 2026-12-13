from pathlib import Path

from codeperf.features import pair_features, program_features

FIX = Path(__file__).parent / "fixtures/toy"


def test_loop_depth_and_io():
    f = program_features((FIX / "loops.cpp").read_text(), "cpp")  # two nested for-loops, cin with sync_with_stdio(false)
    assert f["max_loop_depth"] == 2 and f["n_loops"] == 2 and f["io_fast"] == 1 and f["io_slow"] == 0
    assert f["n_vector_list"] == 1
    g = program_features((FIX / "loops.py").read_text(), "py")  # one loop, recursion, input()
    assert g["max_loop_depth"] == 1 and g["has_recursion"] == 1 and g["io_slow"] == 1


def test_container_and_sort_counts():
    f = program_features("import heapq\nd = {}\nh = []\nheapq.heappush(h, 1)\nx = sorted(h)\n", "py")
    assert f["n_hash"] == 1 and f["n_deque_heap"] >= 1 and f["n_sort"] == 1
    g = program_features("#include <map>\nstd::map<int,int> m; std::unordered_set<int> u;\n", "cpp")
    assert g["n_tree_container"] == 1 and g["n_hash"] == 1


def test_pair_diff_is_antisymmetric():
    a, b = (FIX / "loops.py").read_text(), "print(sum(map(int, input().split())))\n"
    ab, ba = pair_features(a, b, "py"), pair_features(b, a, "py")
    assert all(ab[k] == -ba[k] for k in ab if k.startswith("d_"))
    assert ab["a_n_loops"] == ba["b_n_loops"]
