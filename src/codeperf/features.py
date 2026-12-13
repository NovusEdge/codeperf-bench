from collections import Counter

from tree_sitter import Node

from codeperf.code import IDENTIFIER_NODES, norm_tokens, parse, walk
from codeperf.schema import Lang

LOOP_NODES = {
    "cpp": {"for_statement", "while_statement", "do_statement", "for_range_loop"},
    "py": {"for_statement", "while_statement", "list_comprehension", "set_comprehension",
           "dictionary_comprehension", "generator_expression"},
}
FUNCTION_NODES = {"cpp": "function_definition", "py": "function_definition"}
CALL_NODES = {"cpp": "call_expression", "py": "call"}

# Names matched against identifier leaves; a node-type entry counts literals that have no name.
SORT_NAMES = {"cpp": {"sort", "stable_sort", "partial_sort", "nth_element"}, "py": {"sorted", "sort"}}
HASH_NAMES = {
    "cpp": {"unordered_map", "unordered_set", "unordered_multimap", "unordered_multiset"},
    "py": {"dict", "set", "defaultdict", "Counter", "frozenset"},
}
HASH_LITERALS = {"cpp": set(), "py": {"dictionary", "set", "dictionary_comprehension", "set_comprehension"}}
TREE_NAMES = {
    "cpp": {"map", "set", "multimap", "multiset"},
    "py": {"bisect", "bisect_left", "bisect_right", "insort", "SortedList", "SortedDict"},
}
VECTOR_NAMES = {"cpp": {"vector", "list", "array", "string"}, "py": {"list"}}
VECTOR_LITERALS = {"cpp": set(), "py": {"list", "list_comprehension"}}
DEQUE_HEAP_NAMES = {
    "cpp": {"deque", "queue", "priority_queue", "make_heap", "push_heap", "pop_heap"},
    "py": {"deque", "heapq", "heappush", "heappop", "heapify", "heappushpop", "queue", "PriorityQueue"},
}
FAST_IO_NAMES = {
    "cpp": {"sync_with_stdio", "scanf", "printf", "getchar", "putchar", "fread", "fwrite", "getchar_unlocked", "puts"},
    "py": {"stdin", "stdout", "readline", "readlines"},
}
SLOW_IO_NAMES = {"cpp": {"endl"}, "py": {"input"}}
STREAM_NAMES = {"cpp": {"cin", "cout"}, "py": set()}

FEATURE_KEYS = (
    "n_lines", "n_tokens", "n_loops", "max_loop_depth", "has_recursion", "n_sort", "n_hash",
    "n_tree_container", "n_vector_list", "n_deque_heap", "io_fast", "io_slow", "n_calls",
)


def _function_name(fn: Node, lang: Lang) -> str | None:
    if lang == "py":
        name = fn.child_by_field_name("name")
        return name.text.decode() if name and name.text else None
    decl = fn.child_by_field_name("declarator")
    while decl is not None and decl.type in {"function_declarator", "pointer_declarator", "reference_declarator"}:
        decl = decl.child_by_field_name("declarator")
    if decl is not None and decl.type == "qualified_identifier":
        decl = decl.child_by_field_name("name")
    return decl.text.decode() if decl is not None and decl.text else None


def _callee_name(call: Node) -> str | None:
    fn = call.child_by_field_name("function")
    if fn is None:
        return None
    if fn.type in {"field_expression", "attribute"}:
        fn = fn.child_by_field_name("field") or fn.child_by_field_name("attribute")
    elif fn.type == "qualified_identifier":
        fn = fn.child_by_field_name("name")
    return fn.text.decode() if fn is not None and fn.text else None


def _has_recursion(root: Node, lang: Lang) -> bool:
    for node, _ in walk(root):
        if node.type != FUNCTION_NODES[lang]:
            continue
        name = _function_name(node, lang)
        if name and any(
            n.type == CALL_NODES[lang] and _callee_name(n) == name for n, _ in walk(node)
        ):
            return True
    return False


def program_features(src: str, lang: Lang) -> dict[str, float]:
    tree, _ = parse(src, lang)
    ids = IDENTIFIER_NODES[lang]
    loops = LOOP_NODES[lang]
    names: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    n_loops = n_calls = max_depth = 0
    loop_depth_at: dict[int, int] = {}
    parents: dict[int, int] = {}

    for node, _ in walk(tree.root_node):
        for child in node.children:
            parents[child.id] = node.id
        enclosing = loop_depth_at.get(parents.get(node.id, -1), 0)
        depth = enclosing + (node.type in loops)
        loop_depth_at[node.id] = depth
        if node.type in loops:
            n_loops += 1
            max_depth = max(max_depth, depth)
        kinds[node.type] += 1
        if node.type == CALL_NODES[lang]:
            n_calls += 1
        if node.type in ids and node.text:
            names[node.text.decode()] += 1

    def named(table: dict, literals: dict | None = None) -> int:
        count = sum(names[n] for n in table[lang])
        return count + (sum(kinds[k] for k in literals[lang]) if literals else 0)

    uses_streams = bool(sum(names[n] for n in STREAM_NAMES[lang]))
    fast = named(FAST_IO_NAMES) > 0
    slow = named(SLOW_IO_NAMES) > 0 or (uses_streams and not fast)

    return {
        "n_lines": float(sum(1 for line in src.splitlines() if line.strip())),
        "n_tokens": float(len(norm_tokens(src, lang))),
        "n_loops": float(n_loops),
        "max_loop_depth": float(max_depth),
        "has_recursion": float(_has_recursion(tree.root_node, lang)),
        "n_sort": float(named(SORT_NAMES)),
        "n_hash": float(named(HASH_NAMES, HASH_LITERALS)),
        "n_tree_container": float(named(TREE_NAMES)),
        "n_vector_list": float(named(VECTOR_NAMES, VECTOR_LITERALS)),
        "n_deque_heap": float(named(DEQUE_HEAP_NAMES)),
        "io_fast": float(fast),
        "io_slow": float(slow),
        "n_calls": float(n_calls),
    }


def pair_features(src_a: str, src_b: str, lang: Lang) -> dict[str, float]:
    fa, fb = program_features(src_a, lang), program_features(src_b, lang)
    out = {f"a_{k}": v for k, v in fa.items()}
    out |= {f"b_{k}": v for k, v in fb.items()}
    out |= {f"d_{k}": fa[k] - fb[k] for k in FEATURE_KEYS}
    return out
