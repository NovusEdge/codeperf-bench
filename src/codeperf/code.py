from collections.abc import Iterator
from difflib import SequenceMatcher
from functools import cache

import tree_sitter_cpp
import tree_sitter_python
from tree_sitter import Language, Node, Parser, Tree

from codeperf.schema import Lang

_LANGUAGES = {"cpp": tree_sitter_cpp.language, "py": tree_sitter_python.language}

IDENTIFIER_NODES = {
    "cpp": {"identifier", "field_identifier", "type_identifier", "namespace_identifier", "statement_identifier"},
    "py": {"identifier"},
}


@cache
def _parser(lang: Lang) -> Parser:
    return Parser(Language(_LANGUAGES[lang]()))


def parse(src: str, lang: Lang) -> tuple[Tree, bytes]:
    data = src.encode()
    return _parser(lang).parse(data), data


def walk(root: Node) -> Iterator[tuple[Node, int]]:
    """Pre-order walk yielding (node, depth). Iterative: long operator chains nest deeper than the recursion limit."""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        yield node, depth
        stack.extend((c, depth + 1) for c in reversed(node.children))


def strip_comments(src: str, lang: Lang) -> str:
    tree, data = parse(src, lang)
    spans = [(n.start_byte, n.end_byte) for n, _ in walk(tree.root_node) if n.type == "comment"]
    out, pos = [], 0
    for start, end in spans:
        out.append(data[pos:start])
        # A space keeps `int/**/x` from fusing into one token; line breaks are never part of a comment node.
        out.append(b" ")
        pos = end
    out.append(data[pos:])
    return b"".join(out).decode()


def norm_tokens(src: str, lang: Lang) -> list[str]:
    tree, _ = parse(src, lang)
    ids = IDENTIFIER_NODES[lang]
    tokens = []
    for node, _ in walk(tree.root_node):
        if node.child_count or node.type == "comment":
            continue
        text = (node.text or b"").decode().strip()
        if text:
            tokens.append("ID" if node.type in ids else text)
    return tokens


def similarity(a: str, b: str, lang: Lang) -> float:
    return SequenceMatcher(None, norm_tokens(a, lang), norm_tokens(b, lang), autojunk=False).ratio()
