import re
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


_COMMENT_RE = re.compile(rb'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)


def _strip_macro_comments(text: bytes) -> bytes:
    """tree-sitter-cpp keeps a trailing `// ...` or `/* ... */` on a #define line inside the macro's
    text (preproc_arg), so it never becomes a comment node. String and char literals are skipped."""
    return _COMMENT_RE.sub(lambda m: b" " if m[0][:1] == b"/" else m[0], text)


def _is_docstring(node: Node) -> bool:
    if node.type != "expression_statement" or node.named_child_count != 1:
        return False
    if node.named_children[0].type not in ("string", "concatenated_string"):
        return False
    parent = node.parent
    if parent is None or (parent.type != "module" and (
            parent.type != "block" or parent.parent is None
            or parent.parent.type not in ("function_definition", "class_definition"))):
        return False
    first = next(c for c in parent.named_children if c.type != "comment")
    return first.id == node.id


def _removal_spans(root: Node, lang: Lang) -> list[tuple[int, int, bytes]]:
    spans = []
    for node, _ in walk(root):
        if node.type == "comment":
            # A space keeps `int/**/x` from fusing into one token; line breaks are never part of a comment node.
            spans.append((node.start_byte, node.end_byte, b" "))
        elif lang == "cpp" and node.type == "preproc_arg":
            spans.append((node.start_byte, node.end_byte, _strip_macro_comments(node.text or b"")))
        elif lang == "cpp" and node.type == "preproc_if":
            cond = node.child_by_field_name("condition")
            if cond is None or (cond.text or b"").strip() != b"0":
                continue
            # Keep an #else/#elif branch and its #endif so the file still compiles; the dead branch is dropped.
            alt = next((c for c in node.children if c.type in ("preproc_else", "preproc_elif")), None)
            spans.append((node.start_byte, alt.start_byte if alt else node.end_byte, b"#if 0\n" if alt else b""))
        elif lang == "py" and _is_docstring(node):
            # A docstring can be the whole body, which then needs a statement.
            siblings = [c for c in node.parent.named_children if c.type != "comment"]
            needs_body = node.parent.type == "block" and len(siblings) == 1
            spans.append((node.start_byte, node.end_byte, b"pass" if needs_body else b""))
    return sorted(spans, key=lambda s: s[0])


def strip_comments(src: str, lang: Lang) -> str:
    """Remove everything that can carry a user name or date: comments, text after `//` on #define
    lines, `#if 0` blocks and Python docstrings."""
    tree, data = parse(src, lang)
    out, pos = [], 0
    for start, end, replacement in _removal_spans(tree.root_node, lang):
        if start < pos:  # inside a span already removed
            continue
        out.append(data[pos:start])
        out.append(replacement)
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
