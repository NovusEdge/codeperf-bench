from codeperf.code import norm_tokens, similarity, strip_comments

CPP = "// by user42 2019-03-01\n#include <cstdio>\nint main(){ /* fast */ int n; scanf(\"%d\",&n); }\n"


def test_strip_removes_all_comments_keeps_code():
    s = strip_comments(CPP, "cpp")
    assert "user42" not in s and "fast" not in s and "scanf" in s


def test_strip_python_shebang_and_coding_lines():
    s = strip_comments("#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nx = 1  # note\n", "py")
    assert "python3" not in s and "coding" not in s and "note" not in s and "x = 1" in s


def test_strip_comment_on_define_line():
    s = strip_comments("#define rep(i,n) for(int i=0;i<n;i++) // by user42 2019\n#define S \"//keep\" /* x user7 */\nint a;\n", "cpp")
    assert "user42" not in s and "2019" not in s and "user7" not in s
    assert "for(int i=0;i<n;i++)" in s and '"//keep"' in s and "int a;" in s


def test_strip_if_zero_blocks():
    s = strip_comments("#if 0\n// user42 wrote this\nint dead;\n#endif\nint live;\n", "cpp")
    assert "user42" not in s and "dead" not in s and "live" in s
    s = strip_comments("#if 0\nint dead_user42;\n#else\nint live;\n#endif\n", "cpp")
    assert "user42" not in s and "int live;" in s and "#endif" in s
    assert "int x;" in strip_comments("#if 1\nint x;\n#endif\n", "cpp")


def test_strip_python_docstrings():
    src = (
        '"""Created on Sat Mar 2 2019\n@author: user42"""\n'
        'class A:\n    """by user42"""\n'
        'def f():\n    """doc user42"""\n    x = "keep"\n    return x\n'
        'if True:\n    "not a docstring"\n'
    )
    s = strip_comments(src, "py")
    assert "user42" not in s and "2019" not in s
    assert '"keep"' in s and '"not a docstring"' in s
    compile(s, "s.py", "exec")


def test_block_comment_does_not_glue_tokens():
    assert norm_tokens(strip_comments("int/**/x;", "cpp"), "cpp") == norm_tokens("int x;", "cpp")


def test_rename_and_whitespace_are_near_duplicates():
    a = "def f(x):\n    return x+1\n"
    b = "def g(y):\n\n    return   y + 1\n"
    assert similarity(a, b, "py") > 0.98


def test_real_edit_is_not_duplicate():
    a = "for i in range(n):\n    s += a[i]\n"
    b = "s = sum(a)\n"
    assert similarity(a, b, "py") < 0.9


def test_identifiers_normalised():
    assert norm_tokens("x = y", "py") == ["ID", "=", "ID"]


def test_comments_are_not_tokens():
    assert norm_tokens("x = y  # hi", "py") == ["ID", "=", "ID"]
