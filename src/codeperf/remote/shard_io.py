"""Runs inside a sandbox: moves one shard between the private HF repo and local disk.

Kept apart from `measure.run` so that only these two commands ever see HF_TOKEN.
"""

import argparse
from pathlib import Path

from codeperf.store import Store


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pull", "push"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--remote", help="path in repo (push)")
    ap.add_argument("--pattern", action="append", default=[], help="allow pattern (pull)")
    a = ap.parse_args(argv)
    store = Store(a.repo)
    if a.action == "pull":
        store.pull(a.pattern, a.local)
    else:
        store.push(a.local, a.remote, f"wall-time runs {a.remote}")


if __name__ == "__main__":
    main()
