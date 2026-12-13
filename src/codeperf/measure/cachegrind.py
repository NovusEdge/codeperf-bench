from pathlib import Path


def cachegrind_argv(argv: list[str], out_file: str) -> list[str]:
    # --cache-sim is off by default in valgrind 3.x; without it the miss events are absent.
    return [
        "valgrind",
        "--tool=cachegrind",
        "--cache-sim=yes",
        f"--cachegrind-out-file={out_file}",
        *argv,
    ]


def parse_cachegrind(path: Path) -> dict:
    events: list[str] = []
    summary: list[int] = []
    for line in path.read_text().splitlines():
        if line.startswith("events:"):
            events = line.split()[1:]
        elif line.startswith("summary:"):
            summary = [int(x) for x in line.split()[1:]]
    total = dict(zip(events, summary, strict=True))
    return {
        "instr": total["Ir"],
        "d1_miss": total["D1mr"] + total["D1mw"],
        "ll_miss": total["ILmr"] + total["DLmr"] + total["DLmw"],
    }
