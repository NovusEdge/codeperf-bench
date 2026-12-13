from pathlib import Path


def cachegrind_argv(argv: list[str], out_file: str) -> list[str]:
    # --cache-sim is off by default in valgrind 3.x; without it the miss events are absent.
    # A leading `env K=V` must wrap valgrind, not sit under it: without --trace-children valgrind
    # does not follow the exec from env into the program and writes no output file.
    split = 0
    if argv[:1] == ["env"]:
        split = 1
        while split < len(argv) and "=" in argv[split]:
            split += 1
    return [
        *argv[:split],
        "valgrind",
        "--tool=cachegrind",
        "--cache-sim=yes",
        f"--cachegrind-out-file={out_file}",
        *argv[split:],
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
