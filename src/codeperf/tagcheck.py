"""Human check of the model's edit-type tags (Task 25), from sampling to agreement.

Stripped sources never reach the laptop except the 100 sampled pairs:

1. laptop `sample`: stratified sample of the model's tags; pushes only the pair ids to the store.
2. dispatch-only workflow `tagcheck.yml` runs `export`: writes the sampled pairs' stripped
   sources to `<prefix>/tagcheck/sources.json` in the store.
3. laptop `render`: pulls that file and writes `check.html`, which the owner opens in Chrome.
4. laptop `agreement`: compares the owner's exported JSON with the model's tags and writes
   `CODEPERF_HOME/tagcheck/agreement.json`, which `gates.load_pilot` reads.
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from codeperf.schema import HOME, read_table
from codeperf.store import Store
from codeperf.tag import agreement, render_check_page, stratified_sample

log = logging.getLogger(__name__)

SAMPLE_IDS = "tagcheck/sample_ids.json"
SOURCES = "tagcheck/sources.json"


def export_sources(prefix_dir: Path, pair_ids: list[str]) -> dict[str, list[str]]:
    """pair_id -> [stripped source of A, stripped source of B]; `prefix_dir` holds tables/ and stripped/."""
    pairs = read_table("pairs", prefix_dir / "tables").set_index("pair_id")
    missing = sorted(set(pair_ids) - set(pairs.index))
    if missing:
        raise ValueError(f"{len(missing)} sampled pairs are not in the pairs table")

    def read(program_id: str, lang: str) -> str:
        return (prefix_dir / "stripped" / f"{program_id}.{lang}").read_text()

    return {
        pid: [read(pairs.a[pid], pairs.lang[pid]), read(pairs.b[pid], pairs.lang[pid])]
        for pid in pair_ids
    }


def render(sample: pd.DataFrame, sources_file: Path, out_html: Path) -> Path:
    sources = {pid: tuple(pair) for pid, pair in json.loads(Path(sources_file).read_text()).items()}
    return render_check_page(sample, sources, out_html)


def compute_agreement(sample: pd.DataFrame, human: dict[str, str]) -> dict:
    """tag.agreement plus the most frequent (model, human) disagreements, for the report."""
    model = dict(zip(sample.pair_id, sample.edit_type, strict=True))
    result = agreement(model, human)
    confused = Counter((model[k], human[k]) for k in set(model) & set(human) if model[k] != human[k])
    result["confusions"] = [{"model": m, "human": h, "n": n} for (m, h), n in confused.most_common()]
    return result


def cmd_sample(args) -> None:
    tags = pd.read_parquet(args.tags)
    pairs = read_table("pairs", args.root)
    sample = stratified_sample(tags, pairs, n=args.n)
    args.out.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.out / "sample.parquet", index=False)
    ids = args.out / "sample_ids.json"
    ids.write_text(json.dumps(list(sample.pair_id)))
    if args.store:
        Store(args.store).push(ids, f"{args.prefix}/{SAMPLE_IDS}", "Tag check sample ids")
    log.info("sampled %d pairs", len(sample))


def cmd_export(args) -> None:
    store = Store(args.store)
    store.pull([f"{args.prefix}/{SAMPLE_IDS}", f"{args.prefix}/tables/pairs.parquet",
                f"{args.prefix}/stripped/**"], args.work)
    prefix_dir = args.work / args.prefix
    ids = json.loads((prefix_dir / SAMPLE_IDS).read_text())
    out = prefix_dir / SOURCES
    out.write_text(json.dumps(export_sources(prefix_dir, ids)))
    store.push(out, f"{args.prefix}/{SOURCES}", "Tag check sources")
    log.info("exported %d pairs", len(ids))


def cmd_render(args) -> None:
    sample = pd.read_parquet(args.sample)
    pulled = Store(args.store).pull([f"{args.prefix}/{SOURCES}"], args.out / ".pull")
    page = render(sample, pulled / args.prefix / SOURCES, args.out / "check.html")
    log.info("wrote %s", page)


def cmd_agreement(args) -> None:
    result = compute_agreement(pd.read_parquet(args.sample), json.loads(args.human.read_text()))
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"n={result['n']} agreement={result['agreement']:.3f} kappa={result['kappa']:.3f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="codeperf.tagcheck", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--tags", type=Path, required=True, help="the tag job's parquet (pair_id, edit_type, p_max)")
    s.add_argument("--root", type=Path, default=HOME, help="folder with the pairs table")
    s.add_argument("--out", type=Path, default=HOME / "tagcheck")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--store", help="push the pair ids here")
    s.add_argument("--prefix", default="pilot")
    s.set_defaults(fn=cmd_sample)

    e = sub.add_parser("export", help="workflow step: write the sampled pairs' sources to the store")
    e.add_argument("--store", required=True)
    e.add_argument("--prefix", default="pilot")
    e.add_argument("--work", type=Path, required=True)
    e.set_defaults(fn=cmd_export)

    r = sub.add_parser("render")
    r.add_argument("--store", required=True)
    r.add_argument("--prefix", default="pilot")
    r.add_argument("--sample", type=Path, default=HOME / "tagcheck" / "sample.parquet")
    r.add_argument("--out", type=Path, default=HOME / "tagcheck")
    r.set_defaults(fn=cmd_render)

    a = sub.add_parser("agreement")
    a.add_argument("--sample", type=Path, default=HOME / "tagcheck" / "sample.parquet")
    a.add_argument("--human", type=Path, required=True, help="edit-type-labels.json exported from the page")
    a.add_argument("--out", type=Path, default=HOME / "tagcheck" / "agreement.json")
    a.set_defaults(fn=cmd_agreement)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
