import logging
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import gdown
import requests
import yaml

from codeperf.schema import REPO

log = logging.getLogger(__name__)


def open_stream(url_or_path: str) -> BinaryIO:
    if not url_or_path.startswith(("http://", "https://")):
        return open(url_or_path, "rb")
    resp = requests.get(url_or_path, stream=True, timeout=(30, 300))
    resp.raise_for_status()
    # Without this, a Content-Encoding: gzip response would reach tarfile compressed twice.
    resp.raw.decode_content = True
    return resp.raw


def stream_extract(url_or_path: str, keep: Callable[[str], bool], dest: Path) -> list[str]:
    """One pass over a (possibly remote) tar; writes only members where keep(name) holds."""
    extracted: list[str] = []
    with tarfile.open(fileobj=open_stream(url_or_path), mode="r|*") as tar:
        for member in tar:
            if not keep(member.name):
                continue
            try:
                tar.extract(member, path=dest, filter="data")
            except tarfile.FilterError:
                # Name only: the archive is untrusted and its content must not reach logs.
                log.warning("skipped unsafe member %s", member.name)
                continue
            extracted.append(member.name)
    return extracted


def fetch_pie(dest: Path) -> Path:
    sources = yaml.safe_load((REPO / "config/sources.yaml").read_text())["pie"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, file_id in sources.items():
        target = dest / name
        if not target.exists():
            gdown.download(id=str(file_id), output=str(target), quiet=True, resume=True)
    return dest
