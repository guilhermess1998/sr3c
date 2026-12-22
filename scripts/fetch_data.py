"""Downloads the two public datasets into data/raw/.

    python scripts/fetch_data.py --dataset dca1
    python scripts/fetch_data.py --dataset xcad
    python scripts/fetch_data.py --dataset all

Nothing is overwritten: if the destination already exists, the download is skipped.
Use --force to download again.

Both datasets are public, and each has its own citation request (printed at the end
of the download and listed in the README). If a download fails, the script prints
where to put the zip file downloaded by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES: dict[str, dict[str, str]] = {
    "dca1": {
        # Official page: http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms.html
        # The server answers only on plain HTTP, port 8181.
        "url": "http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms_files/DB_Angiograms_134.zip",
        "archive": "DB_Angiograms_134.zip",
        "expect": "Database_134_Angiograms",
        "note": "Cite Cervantes-Sanchez et al., Applied Sciences 9(24):5507, 2019.",
    },
    "xcad": {
        # Link given in the official SSVS repository (Ma et al., ICCV 2021).
        # dl=1 asks Dropbox for the file itself instead of the preview page.
        "url": "https://www.dropbox.com/s/z0lk5oz6gt9mgd2/XCAD.zip?dl=1",
        "archive": "XCAD.zip",
        "expect": "XCAD",
        "note": "Cite Ma et al., Self-Supervised Vessel Segmentation via Adversarial "
                "Learning, ICCV 2021.",
    },
}


def _progress(done: int, total: int) -> None:
    if total <= 0:
        sys.stdout.write(f"\r  {done / 1e6:.1f} MB")
    else:
        sys.stdout.write(f"\r  {100 * done / total:5.1f}%  ({done / 1e6:.1f} / {total / 1e6:.1f} MB)")
    sys.stdout.flush()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # Dropbox and the CIMAT server refuse the default urllib User-Agent.
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            _progress(done, total)
    print()
    tmp.replace(dest)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, force: bool) -> int:
    src = SOURCES[name]
    out_dir = RAW / name
    archive = RAW / src["archive"]

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        print(f"[{name}] already in {out_dir}, skipping (use --force to download again)")
        return 0
    if force and out_dir.exists():
        shutil.rmtree(out_dir)

    if not archive.exists() or force:
        print(f"[{name}] downloading {src['url']}")
        try:
            download(src["url"], archive)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            print(f"[{name}] FAILED: {exc}", file=sys.stderr)
            print(f"[{name}] download it by hand and put the zip at {archive}",
                  file=sys.stderr)
            return 1
    else:
        print(f"[{name}] zip already downloaded: {archive}")

    print(f"[{name}] sha256 = {sha256(archive)}")
    if not zipfile.is_zipfile(archive):
        # Usual cause: Dropbox returned an HTML login or error page instead of the zip.
        print(f"[{name}] ERROR: {archive} is not a valid zip "
              f"({archive.stat().st_size / 1e3:.0f} KB). The server probably returned "
              "a web page. Download it with a browser.", file=sys.stderr)
        return 1

    print(f"[{name}] extracting into {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    if not (out_dir / src["expect"]).is_dir():
        print(f"[{name}] WARNING: expected the folder {out_dir / src['expect']}; "
              "check configs/datasets/*.yaml if the zip layout changed.", file=sys.stderr)
    print(f"[{name}] OK. {src['note']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=[*SOURCES, "all"], required=True)
    ap.add_argument("--force", action="store_true", help="download even if it exists")
    args = ap.parse_args()
    if args.dataset == "all":
        return max(fetch(n, args.force) for n in SOURCES)
    return fetch(args.dataset, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
