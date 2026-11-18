"""Verify a zip split into plain numbered parts, without writing anything to disk.

Reads the parts as one seekable stream and checks every member's CRC in memory.
Standard library only, so it runs before the project image exists.

Usage: check_split_zip.py <directory> <prefix> [--names-csv FILE]
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path, PurePosixPath


class ConcatenatedParts(io.RawIOBase):
    """Read-only seekable view over files laid out one after another."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        sizes = [path.stat().st_size for path in paths]
        self.starts = [sum(sizes[:i]) for i in range(len(sizes))]
        self.size = sum(sizes)
        self.position = 0
        self.handles = [path.open("rb") for path in paths]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        index = bisect.bisect_right(self.starts, self.position) - 1
        handle = self.handles[index]
        handle.seek(self.position - self.starts[index])
        count = handle.readinto(buffer)
        self.position += count
        return count


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("--names-csv", type=Path, help="CSV whose first column lists expected image names")
    args = parser.parse_args()

    paths = sorted(args.directory.glob(f"{args.prefix}.*"))
    if not paths:
        print(f"NO PARTS FOUND for {args.prefix} in {args.directory}")
        return 2
    for path in paths:
        print(f"part {path.name} bytes={path.stat().st_size} sha256={sha256_of(path)}", flush=True)

    stream = io.BufferedReader(ConcatenatedParts(paths), buffer_size=1024 * 1024)
    print(f"first_bytes={stream.peek(4)[:4].hex()}")
    with zipfile.ZipFile(stream) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        print(f"members={len(members)} uncompressed_bytes={sum(m.file_size for m in members)}", flush=True)
        extensions = collections.Counter(PurePosixPath(m.filename).suffix.lower() for m in members)
        print(f"extensions={dict(extensions)}")
        print(f"sample_names={[m.filename for m in members[:3]]}")

        bad = []
        for number, member in enumerate(members, start=1):
            try:
                with archive.open(member) as handle:
                    while handle.read(1024 * 1024):
                        pass
            except (zipfile.BadZipFile, EOFError, OSError) as error:
                bad.append((member.filename, str(error)))
            if number % 250 == 0:
                print(f"checked {number}/{len(members)}", flush=True)
        print(f"crc_failures={len(bad)}")
        for name, error in bad[:20]:
            print(f"  BAD {name}: {error}")

    if args.names_csv:
        names_in_zip = {PurePosixPath(m.filename).name.lower() for m in members}
        with args.names_csv.open(newline="", encoding="utf-8-sig") as handle:
            sample = handle.read(2048)
            handle.seek(0)
            rows = list(csv.reader(handle, csv.Sniffer().sniff(sample, delimiters=",;\t")))
        print(f"csv_rows={len(rows)} header={rows[0]}")
        listed = {cell.strip().lower() for row in rows[1:] for cell in row if "." in cell}
        print(f"csv_names={len(listed)} missing_from_zip={len(listed - names_in_zip)} "
              f"not_in_csv={len(names_in_zip - listed)}")
        print(f"missing_examples={sorted(listed - names_in_zip)[:5]}")
        print(f"not_in_csv_examples={sorted(names_in_zip - listed)[:5]}")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
