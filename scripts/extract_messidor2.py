"""Extract the Messidor-2 images from the split archive IMAGES.zip.001-004.

The parts are plain byte splits of one zip, already checked with check_split_zip.py (CRC of
every member, names against messidor-2.csv). Members are written flat, by file name only,
so no path in the archive can leave the target folder. Standard library only.

Usage: extract_messidor2.py <messidor2_root>
"""

from __future__ import annotations

import io
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from check_split_zip import ConcatenatedParts

EXPECTED_IMAGES = 1748  # images in the official Messidor-2 archive


def main() -> int:
    root = Path(sys.argv[1])
    parts = sorted(root.glob("IMAGES.zip.[0-9][0-9][0-9]"))
    if not parts:
        print(f"No parts found in {root}", flush=True)
        return 2
    print(f"parts={[part.name for part in parts]}", flush=True)
    target = root / "images"
    target.mkdir(exist_ok=True)

    stream = io.BufferedReader(ConcatenatedParts(parts), buffer_size=16 * 1024 * 1024)
    seen = set()
    with zipfile.ZipFile(stream) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        for member in members:
            name = PurePosixPath(member.filename).name
            if name.lower() in seen:
                raise ValueError(f"Two members share the file name {name}")
            seen.add(name.lower())
            destination = target / name
            if destination.exists() and destination.stat().st_size == member.file_size:
                continue
            temporary = destination.with_name(destination.name + ".partial")
            with archive.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            temporary.rename(destination)
    print(f"images={len(seen)} expected={EXPECTED_IMAGES}", flush=True)
    if len(seen) != EXPECTED_IMAGES:
        raise ValueError(f"Found {len(seen)} images, expected {EXPECTED_IMAGES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
