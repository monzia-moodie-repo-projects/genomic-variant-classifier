"""Read-only: verify delivery-an archive and all named payloads before using them."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from freeze_anchor import check


def verify_candidate(archive, pins):
    expected = dict(pins)
    check(archive, expected.pop("GVC_shadow_comparison_v3.zip"))
    with ZipFile(archive) as z:
        files = [entry for entry in z.infolist() if not entry.is_dir()]
        if len(files) != len(expected) or {i.filename for i in files} != set(expected):
            raise ValueError("duplicate, missing or unexpected archive member")
        for entry in files:
            with z.open(entry) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected[entry.filename]:
                raise ValueError(f"member digest mismatch: {entry.filename}")
    return len(files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    pins=json.loads(Path(__file__).with_name("revision3-pins.json").read_text())
    print("Verified payload members:",verify_candidate(args.archive,pins))
