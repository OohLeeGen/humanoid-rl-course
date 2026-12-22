"""Verify the course CSV files or import matching files from a local directory."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "motions"


def check(folder, expected):
    errors = []
    for name, digest in expected.items():
        path = folder / name
        if not path.is_file():
            errors.append(f"Missing: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"Hash mismatch: {name}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=DEST,
                        help="Local directory with the 40 course CSV files")
    args = parser.parse_args()
    manifest = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
    if len(manifest) != 40 or any(Path(n).name != n or not n.endswith(".csv") for n in manifest):
        parser.error("Invalid motion manifest")
    source = args.source.expanduser().resolve()
    existing = {p.name: p for p in DEST.glob("*.csv")}
    extra = sorted(existing.keys() - manifest.keys())
    if extra:
        parser.error(f"Unexpected CSV files in {DEST}: {extra}")
    problems = check(source, manifest)
    if problems:
        parser.error(f"{len(problems)} problems in {source} (first 3 shown)\n"
                     + "\n".join(problems[:3]))
    if source != DEST.resolve():
        conflicts = check(DEST, {name: manifest[name] for name in existing})
        if conflicts:
            parser.error("Will not overwrite local files:\n" + "\n".join(conflicts))
        for name in manifest.keys() - existing.keys():
            with (source / name).open("rb") as src, (DEST / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
        problems = check(DEST, manifest)
        if problems:
            parser.error("\n".join(problems))
    print(f"Verified {len(manifest)} motions in {DEST}")


if __name__ == "__main__":
    main()
