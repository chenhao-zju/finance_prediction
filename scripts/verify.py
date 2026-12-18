"""Check the released runtime, model state, training inputs and published forecasts."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    if not rows:
        raise SystemExit("Empty manifest")
    for row in rows:
        expected, name = row.split("  ", 1)
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
    print(f"Verified {len(rows)} files.")


if __name__ == "__main__":
    main()
