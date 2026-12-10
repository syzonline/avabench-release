"""Check that two model runs used the same protocol.

Usage: python -m environments.check_protocol OUT_A OUT_B

Compares every ``<family>_protocol.json`` written by environments/run.py in the
two output directories.  All fields must be equal except the model name.  Exit
status 0 when they match, 1 otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

IGNORED = {"model"}


def load(directory: Path) -> dict[str, dict]:
    return {
        path.name[: -len("_protocol.json")]: json.loads(path.read_text())["protocol"]
        for path in sorted(directory.glob("*_protocol.json"))
    }


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = load(a_dir), load(b_dir)
    ok = True
    for family in sorted(set(a) | set(b)):
        if family not in a or family not in b:
            print(f"{family}: only in {a_dir if family in a else b_dir}")
            ok = False
            continue
        keys = sorted(k for k in set(a[family]) | set(b[family])
                      if k not in IGNORED and a[family].get(k) != b[family].get(k))
        if keys:
            ok = False
            for key in keys:
                print(f"{family}: {key} differs: {a[family].get(key)!r} vs {b[family].get(key)!r}")
        else:
            print(f"{family}: same protocol ({a[family]['model']} vs {b[family]['model']}; "
                  f"{a[family]['n_tasks']} tasks x {len(a[family]['conditions'])} conditions)")
    if not a and not b:
        print("no *_protocol.json files found")
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
