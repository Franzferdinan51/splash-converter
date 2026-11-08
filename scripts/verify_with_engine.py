#!/usr/bin/env python3
"""Verify a Splash package with the ENGINE'S OWN validator, not a port.

The converter's built-in verify (converter/package.py) is a careful port
of the installer's rules — but a port can drift. This harness runs the
real thing: `install/legacy.py` from a Splash 1.3.0 checkout (the last
release whose installer accepts packages; 1.3.1 removed package loading),
imported in place, applying its validate_manifest + verify_artifacts to
the package directory you name.

Usage:
    python3 scripts/verify_with_engine.py --root output/pkg \
        --splash-tree ~/splash-1.3.0 [--quick]

Get the tree with:  git clone --branch 1.3.0 --depth 1 \
    https://github.com/incoai/splash ~/splash-1.3.0

--quick checks manifest + artifact sizes only; the default also
re-hashes every artifact (legacy.verify_artifacts with full=True).
Exit status is 0 only when the engine's validator accepts the package.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="verify_with_engine")
    p.add_argument("--root", required=True, help="package directory")
    p.add_argument("--splash-tree",
                   default=os.environ.get("SPLASH_130_TREE", "~/splash-1.3.0"),
                   help="Splash checkout at tag 1.3.0 (default ~/splash-1.3.0 "
                        "or $SPLASH_130_TREE)")
    p.add_argument("--quick", action="store_true",
                   help="skip artifact re-hashing")
    args = p.parse_args(argv)

    tree = Path(os.path.expanduser(args.splash_tree))
    legacy_py = tree / "install" / "legacy.py"
    if not legacy_py.exists():
        print(f"error: {legacy_py} not found — the --splash-tree must be a "
              "Splash checkout at tag 1.3.0 (the last package-capable "
              "release). Clone it with:\n"
              "  git clone --branch 1.3.0 --depth 1 "
              "https://github.com/incoai/splash ~/splash-1.3.0",
              file=sys.stderr)
        return 2

    root = Path(args.root)
    if not (root / "manifest.json").exists():
        print(f"error: {root}/manifest.json not found", file=sys.stderr)
        return 2

    sys.path.insert(0, str(tree))
    try:
        from install import legacy, models
    except ImportError as e:
        print(f"error: could not import the 1.3.0 installer from {tree}: {e}",
              file=sys.stderr)
        return 2

    try:
        manifest = legacy.validate_manifest(root / "manifest.json")
        legacy.verify_artifacts(root, manifest, full=not args.quick)
    except models.ModelError as e:
        print(f"ENGINE VERIFY FAILED (Splash 1.3.0 install/legacy.py): {e}")
        return 1

    n = len(manifest["artifacts"])
    total = sum(r["size"] for r in manifest["artifacts"])
    print(f"ENGINE VERIFY PASSED (Splash 1.3.0 install/legacy.py): "
          f"{n} artifacts, {total:,} bytes, "
          f"hashes {'checked' if not args.quick else 'skipped (--quick)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
