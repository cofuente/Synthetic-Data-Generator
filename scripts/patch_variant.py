"""Rename a generation run's variant in filenames and JSONL records.

Patches prompt_variant inside every JSONL record and renames the
data/generated/ and logs/step1_ files to match the new variant name.

Usage:
    PYTHONPATH=. python scripts/patch_variant.py RUN_ID OLD_VARIANT NEW_VARIANT

Example:
    PYTHONPATH=. python scripts/patch_variant.py 151046_0a98 baseline_v2 baseline_v3

The RUN_ID is the timestamp+suffix portion after "run_" in the filename,
e.g. for baseline_v2_run_20260602_151046_0a98.jsonl use "20260602_151046_0a98"
or just "151046_0a98" (the script tries both with and without date prefix).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sdg.config import DATA_DIR, LOG_DIR


def find_run_files(run_id: str, old_variant: str) -> list[tuple[Path, str]]:
    """Discover files matching the run ID and old variant.

    Returns list of (path, prefix) tuples where prefix is e.g. "step1_".
    """
    candidates = [
        (DATA_DIR / "generated", ""),
        (LOG_DIR, "step1_"),
    ]
    found: list[tuple[Path, str]] = []
    for directory, prefix in candidates:
        pattern = f"{prefix}{old_variant}_run_*{run_id}.jsonl"
        matches = sorted(directory.glob(pattern))
        for match in matches:
            found.append((match, prefix))
    return found


def patch_jsonl(src: Path, dst: Path, old_variant: str, new_variant: str) -> int:
    """Rewrite JSONL, replacing prompt_variant in each record. Returns line count."""
    count = 0
    with src.open(encoding="utf-8") as f_in, dst.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("prompt_variant") == old_variant:
                record["prompt_variant"] = new_variant
            f_out.write(json.dumps(record) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rename a generation run's variant in filenames and JSONL records."
    )
    parser.add_argument("run_id", help="Run ID suffix, e.g. '20260602_151046_0a98'")
    parser.add_argument("old_variant", help="Current variant name, e.g. 'baseline_v2'")
    parser.add_argument("new_variant", help="Target variant name, e.g. 'baseline_v3'")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be renamed without changing anything",
    )
    args = parser.parse_args()

    files = find_run_files(args.run_id, args.old_variant)

    if not files:
        print(f"No files found matching run_id=*{args.run_id} variant={args.old_variant}")
        print("Searched:")
        print(f"  {DATA_DIR / 'generated'}/{args.old_variant}_run_*{args.run_id}.jsonl")
        print(f"  {LOG_DIR}/step1_{args.old_variant}_run_*{args.run_id}.jsonl")
        sys.exit(1)

    for src, _prefix in files:
        dst = src.with_name(src.name.replace(args.old_variant, args.new_variant, 1))

        if args.dry_run:
            print(f"  [dry-run] {src.name} → {dst.name}")
            continue

        count = patch_jsonl(src, dst, args.old_variant, args.new_variant)
        src.unlink()
        print(f"  {src.name} → {dst.name}  ({count} records patched)")

    if not args.dry_run:
        print("\nDone. Verify with:")
        sample = files[0][0].with_name(
            files[0][0].name.replace(args.old_variant, args.new_variant, 1)
        )
        print(f"  head -1 {sample} | python3 -m json.tool | grep prompt_variant")


if __name__ == "__main__":
    main()
