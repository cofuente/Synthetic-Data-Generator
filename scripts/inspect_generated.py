"""Quick inspection of generated JSONL output from Step 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def inspect(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if "item" not in r:
                # Skip failure records (e.g., from log files)
                tid = r.get("trace_id", "unknown")
                print(f"--- Item {i + 1}: [FAILED] {tid} ---")
                print(f"  Error: {r.get('error', 'unknown')}")
                print()
                continue
            item = r["item"]
            print(f"--- Item {i + 1}: {r['category']} ---")
            print(f"Q: {item['question']}")
            print(f"Problem: {item['equipment_problem']}")
            steps = len(item["steps"])
            tools = len(item["tools_required"])
            tips = len(item["tips"])
            print(f"Steps: {steps}, Tools: {tools}, Tips: {tips}")
            print(f"Answer: {len(item['answer'])} chars")
            print(f"Safety: {item['safety_info']}")
            print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        # Find most recent baseline file
        files = sorted(Path("data/generated").glob("baseline_v1_*.jsonl"))
        if not files:
            print("No generated files found. Run: python -m sdg.generator --per-category 1")
            sys.exit(1)
        target = files[-1]

    print(f"Inspecting: {target}\n")
    inspect(target)
