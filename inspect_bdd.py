"""Summarize BDD100K labels without printing image data."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path)
    args = parser.parse_args()
    data = json.loads(args.annotation.read_text(encoding="utf-8"))
    counts = Counter(label["category"] for row in data for label in row.get("labels", []))
    print(f"{len(data)} images")
    for name, count in counts.most_common():
        print(name, count)


if __name__ == "__main__":
    main()
