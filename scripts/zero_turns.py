"""Agreement on the labelled zero turns: the dev turns where all nine midterm systems get nDCG@10 = 0.

Run: uv run python scripts/zero_turns.py   (after filling the label column of results/error_analysis/zero_turns/)

The sheets person_1..3.csv split the zero turns between three people; 20 turns are on two sheets, so agreement
(Cohen's kappa) can be measured. One label per turn, from LABELS.
"""
import csv
from collections import Counter

from semeval_reteco.config import ROOT

SHEETS = ROOT / "results" / "error_analysis" / "zero_turns"
LABELS = ("near-duplicate wrong doc", "reference / pronoun", "needs reasoning", "vocabulary mismatch", "topic shift",
    "annotation issue")


def kappa(pairs):
    agree = sum(a == b for a, b in pairs) / len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[x] * right[x] for x in left) / len(pairs) ** 2
    return 1.0 if chance == 1 else (agree - chance) / (1 - chance)


def main():
    labels, empty = {}, 0
    for path in sorted(SHEETS.glob("person_*.csv")):
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                label = r["label"].strip()
                empty += not label
                if label and label not in LABELS:
                    raise SystemExit(f"{path.name} {r['domain']} {r['qid']}: unknown label {label!r}")
                if label:
                    labels.setdefault((r["domain"], r["qid"]), []).append(label)
    pairs = [tuple(v) for v in labels.values() if len(v) == 2]
    print(f"{len(labels)} turns labelled, {empty} empty cells")
    for label, n in Counter(v[0] for v in labels.values()).most_common():
        print(f"  {label}: {n}")
    if pairs:
        same = sum(a == b for a, b in pairs)
        print(f"shared turns: {len(pairs)}, same label {same}, Cohen's kappa {kappa(pairs):.2f}")


if __name__ == "__main__":
    main()
