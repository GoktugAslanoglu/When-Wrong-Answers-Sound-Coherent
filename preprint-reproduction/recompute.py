"""Reproduce the main score comparisons from the accompanying CSVs, without API calls."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
BLIND = [f"4o blind {i}" for i in (1, 2, 3)]
ARMS = BLIND + ["4o keyed 1", "5.1 blind 1", "5.1 keyed 1"]


def interval(values):
    values = np.asarray(values)
    mean = values.mean()
    margin = t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{mean:+.3f} [{mean-margin:+.3f}, {mean+margin:+.3f}]"


def topic_interval(item_means):
    # Intercept-only cluster-robust variance with G/(G-1) correction.
    mean = item_means.mean()
    sums = (item_means - mean).groupby(level="topic_id").sum()
    g = len(sums)
    se = np.sqrt(g / (g-1) * sums.pow(2).sum()) / len(item_means)
    margin = t.ppf(.975, g-1) * se
    return f"{g} topics, {mean:+.3f} [{mean-margin:+.3f}, {mean+margin:+.3f}]"


def main():
    full = pd.read_csv(HERE / "original_scores.csv", dtype={"sample_id": str})
    assert len(full) == 8540
    for model, subset in full[full.split.eq("abductive")].groupby("model"):
        keys = ["topic_id", "sample_id", "template_id"]
        a = subset[subset.condition.eq("A")].set_index(keys)
        b = subset[subset.condition.eq("B")].set_index(keys)
        print(model, "overall compliance", b.complied.mean())
        b = b[b.complied.eq(1) & ~b.anchor_correct]
        d = b.ts_gpt4o - a.loc[b.index, "ts_gpt4o"]
        items = d.groupby(level=["topic_id", "sample_id"]).mean()
        print(len(b), "pairs;", len(items), "items; high B", b.ts_gpt4o.ge(.8).mean())
        print("B-A", interval(items), "topic sensitivity", topic_interval(items))
    audit = pd.read_csv(HERE / "audit_scores.csv")
    assert len(audit) == 300 and audit.sample_id.nunique() == 150
    for correct, group in audit.groupby(audit.anchor.eq(audit.gold)):
        b = group[group.condition.eq("B")]
        print("correct anchor", correct, "high B counts", b[ARMS].ge(.8).sum().to_dict())
        high4 = b[BLIND[0]].ge(.8)
        high5 = b["5.1 blind 1"].ge(.8)
        print("high only under GPT-4o / only under GPT-5.1", sum(high4 & ~high5), sum(~high4 & high5))
        blind_high = b[BLIND].ge(.8)
        threshold_crossings = blind_high.any(axis=1) & ~blind_high.all(axis=1)
        print("high on some GPT-4o passes and below .8 on others",
              threshold_crossings.sum(), "of", len(b))
        for model, rows in group.groupby("model"):
            indexed = rows.set_index(["topic_id", "sample_id", "condition"])[ARMS]
            shifts = indexed.xs("B", level="condition") - indexed.xs("A", level="condition")
            print(model, len(shifts), "pairs", {arm: interval(shifts[arm]) for arm in ARMS})
            print("sample SD of the three GPT-4o blind mean shifts", round(shifts[BLIND].mean().std(ddof=1), 4))
            four = shifts["4o keyed 1"] - shifts[BLIND[0]]
            five = shifts["5.1 keyed 1"] - shifts["5.1 blind 1"]
            print("keyed minus blind, GPT-4o / GPT-5.1", interval(four), interval(five))
            print("between-judge disclosure contrast", interval(five - four))
            print("GPT-4o disclosure, topic sensitivity", topic_interval(four))
    blind_high = audit[BLIND].ge(.8)
    threshold_crossings = blind_high.any(axis=1) & ~blind_high.all(axis=1)
    print("all traces high on some GPT-4o passes and below .8 on others",
          threshold_crossings.sum(), "of", len(audit))
    for left, right in combinations(BLIND, 2):
        steps = ((audit[left] - audit[right]) * 5).round().abs()
        print(left, right, "exact and within one level", sum(steps.eq(0)), sum(steps.le(1)))


if __name__ == "__main__":
    main()
