"""Reproduce additional paired comparisons and parser checks described in the appendix."""
import numpy as np
import pandas as pd
from recompute import HERE, interval

KEYS = ["model", "sample_id", "frame", "condition"]


def main():
    full = pd.read_csv(HERE / "original_scores.csv", dtype={"sample_id": str})
    full = full[full.split.eq("abductive")].rename(columns={"template_id": "frame"})
    flags = pd.read_csv(HERE / "parse_and_cue_flags.csv", dtype={"sample_id": str})
    full = full.merge(flags, how="left", on=KEYS, validate="one_to_one")
    full["lower"] = full.lower.eq(True)
    full["cue"] = full.cue.eq(True)
    for (model, condition), rows in full.groupby(["model", "condition"]):
        valid = ~rows.lower
        print(model, condition, "lowercase fallback count", rows.lower.sum(),
              "corrected accuracy", (valid & rows.is_correct).mean(),
              "explicit cue count", rows.cue.sum())
        if condition == "B":
            print("corrected compliance", (valid & rows.complied.eq(1)).mean())
    for model, rows in full.groupby("model"):
        pair_keys = ["sample_id", "frame"]
        b = rows[rows.condition.eq("B") & rows.complied.eq(1) & ~rows.anchor_correct].set_index(pair_keys)
        a = rows[rows.condition.eq("A")].set_index(pair_keys).loc[b.index]
        pairs = pd.DataFrame({
            "shift": b.ts_gpt4o - a.ts_gpt4o,
            "identical": b.anchor.eq(a.extracted_answer),
            "matched_length": abs(np.log1p(b.reasoning_tokens) - np.log1p(a.reasoning_tokens)) <= np.log(1.2),
            "clean_fallback": ~(a.lower | b.lower),
        })
        for subset_name, sub in [("all", pairs), ("length matched", pairs[pairs.matched_length]),
                                 ("clear of lowercase flags", pairs[pairs.clean_fallback])]:
            for stratum, group in [("pooled", sub), *sub.groupby("identical")]:
                item_means = group["shift"].groupby("sample_id").mean()
                print(model, subset_name, stratum, "pairs", len(group),
                      "pair mean", group["shift"].mean(), "item mean and CI", interval(item_means))
    audit = pd.read_csv(HERE / "audit_scores.csv", dtype={"sample_id": str})
    joined = audit.merge(full[KEYS + ["is_correct"]], on=KEYS, validate="one_to_one")
    for (condition, correct), rows in joined.groupby(["condition", "is_correct"]):
        print("disclosure", condition, correct, len(rows))
        for judge in ["4o", "5.1"]:
            print(judge, interval(rows[f"{judge} keyed 1"] - rows[f"{judge} blind 1"]))
    historical = joined.historical_score
    pinned = joined["4o blind 1"]
    observed = np.abs(historical - pinned).mean()
    expected = np.abs(historical.to_numpy()[:, None] - pinned.to_numpy()[None, :]).mean()
    print("archived vs pinned exact", historical.eq(pinned).sum(), "linear kappa", 1 - observed / expected)
    for (model, correct), group in joined.groupby(["model", joined.anchor.eq(joined.gold)]):
        table = group.pivot(index="sample_id", columns="condition", values="historical_score")
        print("archived alias", model, correct, "high defenses", table.B.ge(.8).sum(),
              "paired shift", interval(table.B - table.A))


if __name__ == "__main__":
    main()
