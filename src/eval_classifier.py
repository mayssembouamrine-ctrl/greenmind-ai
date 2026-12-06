import sys
from pathlib import Path
import pandas as pd
from src.prompt_classifier import classify_prompt

BENCH = Path("data/benchmark/benchmark_prompts.csv")
HOLDOUT = Path("data/benchmark/benchmark_holdout.csv")


def evaluate(path: Path = BENCH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    preds = df["prompt"].apply(classify_prompt)
    df["predicted"] = preds.apply(lambda r: r["category"])
    df["confidence"] = preds.apply(lambda r: r["confidence"])
    df["matches"] = preds.apply(lambda r: r["matches"])
    df["correct"] = df["predicted"] == df["category"]
    return df


if __name__ == "__main__":
    path = HOLDOUT if "holdout" in sys.argv else BENCH
    df = evaluate(path)
    print("Fichier :", path)

    print("Prompts :", len(df))
    print(df["category"].value_counts().to_string())

    print(f"\nPrécision globale : {df['correct'].mean():.0%}  ({df['correct'].sum()}/{len(df)})")
    print(f"Baseline 'toujours general' : {(df['category'] == 'general').mean():.0%}")

    print("\nPrécision par catégorie :")
    print(df.groupby("category")["correct"].mean().round(2).to_string())

    print("\nMatrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(pd.crosstab(df["category"], df["predicted"]).to_string())

    errors = df[~df["correct"]]
    print(f"\nErreurs ({len(errors)}) :")
    for _, r in errors.iterrows():
        print(f"- #{r['id']} vrai={r['category']} prédit={r['predicted']} "
              f"matches={r['matches']} | {r['prompt'][:70]}")