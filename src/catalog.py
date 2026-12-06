from pathlib import Path
import pandas as pd
from src.data_loader import load_clean_dataset

OUT_DIR = Path("data/processed")

ID_COLS = ["Model", "API ID", "Company", "Size", "Hardware", "Host", "ContextWindow"]

QUALITY_COLS = [
    "Artificial Analysis Intelligence Index",
    "LiveCodeBench (Coding)",
    "SciCode (Coding)",
    "GPQA Diamond (Scientific Reasoning)",
    "AIME 2025 (Competition Math)",
    "IFBench (Instruction Following)",
    "AA-LCR (Long Context Reasoning)",
    "AA-OmniscienceAccuracy",
    "AA-OmniscienceNon-HallucinationRate",
]

LENGTH_COLS = [
    "length",
    "Query Length",
    "First AnswerToken (s)",
    "MedianTokens/s",
    "Mean Combined Energy (Wh)",
    "Std Combined Energy (Wh)",
    "Mean Combined Carbon (gCO2e)",
    "Mean Combined Water (Site & Source, mL)",
]


def percent_to_float(series: pd.Series) -> pd.Series:
    """'76%' -> 0.76 ; '--' ou texte illisible -> NaN ; nombres conservés."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype("string").str.strip().str.rstrip("%")
    return pd.to_numeric(s, errors="coerce") / 100


def context_to_tokens(value) -> float:
    """'128k' -> 128000 ; '1m' -> 1000000."""
    v = str(value).strip().lower()
    try:
        if v.endswith("k"):
            return float(v[:-1]) * 1_000
        if v.endswith("m"):
            return float(v[:-1]) * 1_000_000
        return float(v)
    except ValueError:
        return float("nan")


def build_tables(df: pd.DataFrame):
    last = df[df["SnapshotDate"] == df["SnapshotDate"].max()].copy()
    last["_ctx"] = last["ContextWindow"].map(context_to_tokens)
    last = last.sort_values("_ctx", ascending=False)  # plus grande fenêtre en premier

    for col in QUALITY_COLS:
        if col in last.columns and col != "Artificial Analysis Intelligence Index":
            last[col] = percent_to_float(last[col])

    catalog = (
        last[ID_COLS + QUALITY_COLS]
        .groupby("Model", as_index=False)
        .first()
    )

    by_length = last[["Model"] + LENGTH_COLS].copy()
    for col in LENGTH_COLS[1:]:
        by_length[col] = pd.to_numeric(by_length[col], errors="coerce")

    return catalog, by_length


if __name__ == "__main__":
    df = load_clean_dataset()
    catalog, by_length = build_tables(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(OUT_DIR / "models_catalog.csv", index=False)
    by_length.to_csv(OUT_DIR / "models_by_length.csv", index=False)

    print("\nCatalogue :", catalog.shape)
    print("Modèles par longueur :")
    print(by_length["length"].value_counts().to_string())
    print("\nManquants dans le catalogue (%) :")
    print((catalog.isna().mean() * 100).round(0).to_string())