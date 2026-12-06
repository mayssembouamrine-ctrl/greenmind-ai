import pandas as pd
from pathlib import Path

PROC = Path("data/processed")

# Catégorie du prompt -> colonne de qualité utilisée
CATEGORY_BENCHMARK = {
    "general": "Artificial Analysis Intelligence Index",
    "reasoning": "GPQA Diamond (Scientific Reasoning)",
    "summary": "AA-LCR (Long Context Reasoning)",
    "code": "LiveCodeBench (Coding)",
    "technical": "AA-OmniscienceAccuracy",
}

LENGTHS = ["Short", "Medium", "Long"]


def minmax(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Normalise entre 0 et 1 ; inverse si 'moins = mieux'."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(1.0, index=s.index)
    n = (s - lo) / (hi - lo)
    return n if higher_is_better else 1 - n


def build_candidates(category: str, length: str):
    """Retourne (candidats, exclus) pour une catégorie et une longueur."""
    bench = CATEGORY_BENCHMARK[category]
    catalog = pd.read_csv(PROC / "models_catalog.csv")
    by_length = pd.read_csv(PROC / "models_by_length.csv")

    d = by_length[by_length["length"] == length].merge(
        catalog[["Model", "Company", bench]], on="Model", how="right"
    )
    d = d.rename(columns={bench: "quality_raw"})

    d["latency_s"] = d["First AnswerToken (s)"] + d["Query Length"] / d["MedianTokens/s"]
    d["energy_wh"] = d["Mean Combined Energy (Wh)"]

    ok = d["quality_raw"].notna() & d["energy_wh"].notna() & d["latency_s"].notna()
    excluded = d.loc[~ok, ["Model", "quality_raw", "energy_wh"]].copy()
    excluded["reason"] = excluded.apply(
        lambda r: f"pas de mesure pour '{length}'" if pd.isna(r["energy_wh"])
        else f"pas de score '{bench}'", axis=1)

    c = d[ok].copy()
    c["quality_n"] = minmax(c["quality_raw"])
    c["speed_n"] = minmax(c["latency_s"], higher_is_better=False)
    c["energy_n"] = minmax(c["energy_wh"], higher_is_better=False)
    cols = ["Model", "Company", "quality_raw", "latency_s", "energy_wh",
            "quality_n", "speed_n", "energy_n"]
    return c[cols].reset_index(drop=True), excluded.reset_index(drop=True)

PRESETS = {
    "balanced":    {"quality": 0.34, "speed": 0.33, "energy": 0.33},
    "quality":     {"quality": 0.70, "speed": 0.15, "energy": 0.15},
    "speed":       {"quality": 0.20, "speed": 0.60, "energy": 0.20},
    "eco":         {"quality": 0.30, "speed": 0.10, "energy": 0.60},
}


def pareto_front(c: pd.DataFrame) -> pd.Series:
    """True pour les modèles non dominés (3 critères normalisés, plus haut = mieux)."""
    vals = c[["quality_n", "speed_n", "energy_n"]].to_numpy()
    flags = []
    for i in range(len(vals)):
        dominated = ((vals >= vals[i]).all(axis=1) & (vals > vals[i]).any(axis=1)).any()
        flags.append(not dominated)
    return pd.Series(flags, index=c.index)


def rank_models(category: str, length: str, weights: dict | str = "balanced"):
    w = PRESETS[weights] if isinstance(weights, str) else weights
    total = sum(w.values())
    w = {k: v / total for k, v in w.items()}   # sécurité : somme = 1

    c, excluded = build_candidates(category, length)
    c["score"] = (w["quality"] * c["quality_n"]
                  + w["speed"] * c["speed_n"]
                  + w["energy"] * c["energy_n"])
    c["on_pareto"] = pareto_front(c)
    c = c.sort_values("score", ascending=False).reset_index(drop=True)
    return c, excluded


def compare_to_baseline(ranked: pd.DataFrame) -> dict:
    """Recommandation (1er du classement) vs baseline (meilleure qualité brute)."""
    top = ranked.iloc[0]
    base = ranked.loc[ranked["quality_raw"].idxmax()]
    saved = base["energy_wh"] - top["energy_wh"]
    return {
        "recommended": top["Model"],
        "baseline": base["Model"],
        "energy_saved_wh": round(float(saved), 2),
        "energy_saved_pct": round(float(saved / base["energy_wh"] * 100), 1),
        "quality_lost": round(float(base["quality_raw"] - top["quality_raw"]), 3),
        "latency_saved_s": round(float(base["latency_s"] - top["latency_s"]), 1),
    }
def recommend(category: str, length: str = "Medium",
              weights: dict | str = "balanced", top_n: int = 5) -> dict:
    """Point d'entrée unique pour Streamlit. Retourne uniquement des types simples."""
    ranked, excluded = rank_models(category, length, weights)
    top = ranked.head(top_n)
    return {
        "category": category,
        "length": length,
        "benchmark_used": CATEGORY_BENCHMARK[category],
        "ranking": [
            {
                "rank": i + 1,
                "model": r["Model"],
                "company": r["Company"],
                "quality": round(float(r["quality_raw"]), 3),
                "latency_s": round(float(r["latency_s"]), 1),
                "energy_wh": round(float(r["energy_wh"]), 3),
                "score": round(float(r["score"]), 3),
                "on_pareto": bool(r["on_pareto"]),
            }
            for i, r in top.iterrows()
        ],
        "vs_baseline": compare_to_baseline(ranked),
        "excluded": [
            {"model": r["Model"], "reason": r["reason"]}
            for _, r in excluded.iterrows()
        ],
        "data_source": "estimé (dataset master_environmental_dataset, dernier snapshot)",
    }
if __name__ == "__main__":
    import json
    out = recommend("code", "Medium", "eco", top_n=3)
    print(json.dumps(out, indent=2, ensure_ascii=False)[:1800])
    print("... exclus :", len(out["excluded"]))