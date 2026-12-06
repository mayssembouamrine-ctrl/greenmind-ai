from pathlib import Path
import pandas as pd

PROC = Path("data/processed")
SOURCE_LABEL = "estimé (dataset master_environmental_dataset, dernier snapshot)"


def load_by_length() -> pd.DataFrame:
    return pd.read_csv(PROC / "models_by_length.csv")


def get_green_metrics(model: str, length: str, by_length: pd.DataFrame | None = None) -> dict | None:
    """Métriques vertes d'un modèle pour une longueur. None si absente (rien d'inventé)."""
    d = by_length if by_length is not None else load_by_length()
    row = d[(d["Model"] == model) & (d["length"] == length)]
    if row.empty:
        return None
    r = row.iloc[0]
    tokens = float(r["Query Length"])
    energy = float(r["Mean Combined Energy (Wh)"])
    return {
        "model": model,
        "length": length,
        "output_tokens": tokens,
        "energy_wh": energy,
        "energy_std_wh": float(r["Std Combined Energy (Wh)"]),
        "carbon_gco2e": float(r["Mean Combined Carbon (gCO2e)"]),
        "water_ml": float(r["Mean Combined Water (Site & Source, mL)"]),
        "energy_per_token_mwh": energy / tokens * 1000,
        "source": SOURCE_LABEL,
    }


def savings_vs_baseline(model: str, baseline: str, length: str,
                        by_length: pd.DataFrame | None = None) -> dict | None:
    """Économie du modèle choisi par rapport à la baseline (estimation)."""
    a = get_green_metrics(model, length, by_length)
    b = get_green_metrics(baseline, length, by_length)
    if a is None or b is None:
        return None
    saved = b["energy_wh"] - a["energy_wh"]
    return {
        "model": model,
        "baseline": baseline,
        "length": length,
        "energy_saved_wh": saved,
        "energy_saved_pct": saved / b["energy_wh"] * 100,
        "carbon_saved_gco2e": b["carbon_gco2e"] - a["carbon_gco2e"],
        "source": SOURCE_LABEL,
    }


def input_tokens_saved(original_tokens: int, optimized_tokens: int) -> dict:
    """Tokens d'entrée économisés (comptés par l'API : données réelles, sans conversion en Wh)."""
    saved = original_tokens - optimized_tokens
    pct = saved / original_tokens * 100 if original_tokens else 0.0
    return {"input_tokens_saved": saved, "input_tokens_saved_pct": round(pct, 1)}


if __name__ == "__main__":
    print(get_green_metrics("Llama 3.1 8B", "Medium"))
    print()
    print(savings_vs_baseline("Llama 4 Maverick", "GPT-5 (high)", "Medium"))
    print()
    print(input_tokens_saved(120, 85))
    print()
    print("Modèle absent :", get_green_metrics("Grok 4", "Long"))