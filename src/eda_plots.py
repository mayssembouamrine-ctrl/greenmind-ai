from pathlib import Path
import pandas as pd
import plotly.express as px

PROC = Path("data/processed")
FIG_DIR = Path("figures")


def load_tables():
    catalog = pd.read_csv(PROC / "models_catalog.csv")
    by_length = pd.read_csv(PROC / "models_by_length.csv")
    return catalog, by_length


def quality_vs_energy(length: str = "Medium"):
    catalog, by_length = load_tables()
    data = by_length[by_length["length"] == length].merge(
        catalog[["Model", "Company", "Artificial Analysis Intelligence Index"]],
        on="Model",
    )
    data = data.dropna(subset=["Artificial Analysis Intelligence Index"])

    fig = px.scatter(
        data,
        x="Mean Combined Energy (Wh)",
        y="Artificial Analysis Intelligence Index",
        color="Company",
        hover_name="Model",
        log_x=True,
        title=f"Qualité vs énergie estimée ({length}) : {len(data)} modèles avec Intelligence Index",
    )
    return fig, data

def latency_vs_length():
    _, by_length = load_tables()
    d = by_length.copy()
    d["Estimated latency (s)"] = (
        d["First AnswerToken (s)"] + d["Query Length"] / d["MedianTokens/s"]
    )
    order = ["Short", "Medium", "Long"]
    d = d[d["length"].isin(order)]
    fig = px.box(
        d, x="length", y="Estimated latency (s)",
        category_orders={"length": order}, points="all", hover_name="Model",
        log_y=True,
        title="Latence estimée (TTFT + tokens ÷ vitesse) selon la longueur de réponse",
    )
    return fig, d


def energy_by_length(models: list[str] | None = None):
    _, by_length = load_tables()
    d = by_length[by_length["length"].isin(["Short", "Medium", "Long"])]
    if models:
        d = d[d["Model"].isin(models)]
    fig = px.box(
        d, x="length", y="Mean Combined Energy (Wh)",
        category_orders={"length": ["Short", "Medium", "Long"]},
        points="all", hover_name="Model", log_y=True,
        title="Énergie estimée par requête selon la longueur de réponse",
    )
    return fig, d
if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)

    fig1, data = quality_vs_energy("Medium")
    fig1.write_html(FIG_DIR / "quality_vs_energy_medium.html")
    print("Modèles tracés :", len(data))

    fig2, d2 = latency_vs_length()
    fig2.write_html(FIG_DIR / "latency_vs_length.html")
    print("\nLatence estimée médiane (s) par longueur :")
    print(d2.groupby("length")["Estimated latency (s)"].median().round(1).to_string())

    fig3, d3 = energy_by_length()
    fig3.write_html(FIG_DIR / "energy_by_length.html")
    print("\nÉnergie médiane (Wh) par longueur :")
    print(d3.groupby("length")["Mean Combined Energy (Wh)"].median().round(2).to_string())

    # Corrélation tokens générés <-> énergie (tous modèles confondus)
    print("\nCorrélation Query Length / énergie :",
          round(d3["Query Length"].corr(d3["Mean Combined Energy (Wh)"]), 2))
        # Écart entre modèles vs écart entre longueurs
    e = d3.pivot_table(index="Model", columns="length",
                       values="Mean Combined Energy (Wh)")
    e = e.dropna()   # modèles ayant les 3 longueurs
    print("\nModèles avec les 3 longueurs :", len(e))
    print("Énergie Short : min =", round(e["Short"].min(), 2),
          "| max =", round(e["Short"].max(), 2),
          "| rapport max/min =", round(e["Short"].max() / e["Short"].min()))
    print("Rapport Long/Short par modèle (médiane) :",
          round((e["Long"] / e["Short"]).median(), 2))
    print("\nTop 5 énergie (Medium) :")
    print(e["Medium"].sort_values(ascending=False).head(5).round(1).to_string())