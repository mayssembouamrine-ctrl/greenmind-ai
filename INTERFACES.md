# Interfaces entre modules : GreenMind AI

Règle : les modules échangent des `dict`, `list` et types simples (str, int, float, bool). Jamais de DataFrame ni d'objet complexe.

## 1. Prompt Optimizer (coéquipier B) : `src/prompt_optimizer.py`

    optimize_prompt(prompt: str) -> dict

Retour :

    {
      "original": str,
      "optimized": str,
      "original_tokens": int,
      "optimized_tokens": int
    }

Les tokens sont comptés par le module (même méthode pour les deux textes).

## 2. LLM Client (coéquipier A) : `src/llm_client.py`

    call_models(prompt: str, models: list[str]) -> list[dict]

Un dict par modèle :

    {
      "model": str,            # nom EXACT du catalogue (colonne Model)
      "api_id": str,           # identifiant OpenRouter
      "response": str | None,
      "latency_s": float | None,       # MESURÉ
      "input_tokens": int | None,      # MESURÉ (renvoyé par l'API)
      "output_tokens": int | None,     # MESURÉ
      "error": str | None
    }

En cas d'échec : `response = None` et `error` renseigné. Ne jamais inventer de valeur.

## 3. Classification du prompt (moi) : `src/prompt_classifier.py`

    classify_prompt(prompt: str) -> dict
    {"category": "general|reasoning|summary|code|technical", "confidence": float}

## 4. Recommandation (moi) : `src/recommender.py`

    recommend(category: str, length: str = "Medium",
              weights: dict | str = "balanced", top_n: int = 5) -> dict

- `category` : `general`, `reasoning`, `summary`, `code`, `technical`
- `length` : `Short` (300 tokens), `Medium` (1000), `Long` (1500)
- `weights` : `"balanced"`, `"quality"`, `"speed"`, `"eco"` ou `{"quality": .., "speed": .., "energy": ..}`

Retour : `category`, `length`, `benchmark_used`, `ranking` (liste de dicts : rank, model, company, quality, latency_s, energy_wh, score, on_pareto), `vs_baseline`, `excluded` (liste de {model, reason}), `data_source`.

## 5. Streamlit (coéquipier C)

À afficher obligatoirement :
- les valeurs `energy_wh`, `latency_s` du recommandeur avec l'étiquette **« estimé »** (champ `data_source`) ;
- les valeurs de `llm_client` avec l'étiquette **« mesuré »** ;
- la liste `excluded` avec les raisons ;
- `vs_baseline` : énergie économisée ET qualité perdue.

`latency_saved_s` négatif = la recommandation est plus lente que la baseline.

## Mesuré vs estimé

| Donnée | Source | Nature |
|---|---|---|
| Latence, tokens d'une réponse OpenRouter | llm_client | Mesuré |
| Énergie, carbone, eau | dataset du hackathon | Estimé |
| Qualité (benchmarks) | dataset du hackathon | Publiée par le dataset |

## Données

`master_environmental_dataset.csv` (non versionné) va dans `data/raw/`. Générer les tables : `python -m src.catalog`.
Retour : {"category": str, "confidence": float, "matches": dict}
Si confidence == 0.0 : aucune règle n'a correspondu, proposer à l'utilisateur de choisir la catégorie.