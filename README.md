# GreenMind AI

Outil d'aide à la décision pour choisir le LLM le plus adapté à une demande, en tenant compte de **la qualité, de la rapidité et de l'impact environnemental estimé**.

Projet réalisé pour le hackathon **MindShift 3.0** (GDSC ENET'Com, 5-6 décembre 2026), thème « Towards sustainable intelligence ».

## Problème

Les LLM diffèrent fortement par leurs capacités, leur vitesse et leur empreinte. Un utilisateur choisit souvent le modèle le plus puissant par défaut, sans voir ce que ce choix coûte en énergie. GreenMind AI montre le compromis et recommande un modèle selon les priorités de l'utilisateur.

## Résultats clés (sur le dataset du hackathon)

- **Le choix du modèle pèse beaucoup plus que la longueur de réponse.** Pour une réponse courte, l'énergie estimée varie de 0,08 à 20,14 Wh selon le modèle (rapport ~240). Pour un même modèle, passer de Short à Long multiplie l'énergie par ~3 (médiane : 2,94). Ordres de grandeur, pas mesures précises.
- **Exemple de recommandation** (catégorie `code`, réponse `Medium`, profil `eco`) : par rapport à la baseline « meilleur modèle en qualité brute », la recommandation estimée économise 46,8 % d'énergie pour 0,06 point de qualité en moins sur LiveCodeBench (0,86 → 0,80). La latence est ici légèrement plus élevée (+1,7 s).
- **Classifieur de prompts à règles** : 80 % sur 25 prompts utilisés pour régler les règles, **60 % sur 10 prompts neufs** (baseline « toujours general » : 20 %). Échantillon petit, résultat indicatif.

## Estimé vs mesuré

| Donnée | Source | Nature |
|---|---|---|
| Énergie, carbone, eau par requête | `master_environmental_dataset.csv` | **Estimation modélisée** |
| Scores de qualité (benchmarks) | `master_environmental_dataset.csv` | Publiés par le dataset |
| Latence estimée | TTFT + tokens ÷ tokens/s (dataset) | **Calculée** |
| Latence, tokens d'une réponse en direct | Appels API (module `llm_client`) | **Mesurés** |

Aucun coefficient énergétique n'est inventé. Les tokens d'entrée économisés par le Prompt Optimizer sont comptés, mais **non convertis en Wh** : le dataset ne fournit pas de coefficient pour l'entrée.

## Fonctionnement

1. L'utilisateur saisit un prompt.
2. Le **Prompt Optimizer** le raccourcit.
3. Le **classifieur** détermine la catégorie (`general`, `reasoning`, `summary`, `code`, `technical`).
4. Le **recommandeur** classe les modèles (score pondéré + frontière de Pareto) et compare à la baseline.
5. Les modèles sont appelés via l'API, les réponses sont **évaluées** (règles + LLM-as-a-Judge).

## Méthodes

- **Recommandation** : algorithme classique, sans ML. Chaque catégorie est associée à un benchmark du dataset (code → LiveCodeBench, raisonnement → GPQA Diamond, résumé → AA-LCR, technique → AA-Omniscience Accuracy, général → Intelligence Index). Normalisation min-max, score pondéré, frontière de Pareto.
- **Classification des prompts** : règles à mots-clés. Un essai TF-IDF + régression logistique n'a pas été fait (25 exemples jugés insuffisants).
- **Évaluation des réponses** : 4 critères notés sur 10 (pertinence, exactitude, clarté, respect des instructions), score global sur 100 par moyenne pondérée. Les règles ne notent que ce qui est vérifiable ; l'exactitude demande un juge LLM. Sans juge, le score est **partiel** et indiqué comme tel.

## Limites connues

- Les valeurs d'énergie, carbone et eau sont des estimations du dataset, pas des mesures.
- Le dernier snapshot (18 nov. 2026) contient 61 modèles ; 12 n'ont pas d'Intelligence Index, et 10 n'ont pas toutes les longueurs. Ils sont exclus des classements concernés, avec la raison affichée.
- La catégorie de longueur `Extra Long` n'existe que du 13 avril au 7 juillet 2026 : elle n'est pas utilisée.
- La normalisation min-max est sensible aux valeurs extrêmes (un modèle très énergivore tasse les autres).
- Le classement dépend des poids choisis : les scores des premiers modèles sont souvent proches.
- LLM-as-a-Judge : biais de longueur, auto-préférence, variabilité entre appels, erreurs factuelles non détectées. Ses notes sont des estimations.
- Le classifieur à règles ne généralise pas aux formulations absentes de ses listes de mots-clés ; si `confidence == 0`, l'interface doit demander la catégorie.

## Installation

```bash
git clone https://github.com/mayssembouamrine-ctrl/greenmind-ai.git
cd greenmind-ai
python -m venv .venv
.venv\Scripts\activate          # Windows ; Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

**Données** : le fichier `master_environmental_dataset.csv` (fourni par le hackathon, ~75 Mo) n'est pas versionné. Placez-le dans `data/raw/`.

## Utilisation

Depuis la racine du dépôt :

```bash
python -m src.data_loader       # charge, répare et valide le CSV
python -m src.catalog           # génère data/processed/models_catalog.csv et models_by_length.csv
python -m src.eda_plots         # graphiques Plotly dans figures/
python -m src.green_metrics     # exemple de métriques et d'économies
python -m src.recommender       # exemple de recommandation (JSON)
python -m src.prompt_classifier # exemples de classification
python -m src.eval_classifier   # précision sur le benchmark ; ajouter « holdout » pour les prompts neufs
python -m src.evaluator         # test de l'évaluateur (faux juges, sans API)
```

Exemple en Python :

```python
from src.recommender import recommend
out = recommend("code", "Medium", "eco", top_n=3)
```

Interface lancée par : `streamlit run app/streamlit_app.py` *(à confirmer avec l'équipe)*.

## Structure

```
greenmind-ai/
├── data/
│   ├── raw/          # CSV du hackathon (non versionné)
│   ├── processed/    # tables générées (non versionnées)
│   └── benchmark/    # prompts du benchmark et du holdout
├── src/
│   ├── data_loader.py        # chargement, réparation, dédoublonnage
│   ├── catalog.py            # catalogue des modèles
│   ├── eda_plots.py          # analyse exploratoire
│   ├── green_metrics.py      # énergie, carbone, eau, économies
│   ├── recommender.py        # score pondéré, Pareto, baseline
│   ├── prompt_classifier.py  # classification par règles
│   ├── eval_classifier.py    # mesure de précision
│   ├── evaluator.py          # notes /10 et score /100
│   ├── llm_client.py         # appels API (module d'un coéquipier)
│   └── prompt_optimizer.py   # optimisation (module d'un coéquipier)
├── app/streamlit_app.py      # interface (module d'un coéquipier)
├── INTERFACES.md             # formats d'échange entre modules
├── requirements.txt
└── LICENSE
```

## Traitement des données

- En-tête et 11 lignes du CSV entourés de guillemets parasites : réparés en mémoire (le fichier brut n'est jamais modifié).
- Dates lues au format mois/jour/année.
- 465 lignes retirées sur la clé `(SnapshotDate, Model, length, ContextWindow)`, en gardant la dernière du fichier. Un conflit (DeepSeek V3, Short) existe dans le dernier snapshot.
- Pourcentages convertis en fractions ; `--` traité comme valeur manquante.

## Déclaration des données

- **Dataset du hackathon** : `master_environmental_dataset.csv`, estimations modélisées fournies par les organisateurs.
- **Prompts du benchmark** : 25 prompts (5 par catégorie) et 10 prompts de validation, rédigés par l'équipe. Ce sont des prompts d'évaluation, pas des données d'usage réel.
- **Données externes** : aucune dans l'analyse. Les réponses des modèles obtenues via l'API sont générées à l'exécution.

## Équipe

À compléter : noms et rôles (Data Science et recommandation ; API LLM ; Prompt Optimizer ; Interface Streamlit).

## Licence

MIT, voir `LICENSE`.