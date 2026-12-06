import re

WEIGHTS = {"relevance": 0.25, "accuracy": 0.35, "clarity": 0.20, "instructions": 0.20}
CRITERIA = list(WEIGHTS)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"[.!?]+\s", text.strip()) if s]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


def rule_scores(prompt: str, response: str | None, category: str = "general") -> dict:
    """Notes /10 calculables par règles. None si le critère n'est pas évaluable."""
    if not response or not response.strip():
        return {"relevance": 0.0, "accuracy": None, "clarity": 0.0, "instructions": 0.0}

    # Instructions : 10 de base, pénalités vérifiables
    instr = 10.0
    m = re.search(r"(\d+)\s+(phrases?|sentences?|lignes?|lines?)", prompt.lower())
    if m:
        wanted = int(m.group(1))
        got = len(_sentences(response)) if m.group(2).startswith(("phrase", "sentence")) \
            else len([l for l in response.splitlines() if l.strip()])
        if got > wanted:
            instr -= min(6.0, 2.0 * (got - wanted))
    if category == "code" and "```" not in response and "def " not in response \
            and "SELECT" not in response.upper():
        instr -= 3.0

    # Clarté : phrases ni trop longues ni trop courtes
    sents = _sentences(response)
    avg = sum(len(s.split()) for s in sents) / max(len(sents), 1)
    clarity = 10.0 if 5 <= avg <= 25 else 7.0 if 3 <= avg <= 35 else 4.0

    # Pertinence : part des mots du prompt repris dans la réponse (indicateur grossier)
    pw = _words(prompt)
    overlap = len(pw & _words(response)) / len(pw) if pw else 0.0
    relevance = round(min(10.0, 4.0 + overlap * 12), 1)

    return {"relevance": relevance, "accuracy": None,
            "clarity": clarity, "instructions": max(0.0, instr)}


def global_score(notes: dict, weights: dict = WEIGHTS) -> dict:
    """Score /100 sur les critères disponibles (poids renormalisés). Indique ce qui manque."""
    avail = {k: v for k, v in notes.items() if v is not None}
    missing = [k for k in CRITERIA if notes.get(k) is None]
    if not avail:
        return {"score_100": None, "missing": missing}
    wsum = sum(weights[k] for k in avail)
    score = sum(weights[k] * v for k, v in avail.items()) / wsum * 10
    return {"score_100": round(score, 1), "missing": missing}


def evaluate_response(prompt: str, response: str | None, category: str = "general") -> dict:
    notes = rule_scores(prompt, response, category)
    out = global_score(notes)
    return {"notes": notes, **out, "method": "règles (exactitude non évaluée)"}


if __name__ == "__main__":
    p = "Résume en 2 phrases : la ville a lancé des vélos en libre-service."
    good = "La ville a lancé des vélos en libre-service. Les usagers apprécient le faible coût."
    long = "Voici un long texte. Il a une phrase. Puis une autre. Puis encore une. Et une dernière."
    for name, r in [("bonne", good), ("trop longue", long), ("vide", "")]:
        print(name, "->", evaluate_response(p, r, "summary"))
    print("Exemple /100 :", global_score({"relevance": 8, "accuracy": 6, "clarity": 9, "instructions": 7}))