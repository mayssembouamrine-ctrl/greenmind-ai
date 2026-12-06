import json
import re

WEIGHTS = {"relevance": 0.25, "accuracy": 0.35, "clarity": 0.20, "instructions": 0.20}
CRITERIA = list(WEIGHTS)


# ---------------------------------------------------------------------------
# Partie 1 : règles (automatique, sans API)
# ---------------------------------------------------------------------------

def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"[.!?]+\s", text.strip()) if s]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


def rule_scores(prompt: str, response: str | None, category: str = "general") -> dict:
    """Notes /10 calculables par règles. None si le critère n'est pas évaluable."""
    if not response or not response.strip():
        return {
            "relevance": 0.0,
            "accuracy": None,
            "clarity": 0.0,
            "instructions": 0.0,
        }

    # Instructions : 10 de base, pénalités vérifiables
    instr = 10.0
    m = re.search(r"(\d+)\s+(phrases?|sentences?|lignes?|lines?)", prompt.lower())
    if m:
        wanted = int(m.group(1))
        if m.group(2).startswith(("phrase", "sentence")):
            got = len(_sentences(response))
        else:
            got = len([ln for ln in response.splitlines() if ln.strip()])
        if got > wanted:
            instr -= min(6.0, 2.0 * (got - wanted))

    if (
        category == "code"
        and "```" not in response
        and "def " not in response
        and "SELECT" not in response.upper()
    ):
        instr -= 3.0

    # Clarté : phrases ni trop longues ni trop courtes (seuils arbitraires)
    sents = _sentences(response)
    avg = sum(len(s.split()) for s in sents) / max(len(sents), 1)
    if 5 <= avg <= 25:
        clarity = 10.0
    elif 3 <= avg <= 35:
        clarity = 7.0
    else:
        clarity = 4.0

    # Pertinence : part des mots du prompt repris dans la réponse (indicateur grossier)
    pw = _words(prompt)
    overlap = len(pw & _words(response)) / len(pw) if pw else 0.0
    relevance = round(min(10.0, 4.0 + overlap * 12), 1)

    return {
        "relevance": relevance,
        "accuracy": None,
        "clarity": clarity,
        "instructions": max(0.0, instr),
    }


def global_score(notes: dict, weights: dict = WEIGHTS) -> dict:
    """Score /100 sur les critères disponibles (poids renormalisés)."""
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


# ---------------------------------------------------------------------------
# Partie 2 : LLM-as-a-Judge
# ---------------------------------------------------------------------------

JUDGE_TEMPLATE = """Tu es un évaluateur strict. Note la RÉPONSE à la QUESTION.
Donne 4 notes entières de 0 à 10 :
- relevance : la réponse traite-t-elle la question posée ?
- accuracy : les faits et le raisonnement sont-ils corrects ?
- clarity : la réponse est-elle claire et bien structurée ?
- instructions : les consignes explicites de la question sont-elles respectées ?
Réponds UNIQUEMENT par un JSON : {{"relevance": n, "accuracy": n, "clarity": n, "instructions": n}}

QUESTION :
{prompt}

RÉPONSE :
{response}
"""


def parse_judge_output(text: str) -> dict | None:
    """Extrait le JSON du juge. None si illisible ou hors plage (rien d'inventé)."""
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        notes = {k: float(data[k]) for k in CRITERIA}
    except (ValueError, KeyError, TypeError):
        return None
    if any(not 0 <= v <= 10 for v in notes.values()):
        return None
    return notes


def judge_scores(prompt: str, response: str, call_judge) -> dict | None:
    """call_judge(texte) -> str : fonction fournie par llm_client (coéquipier A)."""
    out = call_judge(JUDGE_TEMPLATE.format(prompt=prompt, response=response))
    return parse_judge_output(out)


def evaluate_full(prompt: str, response: str | None, category: str = "general",
                  call_judge=None) -> dict:
    """Règles + juge. Si le juge échoue ou est absent, on retombe sur les règles seules."""
    rules = rule_scores(prompt, response, category)
    judge = None
    if call_judge and response:
        judge = judge_scores(prompt, response, call_judge)

    if judge is None:
        return {
            **global_score(rules),
            "notes": rules,
            "method": "règles seules (exactitude non évaluée)",
        }

    # Juge pour relevance/accuracy ; règles (vérifiables) pour clarity/instructions
    notes = {
        "relevance": judge["relevance"],
        "accuracy": judge["accuracy"],
        "clarity": rules["clarity"],
        "instructions": rules["instructions"],
    }
    return {
        **global_score(notes),
        "notes": notes,
        "judge_raw": judge,
        "method": "règles + LLM-as-a-Judge (estimation)",
    }


# ---------------------------------------------------------------------------
# Test sans API (faux juges)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = "Résume en 2 phrases : la ville a lancé des vélos en libre-service."
    r = "La ville a lancé des vélos en libre-service. Les usagers apprécient le faible coût."

    fake_ok = lambda t: '{"relevance": 9, "accuracy": 8, "clarity": 9, "instructions": 10}'
    fake_bad = lambda t: "Je ne peux pas noter."

    print("Règles    ->", evaluate_response(p, r, "summary"))
    print("Juge OK   ->", evaluate_full(p, r, "summary", fake_ok))
    print("Juge KO   ->", evaluate_full(p, r, "summary", fake_bad))
    print("Sans juge ->", evaluate_full(p, r, "summary"))
    print(
        "Exemple /100 :",
        global_score({"relevance": 8, "accuracy": 6, "clarity": 9, "instructions": 7}),
    )