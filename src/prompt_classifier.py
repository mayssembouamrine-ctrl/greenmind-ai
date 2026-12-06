import re

KEYWORDS = {
    "code": [
        "code", "python", "javascript", "java", "function", "fonction",
        "script", "bug", "debug", "algorithm", "algorithme", "sql",
        "class", "classe", "programme", "implémente", "implement", "regex",
    ],
    "summary": [
        "résume", "résumer", "résumé", "resume", "summarize", "summary",
        "synthèse", "synthétise", "tl;dr", "en quelques lignes", "condense",
        "texte suivant",
    ],
    "reasoning": [
        "pourquoi", "démontre", "prouve", "raisonne", "logique", "déduis",
        "calcule", "calculer", "combien", "problème", "énigme", "why",
        "prove", "step by step", "étape par étape", "puzzle", "riddle",
    ],
    "technical": [
        "explique", "expliquer", "explain", "fonctionne", "how does",
        "comment fonctionne", "différence entre", "difference between",
        "architecture", "protocole", "protocol", "réseau", "network",
        "base de données", "database", "machine learning", "api",
    ],
}

DEFAULT_CATEGORY = "general"
SHORT_WORD_MAX = 8 
# mots de 8 lettres ou moins : fin de mot exigée
# En cas d'égalité : la catégorie la plus à gauche l'emporte
TIE_PRIORITY = ["summary", "code", "reasoning", "technical", "general"]

def _matches(word: str, text: str) -> bool:
    """Vrai si le mot-clé apparaît dans le texte.
    Début de mot toujours exigé ; fin de mot exigée pour les mots courts."""
    end = r"\b" if len(word) <= SHORT_WORD_MAX else ""
    return re.search(r"\b" + re.escape(word) + end, text) is not None


def classify_prompt(prompt: str) -> dict:
    """Classe un prompt par mots-clés. Retourne la catégorie et un indice de confiance."""
    text = prompt.lower()
    scores = {
        cat: sum(1 for w in words if _matches(w, text))
        for cat, words in KEYWORDS.items()
    }

    total = sum(scores.values())
    if total == 0:
        return {"category": DEFAULT_CATEGORY, "confidence": 0.0, "matches": {}}

    best = max(scores, key=lambda c: (scores[c], -TIE_PRIORITY.index(c)))
    return {
        "category": best,
        "confidence": round(scores[best] / total, 2),
        "matches": {k: v for k, v in scores.items() if v > 0},
    }


if __name__ == "__main__":
    tests = [
        "Écris une fonction Python qui trie une liste",
        "Résume le texte suivant en 3 lignes",
        "Pourquoi le ciel est-il bleu ?",
        "Explique comment fonctionne une base de données",
        "Quelle est la capitale de la Tunisie ?",
    ]
    for t in tests:
        print(t, "->", classify_prompt(t))