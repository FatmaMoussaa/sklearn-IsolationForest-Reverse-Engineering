"""Liste des classes, méthodes et attributs de l'Isolation Forest de scikit-learn.

    python liste_methodes_sklearn.py        ->  resultats/LISTE_DES_METHODES_SKLEARN.md

Les signatures sont lues par introspection (module inspect), donc elles correspondent à la version de
scikit-learn installée. Les rôles sont écrits en français.
"""
import inspect
import os

import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.tree import ExtraTreeRegressor
from sklearn.tree._tree import Tree

ICI = os.path.dirname(os.path.abspath(__file__))

ROLES_IF = {
    "__init__": "Constructeur : enregistre les hyperparamètres (aucun calcul).",
    "fit": "Entraîne la forêt : tire n_estimators sous-échantillons de max_samples points et construit un arbre d'isolation sur chacun. Calcule offset_. Le paramètre y est ignoré (non supervisé).",
    "predict": "Renvoie -1 pour une anomalie et +1 pour un point normal (compare le score à offset_).",
    "decision_function": "Score décalé par le seuil : score_samples(X) - offset_. Négatif = anomalie.",
    "score_samples": "Renvoie l'OPPOSÉ du score s(x) de l'article : plus la valeur est basse, plus le point est anormal.",
    "fit_predict": "Raccourci fit(X) puis predict(X) sur les mêmes données (hérité de OutlierMixin).",
    "get_params": "Renvoie les hyperparamètres sous forme de dictionnaire (hérité de BaseEstimator).",
    "set_params": "Modifie des hyperparamètres (hérité de BaseEstimator).",
}
ROLES_ARBRE = {
    "fit": "Construit l'arbre sur un sous-échantillon (ici avec splitter='random').",
    "predict": "Renvoie la valeur stockée dans la feuille atteinte par chaque point.",
    "apply": "Renvoie l'indice de la feuille atteinte par chaque point.",
    "decision_path": "Renvoie la matrice creuse des nœuds traversés par chaque point (sert à mesurer la profondeur).",
    "get_depth": "Hauteur de l'arbre.",
    "get_n_leaves": "Nombre de feuilles de l'arbre.",
}
ROLES_TREE = {
    "apply": "Indice de la feuille atteinte, calculé en Cython.",
    "decision_path": "Nœuds traversés, calculé en Cython.",
    "predict": "Valeur de la feuille atteinte, calculée en Cython.",
    "compute_node_depths": "Tableau de la profondeur de chaque nœud.",
}
ATTRIBUTS_IF = [
    ("estimators_", "list[ExtraTreeRegressor]", "La forêt : la liste des n_estimators arbres entraînés."),
    ("estimators_samples_", "list[ndarray]", "Pour chaque arbre, les indices des lignes de X de son sous-échantillon."),
    ("estimators_features_", "list[ndarray]", "Pour chaque arbre, les indices des attributs utilisés."),
    ("max_samples_", "int", "Taille réelle du sous-échantillon (psi). Avec 'auto' : min(256, n)."),
    ("offset_", "float", "Seuil de décision : -0,5 si contamination='auto', sinon le quantile des scores d'entraînement."),
    ("n_features_in_", "int", "Nombre d'attributs vus pendant fit."),
    ("estimator_", "ExtraTreeRegressor", "Modèle de base (arbre) cloné pour construire chaque arbre de la forêt."),
]
ATTRIBUTS_TREE = [
    ("node_count", "int", "Nombre total de nœuds (internes + feuilles)."),
    ("max_depth", "int", "Profondeur maximale réelle de l'arbre."),
    ("children_left / children_right", "ndarray[int64]", "Indices des deux enfants de chaque nœud ; -1 pour une feuille."),
    ("feature", "ndarray[int64]", "Attribut testé dans chaque nœud (-2 pour une feuille)."),
    ("threshold", "ndarray[float64]", "Seuil de coupure de chaque nœud : x[feature] <= threshold va à gauche."),
    ("n_node_samples", "ndarray[int64]", "Nombre de points d'entraînement qui passent par le nœud (taille de la feuille pour c(n))."),
    ("value / impurity", "ndarray[float64]", "Valeur et impureté stockées par nœud (non utilisées par le score d'Isolation Forest)."),
]


def signature(obj, nom):
    try:
        return nom + str(inspect.signature(obj))
    except (TypeError, ValueError):               # méthodes Cython sans signature lisible
        return nom + "(...)"


def lignes_methodes(classe, roles):
    out = []
    for nom, role in roles.items():
        obj = getattr(classe, nom)
        origine = obj.__qualname__.split(".")[0] if hasattr(obj, "__qualname__") else classe.__name__
        out.append(f"| `{signature(obj, nom)}` | {origine} | {role} |")
    return out


def autres_publiques(classe, connus):
    return sorted(n for n in dir(classe)
                  if not n.startswith("_") and callable(getattr(classe, n)) and n not in connus)


def main():
    md = [f"# Liste des méthodes : Isolation Forest de scikit-learn {sklearn.__version__}", "",
          "Générée par introspection (`liste_methodes_sklearn.py`). Colonne « Définie dans » : la classe qui contient le code de la méthode.", ""]

    md += ["## 1. `sklearn.ensemble.IsolationForest`", "",
           "Constructeur : `IsolationForest" + str(inspect.signature(IsolationForest.__init__)).replace("(self, ", "(") + "`", "",
           "| Méthode | Définie dans | Rôle |", "|---|---|---|"]
    md += lignes_methodes(IsolationForest, {k: v for k, v in ROLES_IF.items() if k != "__init__"})
    md += ["", "Autres méthodes publiques héritées (API technique de scikit-learn) : " +
           ", ".join(f"`{n}`" for n in autres_publiques(IsolationForest, ROLES_IF)) + ".", "",
           "### Attributs appris par `fit` (suffixe `_`)", "", "| Attribut | Type | Rôle |", "|---|---|---|"]
    md += [f"| `{a}` | `{t}` | {r} |" for a, t, r in ATTRIBUTS_IF]

    md += ["", "## 2. `sklearn.tree.ExtraTreeRegressor` (l'arbre d'isolation)", "",
           "Chaque élément de `estimators_` est un `ExtraTreeRegressor` réglé avec `splitter='random'`, `max_features=1` et "
           "`max_depth = ceil(log2(psi))` : à chaque nœud, un attribut tiré au hasard et un seuil tiré au hasard, comme dans l'article.", "",
           "| Méthode | Définie dans | Rôle |", "|---|---|---|"]
    md += lignes_methodes(ExtraTreeRegressor, ROLES_ARBRE)

    md += ["", "## 3. `sklearn.tree._tree.Tree` (la structure de données de l'arbre, écrite en Cython)", "",
           "Objet accessible par `arbre.tree_`. Il stocke l'arbre dans des tableaux numpy parallèles.", "",
           "| Attribut | Type | Rôle |", "|---|---|---|"]
    md += [f"| `{a}` | `{t}` | {r} |" for a, t, r in ATTRIBUTS_TREE]
    md += ["", "| Méthode | Définie dans | Rôle |", "|---|---|---|"]
    md += lignes_methodes(Tree, ROLES_TREE)

    sortie = os.path.join(ICI, "resultats", "LISTE_DES_METHODES_SKLEARN.md")
    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    with open(sortie, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("écrit :", os.path.relpath(sortie, ICI))


if __name__ == "__main__":
    main()
