"""Reverse engineering : comment scikit-learn code une Isolation Forest en mémoire.

    python reverse_engineering_sklearn.py

On ouvre le modèle entraîné et on observe, avec des mesures réelles :
  1. la hiérarchie des classes (diagramme de classes en texte)
  2. la forêt : une simple liste Python d'arbres
  3. un arbre : l'objet Tree (écrit en Cython) et ses tableaux numpy parallèles
  4. un nœud : une ligne de 64 octets dans un tableau structuré numpy
  5. le sous-échantillon : un tableau d'indices, pas une copie des données
  6. le calcul du score refait « à la main » depuis ces tableaux, comparé à scikit-learn
Les tailles en octets et le nombre de nœuds peuvent varier selon les versions de Python, numpy et scikit-learn.
"""
import os
import sys

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest

from isolation_forest_sklearn import charger, GRAINE


def titre(texte):
    print("\n" + "=" * 78 + f"\n{texte}\n" + "=" * 78)


def c_facteur(n):
    """Facteur de normalisation c(n) de l'article (même formule que scikit-learn)."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    m = n > 2
    out[m] = 2.0 * (np.log(n[m] - 1.0) + np.euler_gamma) - 2.0 * (n[m] - 1.0) / n[m]
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):          # évite les erreurs d'accents quand la sortie est redirigée (Windows)
        sys.stdout.reconfigure(encoding="utf-8")
    X = charger("iris")
    modele = IsolationForest(n_estimators=100, max_samples=150, random_state=GRAINE).fit(X)

    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")

    titre("1. Hiérarchie des classes")
    print("IsolationForest  :", " -> ".join(c.__name__ for c in type(modele).__mro__[:5]))
    arbre0 = modele.estimators_[0]
    print("ExtraTreeRegressor:", " -> ".join(c.__name__ for c in type(arbre0).__mro__[:5]))
    print("arbre0.tree_      :", type(arbre0.tree_).__module__ + "." + type(arbre0.tree_).__name__,
          "(classe compilée en Cython, pas du Python pur)")

    titre("2. La forêt : une liste Python d'arbres")
    print("type(estimators_)        :", type(modele.estimators_).__name__)
    print("len(estimators_)         :", len(modele.estimators_))
    print("type(estimators_[0])     :", type(modele.estimators_[0]).__name__)
    print("sys.getsizeof(liste)     :", sys.getsizeof(modele.estimators_), "octets (100 références de 8 octets + en-tête)")
    p = arbre0.get_params()
    print("réglage de chaque arbre  : splitter =", p["splitter"], "| max_features =", p["max_features"],
          "| max_depth =", p["max_depth"])
    print("  -> splitter='random' + max_features=1 : un attribut tiré au hasard, un seuil tiré au hasard")
    print("  -> max_depth = ceil(log2(psi)) = ceil(log2(150)) =", int(np.ceil(np.log2(150))))

    titre("3. Un arbre : l'objet Tree et ses tableaux numpy parallèles")
    t = arbre0.tree_
    print("node_count (nœuds au total) :", t.node_count)
    n_feuilles = int((t.children_left == -1).sum())
    print("feuilles                    :", n_feuilles, "| nœuds internes :", t.node_count - n_feuilles)
    print("max_depth                   :", t.max_depth)
    print(f"\n{'tableau':<16}{'dtype':<10}{'forme':<12}  contenu des 6 premiers éléments")
    for nom in ("children_left", "children_right", "feature", "threshold", "n_node_samples"):
        a = getattr(t, nom)
        print(f"{nom:<16}{str(a.dtype):<10}{str(a.shape):<12}  {np.round(a[:6], 3)}")
    print("\nConvention : children_left[i] == -1 signifie que le nœud i est une FEUILLE (feature[i] vaut alors -2).")
    print("Le nœud 0 est la racine. La numérotation suit le parcours en profondeur d'abord.")

    titre("4. Un nœud : une ligne de 64 octets d'un tableau structuré")
    nodes = t.__getstate__()["nodes"]
    print("dtype d'un nœud :")
    for nom in nodes.dtype.names:
        dt, off = nodes.dtype.fields[nom][0], nodes.dtype.fields[nom][1]
        print(f"   {nom:<24}{str(dt):<6} décalage {off:>2} octets")
    print("taille d'un nœud       :", nodes.itemsize, "octets")
    print("taille de tous les nœuds:", nodes.nbytes, "octets =", t.node_count, "x", nodes.itemsize)
    print("les tableaux children_left, feature, threshold... sont des VUES de ce tampon unique :")
    for nom in ("children_left", "children_right", "feature", "threshold", "n_node_samples"):
        print(f"   np.shares_memory(nodes, t.{nom}) ->", bool(np.shares_memory(nodes, getattr(t, nom))))
    print("racine : feature =", int(t.feature[0]), "| seuil =", round(float(t.threshold[0]), 3),
          "| gauche =", int(t.children_left[0]), "| droite =", int(t.children_right[0]),
          "| points =", int(t.n_node_samples[0]))
    print("Aucun point de données n'est stocké dans l'arbre : seulement (attribut, seuil) et des entiers.")

    titre("5. Le sous-échantillon : un tableau d'indices")
    ech = modele.estimators_samples_[0]
    print("type(estimators_samples_)   :", type(modele.estimators_samples_).__name__, "de", len(modele.estimators_samples_), "tableaux")
    print("estimators_samples_[0]      :", type(ech).__name__, ech.dtype, "forme", ech.shape, "(indices de lignes de X)")
    print("estimators_features_[0]     :", modele.estimators_features_[0], "(indices des attributs utilisés)")
    print("max_samples_                :", modele.max_samples_)
    print("offset_                     :", modele.offset_, "(seuil de decision)")

    titre("6. Le score refait à la main avec les tableaux, comparé à scikit-learn")
    n, psi = X.shape[0], modele.max_samples_
    profondeur = np.zeros(n)
    for est in modele.estimators_:
        tr = est.tree_
        for i in range(n):
            noeud, h = 0, 0
            while tr.children_left[noeud] != -1:          # tant qu'on n'est pas sur une feuille
                if X[i, tr.feature[noeud]] <= tr.threshold[noeud]:
                    noeud = tr.children_left[noeud]
                else:
                    noeud = tr.children_right[noeud]
                h += 1
            profondeur[i] += h + c_facteur(tr.n_node_samples[noeud])   # h(x) = profondeur + c(taille de la feuille)
    e_h = profondeur / len(modele.estimators_)
    s_main = 2.0 ** (-e_h / c_facteur(psi))                           # s(x) = 2^(-E(h(x)) / c(psi))
    s_sklearn = -modele.score_samples(X)
    print("formule : s(x) = 2^(-E(h(x)) / c(psi)), avec h(x) = profondeur de la feuille + c(taille de la feuille)")
    print("c(psi) =", round(float(c_facteur(psi)), 4))
    print("écart maximal entre notre calcul et scikit-learn :", float(np.abs(s_main - s_sklearn).max()))
    print("les deux scores sont identiques :", bool(np.allclose(s_main, s_sklearn)))
    print("point le plus anormal : ligne", int(s_main.argmax()), "| s =", round(float(s_main.max()), 3),
          "| E(h) =", round(float(e_h[s_main.argmax()]), 2))


if __name__ == "__main__":
    main()
