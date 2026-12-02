"""Isolation Forest avec scikit-learn : implémentation rapide + visualisation des résultats.

    python isolation_forest_sklearn.py

Jeux de données (UCI), sans aucune étiquette car l'algorithme est non supervisé :
    iris  : 4 premiers attributs, sans l'espèce            -> 150 x 4
    glass : sans l'Id ni la classe (Type)                   -> 214 x 9
    wdbc  : sans l'identifiant ni le diagnostic (M / B)     -> 569 x 30

Pour chaque jeu : entraînement de la forêt, scores d'anomalie, liste des points les plus anormaux,
et un tableau de bord (4 graphiques) enregistré dans figures/.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre : on enregistre les figures dans des fichiers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest   #bibliothèque scikit-learn

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_DATA = os.path.join(ICI, "data")
DOSSIER_FIGURES = os.path.join(ICI, "figures")

# Colonnes d'attributs dans chaque fichier UCI (les autres colonnes : identifiant, classe... sont ignorées)
#   iris.data : sepal_l, sepal_w, petal_l, petal_w, espèce
#   glass.data: Id, RI, Na, Mg, Al, Si, K, Ca, Ba, Fe, Type
#   wdbc.data : id, diagnosis, 30 mesures
JEUX = {
    "iris": ("iris.data", range(0, 4)),
    "glass": ("glass.data", range(1, 10)),
    "wdbc": ("wdbc.data", range(2, 32)),
}

# Paramètres de l'article (Liu, Ting, Zhou, 2008) : T = 100 arbres, psi = 256 points par arbre
N_ARBRES = 100
PSI = 256
CONTAMINATION = 0.05                      # on déclare anomalies les 5 % de points les plus anormaux
GRAINE = 42

BLEU = "#1f7a8c"
ROUGE = "#d62839"
MARINE = "#1b2a49"


def charger(nom):
    """Lit un jeu UCI et renvoie la matrice X (n lignes, d attributs), sans étiquette."""
    fichier, colonnes = JEUX[nom]
    return np.genfromtxt(os.path.join(DOSSIER_DATA, fichier), delimiter=",", usecols=list(colonnes), dtype=float)


def analyser(nom):
    """Implémentation rapide : 3 lignes avec scikit-learn, puis lecture des scores."""
    X = charger(nom)

    # --- l'implémentation rapide proprement dite ---------------------------------------------------
    modele = IsolationForest(n_estimators=N_ARBRES, max_samples=min(PSI, len(X)),
                             contamination=CONTAMINATION, random_state=GRAINE)
    modele.fit(X)
    # ------------------------------------------------------------------------------------------------

    # scikit-learn renvoie l'OPPOSÉ du score s(x) de l'article : on prend -score_samples pour que
    # « proche de 1 = anormal », comme dans l'article.
    scores = -modele.score_samples(X)
    seuil = -modele.offset_                # score au-dessus duquel un point est déclaré anomalie
    est_anomalie = modele.predict(X) == -1  # predict : -1 = anomalie, +1 = normal
    return X, modele, scores, seuil, est_anomalie


def afficher(nom, X, modele, scores, seuil, est_anomalie):
    ordre = np.argsort(-scores)
    print(f"\n=== {nom} : {X.shape[0]} points x {X.shape[1]} attributs ===")
    print(f"forêt : {len(modele.estimators_)} arbres, {modele.max_samples_} points par arbre")
    print(f"seuil de décision (score) : {seuil:.3f} -> {est_anomalie.sum()} anomalies sur {len(X)}")
    print("10 points les plus anormaux (indice de ligne à partir de 0, score) :")
    for rang, i in enumerate(ordre[:10], 1):
        print(f"  {rang:>2}. ligne {i:>3}   s = {scores[i]:.3f}")


def tableau_de_bord(nom, X, scores, seuil, est_anomalie):
    """4 graphiques : PCA colorée par le score, PCA avec les anomalies, histogramme, scores triés."""
    P = PCA(n_components=2).fit_transform(X)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    fig.suptitle(f"Isolation Forest (scikit-learn) sur {nom}", fontsize=14, weight="bold", color=MARINE)

    a = ax[0, 0]
    sc = a.scatter(P[:, 0], P[:, 1], c=scores, cmap="RdYlBu_r", s=22, edgecolor="white", linewidth=0.3)
    fig.colorbar(sc, ax=a, label="score s(x)")
    a.set_title("Projection PCA colorée par le score"); a.set_xlabel("PC1"); a.set_ylabel("PC2")

    a = ax[0, 1]
    a.scatter(P[~est_anomalie, 0], P[~est_anomalie, 1], s=20, color=BLEU, label="normal",
              edgecolor="white", linewidth=0.3)
    a.scatter(P[est_anomalie, 0], P[est_anomalie, 1], s=34, color=ROUGE, label="anomalie",
              edgecolor="white", linewidth=0.4)
    a.set_title(f"Points déclarés anomalies ({est_anomalie.sum()})"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
    a.legend()

    a = ax[1, 0]
    a.hist(scores, bins=30, color=BLEU, edgecolor="white")
    a.axvline(seuil, color=MARINE, linestyle="--", label=f"seuil = {seuil:.3f}")
    a.set_title("Distribution des scores"); a.set_xlabel("score s(x)"); a.set_ylabel("effectif"); a.legend()

    a = ax[1, 1]
    tries = np.sort(scores)[::-1]
    a.plot(tries, color=BLEU, linewidth=2)
    a.axhline(seuil, color=MARINE, linestyle="--", label=f"seuil = {seuil:.3f}")
    a.set_title("Scores classés du plus anormal au plus normal"); a.set_xlabel("rang du point")
    a.set_ylabel("score s(x)"); a.legend(); a.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    chemin = os.path.join(DOSSIER_FIGURES, f"{nom}_tableau_de_bord.png")
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


def main():
    if hasattr(sys.stdout, "reconfigure"):          # évite les erreurs d'accents quand la sortie est redirigée (Windows)
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    print("Isolation Forest avec scikit-learn : T =", N_ARBRES, ", psi =", PSI,
          ", contamination =", CONTAMINATION, ", graine =", GRAINE)
    for nom in JEUX:
        X, modele, scores, seuil, est_anomalie = analyser(nom)
        afficher(nom, X, modele, scores, seuil, est_anomalie)
        chemin = tableau_de_bord(nom, X, scores, seuil, est_anomalie)
        print("figure :", os.path.relpath(chemin, ICI))

    # Remarque : avec contamination='auto', scikit-learn utilise le seuil fixe offset_ = -0,5
    print("\n=== Seuil automatique de scikit-learn (contamination='auto') ===")
    for nom in JEUX:
        X = charger(nom)
        auto = IsolationForest(n_estimators=N_ARBRES, max_samples=min(PSI, len(X)), random_state=GRAINE).fit(X)
        n_anom = int((auto.predict(X) == -1).sum())
        print(f"{nom:>6} : offset_ = {auto.offset_:.1f} -> {n_anom} anomalies sur {len(X)}")


if __name__ == "__main__":
    main()
