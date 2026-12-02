"""Diagramme de classes de l'Isolation Forest de scikit-learn.

    python diagramme_classes_sklearn.py

Écrit :  figures/diagramme_classes_sklearn.png   (nécessite Graphviz : commande `dot`)
         figures/diagramme_classes_sklearn.dot   (source Graphviz)
         figures/diagramme_classes_sklearn.mmd   (même diagramme en Mermaid : mermaid.live ou README GitHub)

Les liens d'héritage sont vérifiés par introspection avant de dessiner : si une version de scikit-learn les
change, le script s'arrête avec un message au lieu de dessiner un diagramme faux.
"""
import os
import shutil
import subprocess

from sklearn.ensemble import IsolationForest
from sklearn.ensemble._bagging import BaseBagging
from sklearn.ensemble._base import BaseEnsemble
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.tree._classes import BaseDecisionTree
from sklearn.tree._tree import Tree

ICI = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(ICI, "figures")

# ------------------------------------------------------------------------------------------------
# Vérification des héritages (classe -> noms de ses classes mères directes)
# ------------------------------------------------------------------------------------------------
HERITAGE = {
    IsolationForest: ["OutlierMixin", "BaseBagging"],
    BaseBagging: ["BaseEnsemble"],
    BaseEnsemble: ["MetaEstimatorMixin", "BaseEstimator"],
    ExtraTreeRegressor: ["DecisionTreeRegressor"],
    DecisionTreeRegressor: ["RegressorMixin", "BaseDecisionTree"],
    BaseDecisionTree: ["MultiOutputMixin", "BaseEstimator"],
}
for classe, meres in HERITAGE.items():
    reel = [b.__name__ for b in classe.__bases__]
    assert reel == meres, f"{classe.__name__} hérite de {reel} dans cette version de scikit-learn (attendu {meres})"
assert not hasattr(Tree, "__bases__") or Tree.__bases__[0] is object

# ------------------------------------------------------------------------------------------------
# Contenu des boîtes : (nom, couleur d'en-tête, attributs, méthodes)
# ------------------------------------------------------------------------------------------------
BOITES = {
    "BaseEstimator": ("#6c757d", [], ["get_params(deep)", "set_params(**params)"]),
    "MetaEstimatorMixin": ("#6c757d", [], []),
    "OutlierMixin": ("#6c757d", [], ["fit_predict(X)"]),
    "RegressorMixin": ("#6c757d", [], ["score(X, y)"]),
    "MultiOutputMixin": ("#6c757d", [], []),
    "BaseEnsemble": ("#6c757d", ["estimators_ : list"], []),
    "BaseBagging": ("#6c757d", ["estimators_samples_ : list[ndarray]", "estimators_features_ : list[ndarray]"],
                    ["_fit(X, y, max_samples, ...)"]),
    "IsolationForest": (
        "#1f7a8c",
        ["n_estimators : int = 100", "max_samples : 'auto' | int | float", "contamination : 'auto' | float",
         "max_features : float = 1.0", "random_state : int | None",
         "estimators_ : list[ExtraTreeRegressor]", "max_samples_ : int", "offset_ : float",
         "n_features_in_ : int"],
        ["fit(X, y=None, sample_weight=None)", "predict(X)", "decision_function(X)", "score_samples(X)"]),
    "BaseDecisionTree": ("#6c757d", ["tree_ : Tree"],
                         ["fit(X, y)", "predict(X)", "apply(X)", "decision_path(X)", "get_depth()", "get_n_leaves()"]),
    "DecisionTreeRegressor": ("#6c757d", [], []),
    "ExtraTreeRegressor": ("#d62839", ["splitter = 'random'", "max_features = 1", "max_depth = ceil(log2(psi))"], []),
    "Tree": ("#e8a33d",
             ["node_count : int", "max_depth : int", "children_left : ndarray[int64]",
              "children_right : ndarray[int64]", "feature : ndarray[int64]", "threshold : ndarray[float64]",
              "n_node_samples : ndarray[int64]", "value : ndarray[float64]"],
             ["apply(X)", "decision_path(X)", "predict(X)", "compute_node_depths()"]),
}
STEREO = {"IsolationForest": "classe étudiée", "ExtraTreeRegressor": "arbre d'isolation",
          "Tree": "Cython, sklearn.tree._tree", "BaseEstimator": "base", "BaseBagging": "abstraite"}


def html(nom):
    couleur, attrs, meths = BOITES[nom]
    stereo = STEREO.get(nom)
    lignes = [f'<TR><TD BGCOLOR="{couleur}"><FONT COLOR="white"><B>{nom}</B></FONT>' +
              (f'<BR/><FONT COLOR="white" POINT-SIZE="9"><I>&lt;&lt;{stereo}&gt;&gt;</I></FONT>' if stereo else "") +
              "</TD></TR>"]
    corps_a = "<BR ALIGN=\"LEFT\"/>".join(a.replace("<", "&lt;").replace(">", "&gt;") for a in attrs) or " "
    lignes.append(f'<TR><TD ALIGN="LEFT" BALIGN="LEFT"><FONT POINT-SIZE="10">{corps_a}</FONT></TD></TR>')
    corps_m = "<BR ALIGN=\"LEFT\"/>".join(meths) or " "
    lignes.append(f'<TR><TD ALIGN="LEFT" BALIGN="LEFT"><FONT POINT-SIZE="10">{corps_m}</FONT></TD></TR>')
    return '<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4" BGCOLOR="white">' + "".join(lignes) + "</TABLE>>"


def construire_dot():
    d = ["digraph classes {",
         '  rankdir=BT; nodesep=0.35; ranksep=0.7; fontname="Helvetica";',
         '  labelloc="t"; label="Diagramme de classes : Isolation Forest de scikit-learn"; fontsize=18;',
         '  node [shape=plain, fontname="Helvetica"]; edge [fontname="Helvetica", fontsize=10];']
    for nom in BOITES:
        d.append(f"  {nom} [label={html(nom)}];")
    # héritage : flèche à pointe creuse vers la classe mère
    d.append('  edge [arrowhead=empty, color="#444444"];')
    for classe, meres in HERITAGE.items():
        for m in meres:
            d.append(f"  {classe.__name__} -> {m};")
    # composition / association
    d.append('  edge [arrowhead=vee, color="#1f7a8c", fontcolor="#1f7a8c", penwidth=1.6];')
    d.append('  IsolationForest -> ExtraTreeRegressor [label="estimators_\\n(liste de n_estimators arbres, 100 par défaut)"];')
    d.append('  ExtraTreeRegressor -> Tree [label="tree_\\n(un objet Tree par arbre)"];')
    d.append("}")
    return "\n".join(d)


def construire_mermaid():
    m = ["classDiagram", "  direction BT"]
    for classe, meres in HERITAGE.items():
        for mere in meres:
            m.append(f"  {mere} <|-- {classe.__name__}")
    m.append('  IsolationForest "1" --> "n_estimators" ExtraTreeRegressor : estimators_')
    m.append('  ExtraTreeRegressor "1" --> "1" Tree : tree_')
    for nom, (_, attrs, meths) in BOITES.items():
        if not (attrs or meths):
            continue
        m.append(f"  class {nom} {{")
        for a in attrs:
            m.append(f"    +{a.replace('<', '~').replace('>', '~').replace('[', '~').replace(']', '~').replace('|', 'ou')}")
        for f in meths:
            m.append(f"    +{f}")
        m.append("  }")
    return "\n".join(m) + "\n"


def main():
    os.makedirs(FIGURES, exist_ok=True)
    dot_src = construire_dot()
    chemin_dot = os.path.join(FIGURES, "diagramme_classes_sklearn.dot")
    with open(chemin_dot, "w", encoding="utf-8") as f:
        f.write(dot_src)
    with open(os.path.join(FIGURES, "diagramme_classes_sklearn.mmd"), "w", encoding="utf-8") as f:
        f.write(construire_mermaid())
    if shutil.which("dot") is None:
        print("Graphviz (commande `dot`) est absent : le fichier .dot et le .mmd (Mermaid) ont été écrits,")
        print("collez le .mmd dans https://mermaid.live pour obtenir l'image.")
        return
    png = os.path.join(FIGURES, "diagramme_classes_sklearn.png")
    subprocess.run(["dot", "-Tpng", "-Gdpi=130", chemin_dot, "-o", png], check=True)
    print("écrit :", os.path.relpath(png, ICI), "+ .dot + .mmd")


if __name__ == "__main__":
    main()
