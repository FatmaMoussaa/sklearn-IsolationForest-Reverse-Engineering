# Isolation Forest avec scikit-learn : reverse engineering

Détection d'anomalies avec `sklearn.ensemble.IsolationForest` sur trois jeux de données UCI, suivie d'un **reverse engineering** de la bibliothèque : structures de données internes, hiérarchie de classes et liste des méthodes, obtenues par introspection.

**Jeux de données** : iris (4 premiers attributs, sans l'espèce), glass identification, breast cancer Wisconsin diagnostic (sans l'attribut de classe).

## Contenu

| Élément | Fichier |
|---|---|
| Détection d'anomalies + tableaux de bord | `isolation_forest_sklearn.py` |
| Observation des structures de données de scikit-learn | `reverse_engineering_sklearn.py` |
| Diagramme de classes (héritages vérifiés par introspection) | `diagramme_classes_sklearn.py` |
| Liste des méthodes | `liste_methodes_sklearn.py` |

Les sorties sont dans `resultats/` et les figures dans `figures/` (diagramme de classes en `.png`, `.dot` et `.mmd` Mermaid).

## Aperçu

![Diagramme de classes](figures/diagramme_classes_sklearn.png)

![Tableau de bord iris](figures/iris_tableau_de_bord.png)

## Installation et lancement

```bash
pip install -r requirements.txt
python isolation_forest_sklearn.py        # scores, anomalies, 3 tableaux de bord
python reverse_engineering_sklearn.py     # structures de données de scikit-learn
python diagramme_classes_sklearn.py       # diagramme de classes (Graphviz, sinon .mmd)
python liste_methodes_sklearn.py          # liste des méthodes
```

Ou tout d'un coup : `run_all.bat` (Windows) ou `./run_all.sh` (Linux / macOS).

Python 3.9 ou plus. Les tirages utilisent `random_state = 42` : mêmes résultats avec la même version de scikit-learn (le nombre de nœuds et quelques scores peuvent varier d'une version à l'autre). Pour le `.png` du diagramme de classes, il faut [Graphviz](https://graphviz.org/) (commande `dot`).

## Structure

```
isolation_forest_sklearn.py       détection d'anomalies + visualisation
reverse_engineering_sklearn.py    structures de scikit-learn
diagramme_classes_sklearn.py      diagramme de classes
liste_methodes_sklearn.py         liste des méthodes
data/                             iris.data, glass.data, wdbc.data (UCI)
figures/                          tableaux de bord et diagramme de classes
resultats/                        sorties des scripts et liste des méthodes
```

## Données

Jeux de données du [UCI Machine Learning Repository](https://archive.ics.uci.edu/), utilisés à des fins pédagogiques.
