# Liste des méthodes : Isolation Forest de scikit-learn 1.9.1

Générée par introspection (`liste_methodes_sklearn.py`). Colonne « Définie dans » : la classe qui contient le code de la méthode.

## 1. `sklearn.ensemble.IsolationForest`

Constructeur : `IsolationForest(*, n_estimators=100, max_samples='auto', contamination='auto', max_features=1.0, bootstrap=False, n_jobs=None, random_state=None, verbose=0, warm_start=False)`

| Méthode | Définie dans | Rôle |
|---|---|---|
| `fit(self, X, y=None, sample_weight=None)` | IsolationForest | Entraîne la forêt : tire n_estimators sous-échantillons de max_samples points et construit un arbre d'isolation sur chacun. Calcule offset_. Le paramètre y est ignoré (non supervisé). |
| `predict(self, X)` | IsolationForest | Renvoie -1 pour une anomalie et +1 pour un point normal (compare le score à offset_). |
| `decision_function(self, X)` | IsolationForest | Score décalé par le seuil : score_samples(X) - offset_. Négatif = anomalie. |
| `score_samples(self, X)` | IsolationForest | Renvoie l'OPPOSÉ du score s(x) de l'article : plus la valeur est basse, plus le point est anormal. |
| `fit_predict(self, X, y=None, **kwargs)` | OutlierMixin | Raccourci fit(X) puis predict(X) sur les mêmes données (hérité de OutlierMixin). |
| `get_params(self, deep=True)` | BaseEstimator | Renvoie les hyperparamètres sous forme de dictionnaire (hérité de BaseEstimator). |
| `set_params(self, **params)` | BaseEstimator | Modifie des hyperparamètres (hérité de BaseEstimator). |

Autres méthodes publiques héritées (API technique de scikit-learn) : `get_metadata_routing`, `set_fit_request`.

### Attributs appris par `fit` (suffixe `_`)

| Attribut | Type | Rôle |
|---|---|---|
| `estimators_` | `list[ExtraTreeRegressor]` | La forêt : la liste des n_estimators arbres entraînés. |
| `estimators_samples_` | `list[ndarray]` | Pour chaque arbre, les indices des lignes de X de son sous-échantillon. |
| `estimators_features_` | `list[ndarray]` | Pour chaque arbre, les indices des attributs utilisés. |
| `max_samples_` | `int` | Taille réelle du sous-échantillon (psi). Avec 'auto' : min(256, n). |
| `offset_` | `float` | Seuil de décision : -0,5 si contamination='auto', sinon le quantile des scores d'entraînement. |
| `n_features_in_` | `int` | Nombre d'attributs vus pendant fit. |
| `estimator_` | `ExtraTreeRegressor` | Modèle de base (arbre) cloné pour construire chaque arbre de la forêt. |

## 2. `sklearn.tree.ExtraTreeRegressor` (l'arbre d'isolation)

Chaque élément de `estimators_` est un `ExtraTreeRegressor` réglé avec `splitter='random'`, `max_features=1` et `max_depth = ceil(log2(psi))` : à chaque nœud, un attribut tiré au hasard et un seuil tiré au hasard, comme dans l'article.

| Méthode | Définie dans | Rôle |
|---|---|---|
| `fit(self, X, y, sample_weight=None, check_input=True)` | DecisionTreeRegressor | Construit l'arbre sur un sous-échantillon (ici avec splitter='random'). |
| `predict(self, X, check_input=True)` | BaseDecisionTree | Renvoie la valeur stockée dans la feuille atteinte par chaque point. |
| `apply(self, X, check_input=True)` | BaseDecisionTree | Renvoie l'indice de la feuille atteinte par chaque point. |
| `decision_path(self, X, check_input=True)` | BaseDecisionTree | Renvoie la matrice creuse des nœuds traversés par chaque point (sert à mesurer la profondeur). |
| `get_depth(self)` | BaseDecisionTree | Hauteur de l'arbre. |
| `get_n_leaves(self)` | BaseDecisionTree | Nombre de feuilles de l'arbre. |

## 3. `sklearn.tree._tree.Tree` (la structure de données de l'arbre, écrite en Cython)

Objet accessible par `arbre.tree_`. Il stocke l'arbre dans des tableaux numpy parallèles.

| Attribut | Type | Rôle |
|---|---|---|
| `node_count` | `int` | Nombre total de nœuds (internes + feuilles). |
| `max_depth` | `int` | Profondeur maximale réelle de l'arbre. |
| `children_left / children_right` | `ndarray[int64]` | Indices des deux enfants de chaque nœud ; -1 pour une feuille. |
| `feature` | `ndarray[int64]` | Attribut testé dans chaque nœud (-2 pour une feuille). |
| `threshold` | `ndarray[float64]` | Seuil de coupure de chaque nœud : x[feature] <= threshold va à gauche. |
| `n_node_samples` | `ndarray[int64]` | Nombre de points d'entraînement qui passent par le nœud (taille de la feuille pour c(n)). |
| `value / impurity` | `ndarray[float64]` | Valeur et impureté stockées par nœud (non utilisées par le score d'Isolation Forest). |

| Méthode | Définie dans | Rôle |
|---|---|---|
| `apply(self, X)` | Tree | Indice de la feuille atteinte, calculé en Cython. |
| `decision_path(self, X)` | Tree | Nœuds traversés, calculé en Cython. |
| `predict(self, X)` | Tree | Valeur de la feuille atteinte, calculée en Cython. |
| `compute_node_depths(self)` | Tree | Tableau de la profondeur de chaque nœud. |
