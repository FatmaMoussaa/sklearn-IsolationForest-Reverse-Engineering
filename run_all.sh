#!/bin/sh
# Lance tous les scripts et régénère figures/ et resultats/
set -e
cd "$(dirname "$0")"
mkdir -p figures resultats
python3 isolation_forest_sklearn.py | tee resultats/resultats_isolation_forest_sklearn.txt
python3 reverse_engineering_sklearn.py | tee resultats/reverse_engineering_sortie.txt
python3 diagramme_classes_sklearn.py
python3 liste_methodes_sklearn.py
echo "Terminé : voir figures/ et resultats/"
