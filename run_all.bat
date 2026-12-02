@echo off
rem Lance tous les scripts et regenere figures\ et resultats\
set PY=py
cd /d "%~dp0"
if not exist figures mkdir figures
if not exist resultats mkdir resultats
%PY% isolation_forest_sklearn.py > resultats\resultats_isolation_forest_sklearn.txt || goto erreur
%PY% reverse_engineering_sklearn.py > resultats\reverse_engineering_sortie.txt || goto erreur
%PY% diagramme_classes_sklearn.py || goto erreur
%PY% liste_methodes_sklearn.py || goto erreur
echo Termine : voir figures\ et resultats\
goto :eof
:erreur
echo Une commande a echoue.
exit /b 1
