# MediTrust — aide au diagnostic du cancer du sein, calibrée, explicable et capable de s'abstenir

Mini-projet IA & Data Science. Jeu de données : Wisconsin Diagnostic Breast Cancer (UCI, via scikit-learn).

MediTrust combine 5 modèles (régression logistique, SVM, Random Forest, XGBoost, MLP) dans un ensemble
à vote souple calibré (Platt), puis applique une règle de décision à 3 issues :
**Bénigne / Maligne / Renvoi au médecin**, avec des seuils choisis sur l'entraînement seulement
(≤ 1 % de malignes déclarées bénignes, ≤ 1 % de bénignes déclarées malignes).

## Résultats (jeu de test, 114 patientes)
| | Exactitude | AUC | Brier |
|---|---|---|---|
| Meilleur modèle seul (SVM / MLP) | 97,37 % | 0,996 | 0,0206 |
| **MediTrust** | **98,25 %** | **0,996** | **0,0152** |
| MediTrust sélectif | 99,04 % sur 91,2 % des cas, 10 cas renvoyés au médecin | | |

## Lancer
```
pip install -r requirements.txt
python src/eda.py              # analyse exploratoire  -> figures/01..05
python src/train.py            # modèles + MediTrust   -> figures/06..12, models/, results/
python app/app.py              # application web       -> http://127.0.0.1:5000
python report/build_report.py  # régénère report/Rapport_MediTrust.docx
```
API : `POST /api/predict` avec un JSON contenant les 30 variables.

## Arborescence
- `src/` code (données, EDA, entraînement)  ·  `app/` application Flask
- `figures/` graphiques · `results/` tableaux CSV/JSON · `models/` modèle sérialisé
- `report/` rapport Word + PDF (`finalize_word.ps1` met à jour la table des matières et exporte en PDF via Word)

Outil pédagogique : ne remplace pas un avis médical.
