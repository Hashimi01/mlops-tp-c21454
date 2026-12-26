# Data card : Breast Cancer Wisconsin (Diagnostic)

| Rubrique | Contenu |
|---|---|
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), copie intégrée à scikit-learn |
| **Auteurs** | W. Wolberg, O. Mangasarian, N. Street, W. Street, université du Wisconsin, 1995 |
| **Licence** | CC BY 4.0, DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) |
| **Contenu** | 569 observations, 30 variables numériques, 1 cible, sans identifiant de patient |
| **Collecte** | Mesures calculées sur des images de noyaux cellulaires (ponction à l'aiguille fine) |
| **Variables** | 10 mesures (rayon, texture, périmètre, aire...), chacune en moyenne, erreur standard et « pire » valeur |
| **Cible** | 0 = maligne (212 lignes, 37 %), 1 = bénigne (357 lignes, 63 %) |
| **Version** | Empreinte md5 du fichier brut dans [dvc.lock](../dvc.lock), recopiée dans chaque run MLflow (`data_md5`) |

## Grille de contrôle qualité (livrable du cours 3)

Les contrôles **bloquants** s'exécutent dans l'étape DVC `validate_data`. Un échec arrête le pipeline avant
l'entraînement. Chacun est testé avec des données volontairement abîmées
([tests/test_data.py](../tests/test_data.py)).

| Dimension | Contrôle | Résultat | Si échec |
|---|---|---|---|
| Schéma | Les 30 variables attendues et la cible, sans colonne en plus | Conforme | Bloquant |
| Complétude | Aucune valeur manquante | 0 | Bloquant |
| Unicité | Aucune ligne dupliquée | 0 | Bloquant |
| Validité | Types numériques, mesures ≥ 0, tailles moyennes > 0, cible dans {0, 1} | Conforme | Bloquant |
| Cohérence | « Pire » rayon, périmètre et aire ≥ leur moyenne | Conforme | Bloquant |
| Échantillonnage | Classe minoritaire > 20 % | 37 % | Bloquant |
| Leakage | Aucune ligne commune à l'entraînement et au test ; normalisation apprise sur l'entraînement seul | Vérifié | Test CI |
| Séparation | 80/20, stratifiée, graine fixe | 455 / 114 | Test CI |
| Anomalies | Les valeurs extrêmes sont conservées : ce sont souvent de vraies tumeurs malignes | - | Choix documenté |

**Valeurs manquantes.** Le jeu n'en contient pas, donc aucune imputation n'est ajoutée. S'il en arrivait, le
pipeline s'arrêterait. Une imputation par la médiane devrait alors être placée *dans* le `Pipeline`
scikit-learn, pour être apprise sur l'entraînement seul.

## Biais et limites

- Un seul centre de soins : la population n'est pas représentative.
- 37 % de tumeurs malignes, bien plus que dans un dépistage réel. La précision mesurée ici ne s'y transpose pas.
- Aucune date ni aucun identifiant de patient : ni séparation temporelle ni séparation par patient n'est possible.
