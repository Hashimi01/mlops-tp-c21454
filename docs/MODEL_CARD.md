# Model card : BreastCancerClassifier

| Rubrique | Contenu |
|---|---|
| **Nom, version** | `BreastCancerClassifier`, versions numérotées dans le registre MLflow, alias `champion` |
| **Type** | Régression logistique précédée d'une normalisation (`StandardScaler`), dans un seul `Pipeline` scikit-learn |
| **Objectif** | Support pédagogique pour étudier l'industrialisation d'un modèle |
| **Entrée** | 30 mesures positives, dans l'ordre de scikit-learn |
| **Sortie** | 0 = `malignant` (maligne), 1 = `benign` (bénigne), et la probabilité estimée de la classe prédite |
| **Données** | 455 lignes d'entraînement, 114 de test (voir [DATA_CARD.md](DATA_CARD.md)) |
| **Paramètres** | `C=1.0`, `max_iter=1000`, `random_state=42` ([params.yaml](../params.yaml)) |

## Résultats

Mesurés une fois sur les 114 lignes de test, jamais utilisées pour l'entraînement
([reports/metrics.json](../reports/metrics.json)).

| Métrique | Valeur | Seuil |
|---|---|---|
| Accuracy | 0,9825 | 0,90 |
| F1 (classe bénigne) | 0,9861 | 0,90 |
| Rappel des tumeurs malignes | 0,9762 | 0,90 |
| ROC AUC | 0,9954 | - |
| F1 moyen en validation croisée (entraînement) | 0,9825 ± 0,0078 | recul maximal : 0,005 |

Matrice de confusion : 41 tumeurs malignes trouvées sur 42, 71 bénignes sur 72.

**Attention au codage des classes.** Dans scikit-learn, la classe 1 est la classe *bénigne*. Le « rappel »
par défaut ne dit donc rien des cancers manqués. C'est pourquoi `recall_malignant` et `missed_malignant`
ont été ajoutés, et le premier est bloquant.

## Limites

- **Pas un dispositif médical.** Aucun diagnostic ne doit s'appuyer sur ce modèle.
- Le jeu de test est petit : une seule erreur de plus fait perdre environ 0,9 point d'accuracy
  et 2,4 points de rappel des tumeurs malignes. Les écarts entre bons modèles ne sont donc pas concluants.
- Les données viennent d'un seul hôpital américain, dans les années 1990. Rien ne garantit
  les mêmes résultats sur une autre population ou un autre appareil.
- La probabilité retournée n'a pas été calibrée ni vérifiée.
- Une erreur de calibrage des mesures dégrade fortement le modèle (voir TP 6 dans [RAPPORT.md](RAPPORT.md)).

## Conditions d'utilisation et de retrait

Usage : enseignement et démonstration. Une version est retirée (`--rollback`) si le taux d'erreur, la latence
ou la performance sur des données étiquetées sort des seuils de la
[procédure d'alerte](alert_procedure.md).
