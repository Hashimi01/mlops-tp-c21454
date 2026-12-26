# Sécurité, gouvernance et traçabilité (TP 7)

## Mesures en place

| Risque | Mesure | Preuve |
|---|---|---|
| Secret publié | Le projet n'en a aucun ; `.env` est ignoré par Git ; tout l'historique est analysé à chaque push | `gitleaks`, workflow *ML Tests* |
| Secret dans l'image | `.dockerignore` est une liste d'autorisation : rien d'autre n'entre dans l'image | [.dockerignore](../.dockerignore) |
| Dépendance vulnérable | Versions figées ; `pip-audit` et `trivy` bloquants | Workflows *ML Tests* et *Full Stack* |
| Conteneur compromis | Utilisateur non root (uid 10001), `cap_drop: ALL`, `no-new-privileges`, sans `pip` dans l'image | [tp5_containers.txt](evidence/tp5_containers.txt) |
| Accès depuis le réseau | Tous les ports sont liés à `127.0.0.1` | [compose.yaml](../compose.yaml) |
| Compte Grafana par défaut | Aucun compte administrateur : lecture seule | [compose.yaml](../compose.yaml) |
| Donnée sensible dans les logs | Les mesures reçues ne sont jamais écrites, ni renvoyées dans les erreurs | [tests/test_api.py](../tests/test_api.py) |
| Entrée malveillante | Types stricts, 30 valeurs, ni NaN ni infini, champ inconnu refusé | [tests/test_api.py](../tests/test_api.py) |
| Modèle non validé en production | Promotion refusée sans validation, approbateur enregistré | [tests/test_registry.py](../tests/test_registry.py) |

## Exception acceptée

**CVE-2026-137940 (Pillow 13.0.0).** Division entière non protégée dans `ImageMath`, qui peut arrêter le
programme. Pillow arrive par MLflow → matplotlib. Au 26 décembre 2026, aucune version ne la corrige et les versions
plus anciennes ont davantage de failles. Ce projet n'ouvre aucune image. L'exception porte sur ce seul
identifiant ; elle devra être retirée dès qu'un correctif paraît.

## Limites connues

- **Pas d'authentification** sur l'API ni sur MLflow. C'est acceptable sur `127.0.0.1` seulement. Avant toute
  exposition : HTTPS, clé ou jeton pour l'API, comptes et droits pour MLflow.
- `approved_by` est une déclaration, pas une preuve d'identité.
- Les modèles sont des objets Python sérialisés : n'en charger que depuis un registre de confiance.

## Droits selon le rôle

Répartition à appliquer si l'équipe grandit (moindre privilège) :

| Rôle | Peut | Ne peut pas |
|---|---|---|
| Data scientist | Entraîner, enregistrer une version | Déplacer `champion` |
| ML engineer | Valider, promouvoir, revenir en arrière | Modifier l'infrastructure |
| Administrateur | Gérer les conteneurs et les accès | - |
| Utilisateur de l'API | Appeler `/predict` | Accéder à MLflow |

## D'où vient le modèle en production ?

`GET /health` donne la version et le `run_id`. Dans MLflow, ce run contient :

| Question | Réponse |
|---|---|
| Quelles données ? | `data_md5`, identique au md5 de `data/raw/breast_cancer.csv` dans [dvc.lock](../dvc.lock) |
| Quel code ? | `git_commit` (dans un conteneur : si `GIT_COMMIT` est donné à la construction, sinon `unknown`) |
| Quels paramètres, quels résultats ? | Paramètres et métriques du run |
| Quel environnement ? | `requirements.txt` et version de Python, stockés avec le modèle |
| Qui l'a approuvé, quand ? | `approved_by` et `promoted_at` sur la version |
