# Procédure d'alerte (TP 6)

Règles : [monitoring/alert_rules.yml](../monitoring/alert_rules.yml).
Cycle : **détection → notification → investigation → correction → vérification**.

| Alerte | Seuil | Gravité | Première vérification | Action |
|---|---|---|---|---|
| `APIDown` | Pas de réponse pendant 30 s | Critique | `docker compose ps`, puis `docker compose logs api` | Redémarrer `api` ; si elle retombe, corriger la cause lue dans les logs |
| `ModelNotLoaded` | Aucun modèle chargé pendant 30 s | Critique | Le conteneur `mlflow` est-il sain ? L'alias `champion` existe-t-il ? | Rétablir MLflow, puis `docker compose restart api` |
| `HighErrorRate` | Plus de 5 % de réponses 5xx pendant 1 min | Critique | Chercher `"status": 500` dans les logs, puis suivre le `request_id` | Si l'erreur date d'une promotion : retour arrière |
| `HighLatencyP95` | P95 de `/predict` > 500 ms pendant 1 min | Avertissement | Comparer `latency_ms` et `model_ms` : le modèle ou la couche HTTP ? | Réduire la charge ou ajouter une instance |
| `HighCPU` | Plus de 85 % d'un cœur pendant 5 min | Avertissement | Nombre de requêtes par seconde dans Grafana | Même action que ci-dessus |
| `DataDrift` | Au moins 30 % des variables en dérive | Avertissement | `GET /drift` donne la liste des variables | Suivre la procédure ci-dessous |

Les alertes sont visibles dans Prometheus (`http://localhost:9090/alerts`). Aucun envoi d'e-mail ou de
message n'est configuré : il faudrait ajouter Alertmanager.

## En cas de dérive des données

1. **Quelles variables ?** Lire `GET /drift`. Si seules les tailles changent, penser d'abord à un appareil ou à une unité.
2. **Les données sont-elles correctes ?** Contrôler la source. Une erreur de mesure se corrige à la source, *pas* par un réentraînement.
3. **Le modèle en souffre-t-il ?** Obtenir des étiquettes réelles et calculer F1 et rappel des tumeurs malignes.
4. **Décider :**

| Données | Performance | Décision |
|---|---|---|
| Fausses | - | Corriger la source, ne pas réentraîner |
| Justes, nouvelles | Stable | Surveiller |
| Justes, nouvelles | Dégradée | Réentraîner (workflow *Continuous Training*), valider, promouvoir |

## Retour arrière

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m registry.promote_model --rollback --approved-by "nom"
docker compose restart api
curl http://localhost:8000/health     # doit afficher l'ancienne version
```
