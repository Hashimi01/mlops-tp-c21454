# Rapport technique : d'un notebook à un service ML surveillé

**Module :** Data Engineering & MLOps, Master MLDS, université de Nouakchott, 2026-2027
**Étudiant :** Hashimi (C21454)

## 1. En bref

Le projet transforme une expérience de notebook en un service de prédiction reproductible, testé, versionné,
conteneurisé et surveillé. Les sept TP forment un seul système.

| Question | Réponse mesurée |
|---|---|
| Le modèle est-il bon ? | Accuracy 0,982, F1 0,986, 41 tumeurs malignes trouvées sur 42 (114 lignes de test) |
| Le pipeline est-il reproductible ? | Oui : mêmes métriques sous Windows et Linux, seconde exécution sans rien recalculer |
| Un mauvais modèle peut-il passer en production ? | Non : la version 2, volontairement mauvaise, est rejetée |
| Peut-on revenir en arrière ? | Oui, en une commande, testée sur le vrai serveur MLflow |
| Le service est-il rapide ? | P95 d'environ 3 ms, un client à la fois, sur un serveur GitHub ; objectif : 500 ms |
| Une dérive est-elle vue ? | Oui, avec l'alerte Prometheus ; sur des fenêtres aléatoires, 82 % des dérives simulées sont détectées |

Les preuves sont dans [docs/evidence/](evidence). Elles sont produites par le workflow
[Full Stack](../.github/workflows/stack.yml), avec les vrais conteneurs, et non écrites à la main.

## 2. Livrables et critères

| TP | Livrable demandé | Où le trouver |
|---|---|---|
| 1 | Dépôt exécutable, première expérience traçable | [src/experiments.py](../src/experiments.py), [résultats](evidence/tp1_experiments.txt) |
| 2 | Scripts indépendants, `params.yaml`, `dvc.yaml`, modèle, métriques, README | [src/](../src), [dvc.yaml](../dvc.yaml), [params.yaml](../params.yaml), [reports/metrics.json](../reports/metrics.json) |
| 3 | Tests pytest, workflow, historique d'une modification, preuve d'exécution | [tests/](../tests), [ml-tests.yml](../.github/workflows/ml-tests.yml), [pull request n° 1](https://github.com/Hashimi01/mlops-tp-c21454/pull/1) |
| 4 | Au moins deux versions, métriques, alias `candidate` et `champion` | [registry/](../registry), [scénario complet](evidence/tp4_registry.txt), [capture](evidence/tp4_mlflow_model.png) |
| 5 | API, Dockerfile, `compose.yaml`, captures, tests, latence | [app/](../app), [tests](evidence/tp5_smoke_tests.md), [latence](evidence/tp5_latency.json), [Swagger](evidence/tp5_swagger.png), [prédiction](evidence/tp5_prediction.png) |
| 6 | Logs, métriques, Prometheus, données simulées, tests de dérive, procédure d'alerte | [monitoring/](../monitoring), [résultats](evidence/tp6_drift_summary.json), [procédure](alert_procedure.md) |
| 7 | Chaîne complète, sécurité, traçabilité, documentation | [pipeline.py](../pipeline.py), [exécution](evidence/tp7_pipeline.txt), [SECURITY.md](SECURITY.md) |

## 3. TP 1 : structure et suivi des expériences

Six modèles sont comparés en validation croisée (5 blocs) sur les 455 lignes d'entraînement. Le jeu de test
n'est pas utilisé pour choisir. Chaque essai est un run MLflow avec ses paramètres et ses scores.

| Modèle | F1 moyen | Écart-type | Accuracy |
|---|---|---|---|
| Régression logistique, C = 0,1 | 0,9861 | 0,0042 | 0,9824 |
| **Régression logistique, C = 1,0 (retenu)** | **0,9825** | **0,0078** | **0,9780** |
| Régression logistique, C = 10 | 0,9705 | 0,0088 | 0,9626 |
| Forêt aléatoire (200 arbres) | 0,9700 | 0,0146 | 0,9626 |
| Régression logistique, C = 0,01 | 0,9630 | 0,0110 | 0,9516 |
| Référence : toujours « bénigne » | 0,7703 | 0,0000 | 0,6264 |

**Lecture.** La référence naïve obtient déjà un F1 de 0,77 sans rien apprendre : un F1 seul ne prouve rien.
**Choix.** C = 1,0 est la valeur du sujet. C = 0,1 a un score un peu meilleur, mais l'écart (0,0036) est
inférieur à l'écart-type : ces données ne permettent pas de les départager.

## 4. TP 2 : pipeline reproductible

Cinq étapes : `ingest`, `validate_data`, `prepare`, `train`, `evaluate`. Par rapport au sujet, deux étapes
s'ajoutent : les données brutes reçoivent une empreinte, et un contrôle qualité bloque le pipeline si les
données sont abîmées ([grille complète](DATA_CARD.md)).

| Expérience | Résultat ([journal](evidence/tp2_reproducibility.txt)) |
|---|---|
| 1. Première exécution | Les étapes s'exécutent, le modèle et les métriques sont produits |
| 2. Relance sans modification | Aucune étape relancée |
| 3. `train.C` de 1,0 à 0,1 | Seules `train` et `evaluate` sont relancées ; F1 de 0,986 à 0,979 |

**Pourquoi changer `train.C` ne refait-il pas la préparation ?** `C` n'est déclaré que comme paramètre de
l'étape `train`. Les entrées de `prepare` (son code, les données brutes, `test_size`, la graine) n'ont pas
changé, donc ses sorties restent valables. `evaluate` est relancée parce que le modèle, dont elle dépend, a changé.

**Limite trouvée.** Les données et les métriques sont identiques sous Windows et Linux, mais pas l'empreinte
du fichier `model.joblib` : les dernières décimales des coefficients dépendent du processeur et des
bibliothèques de calcul. La CI compare donc les résultats, pas le fichier binaire.

**Stockage distant.** La CI vérifie un cycle complet `dvc push`, suppression, `dvc pull` avec un stockage
temporaire. Aucun stockage distant permanent n'est configuré ; `dvc repro` reconstruit tout.

## 5. TP 3 : tests et intégration continue

| Niveau | Exemples |
|---|---|
| Unitaires | Métriques sur un cas calculé à la main, PSI sur une valeur connue |
| Données | Huit façons d'abîmer les données, toutes refusées ; aucune ligne commune entre entraînement et test |
| Modèle | Même entraînement, même modèle ; normalisation apprise sur l'entraînement seul |
| Performance | Le pipeline échoue sous les seuils de `params.yaml` |
| Intégration | Cycle de vie complet dans un vrai registre MLflow temporaire ; API de bout en bout |

À chaque push et pull request vers `main` : style, pipeline depuis un clone propre, comparaison avec les
résultats publiés, tests, relance sans recalcul, vulnérabilités, secrets dans l'historique Git.

**CT.** Le workflow [Continuous Training](../.github/workflows/retrain.yml) se lance à la main, réentraîne et
valide un candidat. Il ne promeut rien : cette décision reste humaine.

**Comment garantir qu'une modification ne dégrade pas la qualité ?** Aucune mesure ne suffit seule. Ici, une
modification doit passer les tests du code, les contrôles des données, les seuils de performance et la
comparaison avec le champion. Il reste un risque que ces contrôles ne couvrent pas : des données réelles
différentes du jeu de test. C'est le rôle du TP 6.

## 6. TP 4 : registre, validation, promotion

La politique est écrite dans `params.yaml` : accuracy, F1 et rappel des tumeurs malignes ≥ 0,90, et F1 de
validation croisée au plus 0,005 sous celui du champion.

| Version | C | Accuracy | F1 | Rappel malignes | F1 validation croisée | Décision |
|---|---|---|---|---|---|---|
| 1 | 1,0 | 0,9825 | 0,9861 | 0,9762 | 0,9825 | Acceptée, champion |
| 2 | 0,000001 | 0,6316 | 0,7742 | **0,0000** | 0,7703 | **Rejetée**, aucun alias |
| 3 | 0,1 | 0,9737 | 0,9793 | 0,9524 | 0,9861 | Acceptée, promue, puis retour à la version 1 |

**Trois choix qui vont plus loin que le sujet :**

1. **Rappel des tumeurs malignes.** Dans ce jeu, la classe 1 est « bénigne ». La version 2 affiche un rappel
   classique de 100 % et un F1 de 0,77, alors qu'elle manque *tous* les cancers.
2. **Comparaison en validation croisée.** Choisir la version qui a le meilleur score de test ferait du jeu de
   test un outil de sélection, et ses scores deviendraient trop optimistes.
3. **Promotion protégée.** Elle exige une validation réussie et le nom d'un approbateur. L'ancien champion
   garde l'alias `previous`, ce qui permet le retour arrière.

**Pourquoi charger par alias plutôt que par numéro ?** Le numéro obligerait à modifier et à redéployer
l'application à chaque version. L'alias sépare deux décisions : l'application demande « le champion », et le
registre décide lequel. Le retour arrière devient un simple déplacement d'alias.

**Comment savoir qu'un modèle est prêt pour la production ?** Être enregistré ne prouve rien. Il faut des
critères fixés à l'avance et respectés, une comparaison avec le modèle actuel, une origine connue (données,
code, paramètres), un approbateur, un chargement réussi dans le service, puis une surveillance.

**Canary et shadow.** Non mis en place : ils demandent du trafic réel et deux modèles servis ensemble. Le
déploiement est ici un remplacement complet, avec retour arrière.

## 7. TP 5 : API et conteneurs

`docker compose up --build -d` démarre MLflow, crée le premier champion s'il n'en existe pas, puis lance l'API,
Prometheus et Grafana.

| Vérification | Résultat |
|---|---|
| Santé, documentation, entrée valide | 200 |
| Liste trop courte, mauvais type, mesure négative, champ absent | 422 |
| MLflow arrêté, puis API redémarrée | 503, sans plantage ; retour à 200 après remise en route |
| `docker compose down`, puis `up` | Champion conservé grâce aux volumes |
| Latence, 1000 requêtes l'une après l'autre | Voir [tp5_latency.json](evidence/tp5_latency.json) |

![Prédiction dans Swagger](evidence/tp5_prediction.png)

**Différences avec le code du sujet**, toutes nécessaires pour que le service fonctionne :

| Sujet | Ici | Raison |
|---|---|---|
| `mlflow.pyfunc.load_model` | `mlflow.sklearn.load_model` | L'objet `pyfunc` n'a pas de méthode `predict_proba` |
| `RuntimeError` si le modèle manque | L'API démarre et répond 503 | Le tableau de tests du cours demande une erreur contrôlée |
| `HTTPException(500, str(exc))` | Message neutre, détail dans les logs | Ne pas révéler l'intérieur du service |
| `@app.on_event("startup")` | `lifespan` | `on_event` est obsolète dans FastAPI |
| Versions de 2024 | Versions récentes et figées | Vulnérabilités corrigées |
| Conteneur root | Utilisateur non root | Demandé au cours 10 |

**Notebook ou API conteneurisée ?** Dans le notebook, le modèle dépend de la machine, de l'ordre des cellules
et de la mémoire ; une entrée fausse donne une erreur Python, ou un résultat faux sans avertissement. Dans l'API,
l'environnement est figé, toute application peut l'appeler, les entrées sont contrôlées et chaque appel est
mesuré. En contrepartie, il y a un délai réseau et des services à exploiter.

## 8. TP 6 : surveillance et dérive

![Tableau de bord Grafana pendant la dérive simulée](evidence/tp6_grafana.png)

Le pic à 100 % vient du test de latence : il envoie 1000 fois le même patient, ce qui est bien une dérive.
Le palier à 30 % est la dérive simulée.

| Indicateur | Métrique | Seuil d'alerte |
|---|---|---|
| Disponibilité | `up`, `model_loaded` | 30 s |
| Erreurs | `api_requests_total` | 5 % de réponses 5xx |
| Latence | `api_request_duration_seconds` | P95 > 500 ms |
| Processeur | `process_cpu_seconds_total` | 85 % d'un cœur |
| Prédictions | `model_predictions_total` | Suivi visuel |
| Dérive | `data_drift_share`, `data_drift_psi` | 20 % des variables |

Chaque requête produit une ligne JSON avec un `request_id`, la durée totale et la durée du modèle. On sait
ainsi si la lenteur vient du modèle ou de la couche HTTP. Les mesures du patient n'y figurent jamais.
Il ne s'agit pas de traces distribuées complètes : OpenTelemetry n'est pas installé.

**Méthode.** Une variable est en dérive si le changement est *significatif* (test de Kolmogorov-Smirnov, seuil
0,05 divisé par le nombre de variables) **et** *important* (PSI > 0,2). Avec 30 variables et un seuil simple
de 0,05, il y aurait en moyenne 1,5 fausse alerte par comparaison.

| Scénario | Variables en dérive | Accuracy | Tumeurs malignes manquées |
|---|---|---|---|
| Exemple climatique du cours | 2 sur 2 | - | - |
| Données stables (jeu de test) | 0 sur 30 | 0,982 | 1 sur 42 |
| Appareil mal calibré : tailles + 25 % | 9 sur 30 | **0,825** | 0 sur 42 |

**Vérification indépendante.** Evidently AI trouve les mêmes nombres, 9 variables sur 30
([capture](evidence/tp6_evidently.png)). Il conclut pourtant « pas de dérive », car son seuil par défaut est de
50 % des variables : le seuil est un choix, pas une vérité.

**Ce que montre le troisième cas.** Aucun cancer n'est manqué, mais 20 personnes saines sur 72 sont
déclarées malades. Regarder le seul rappel des tumeurs malignes ferait croire que tout va bien.

**Choix du seuil.** Le premier seuil essayé était 30 %. La simulation donne exactement 9 variables sur 30 :
une seule variable manquée, et l'alerte ne partait pas. Le seuil a donc été mesuré sur 200 fenêtres
aléatoires de 100 lignes ([résultats](evidence/tp6_threshold.txt)) :

| Seuil | Fausses alertes | Dérives détectées |
|---|---|---|
| 30 % | 0 % | 31 % |
| **20 %** | **0 %** | **82 %** |

Ces fenêtres viennent du même jeu de données et se recoupent d'un tirage à l'autre : ce sont des ordres de
grandeur. Une fenêtre de plus de 100 lignes détecterait mieux, mais plus tard.

**Que vérifier avant de réentraîner ?** D'abord, que les nouvelles données sont justes. Ici, réentraîner serait
une faute : l'appareil est mal réglé, il faut le corriger. Ensuite, obtenir des étiquettes et mesurer si la
performance baisse vraiment. Une dérive ne prouve pas que le modèle est mauvais.
La [procédure d'alerte](alert_procedure.md) détaille chaque cas.

## 9. TP 7 : la chaîne complète

`python pipeline.py --approved-by "nom"` enchaîne : pipeline DVC, tests, enregistrement, validation, promotion,
déploiement et tests du service. Un échec arrête la suite. Si le déploiement échoue, l'ancien champion est
rétabli. Avec `--deploy compose`, la chaîne agit sur les conteneurs ; sans Docker, elle lance l'API localement.

| Checklist du cours | État |
|---|---|
| Données versionnées, prétraitement reproductible | Oui, `dvc.lock` et graines fixes |
| Entraînement, métriques, modèle versionné | Oui, DVC et MLflow |
| Tests réussis | Oui, à chaque push |
| API fonctionnelle, image construite | Oui, dans le workflow *Full Stack* |
| Configuration externalisée, secrets protégés | Oui, variables d'environnement ; aucun secret |
| Logs et métriques actifs | Oui |
| Documentation | Ce rapport, [model card](MODEL_CARD.md), [data card](DATA_CARD.md), [sécurité](SECURITY.md) |

**Niveau de maturité.** Selon l'échelle du cours : niveau 2 (CI/CD), avec une partie du niveau 3 (surveillance
et amélioration contrôlée). Il manque un environnement de production réel et une surveillance avec de vraies
étiquettes.

## 10. Architecture des données (cours 2)

| Décision | Choix | Pourquoi |
|---|---|---|
| Ingestion | ETL, en batch | Une source de 569 lignes, sans flux |
| Format | CSV | Lisible et suffisant à cette taille ; Parquet serait préférable pour de gros volumes |
| Orchestration | DVC | Dépendances et relance partielle, sans serveur à maintenir comme Airflow |
| Idempotence | Chaque étape réécrit sa sortie en entier | Une relance ne crée jamais de doublon |
| Kafka, Spark | Non utilisés | Aucun flux continu ni volume à distribuer |

## 11. Limites

1. **Peu de données.** 114 lignes de test : une seule erreur change l'accuracy de 0,9 point.
2. **Dérive simulée.** Le scénario est plausible mais inventé.
3. **Concept drift non détectable** sans étiquettes récentes.
4. **Pas d'authentification.** Le service ne doit pas sortir de `localhost` dans cet état.
5. **Alertes non envoyées.** Elles s'affichent dans Prometheus ; il manque Alertmanager.
6. **Latence mesurée avec un seul client.** Elle ne dit rien du comportement sous forte charge.
7. **Une vulnérabilité acceptée** dans Pillow, sans correctif disponible ([détails](SECURITY.md)).
