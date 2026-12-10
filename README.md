# VeriClaim Hackathon

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

> **Livrables Team Nexora AI (`BRANCH_Nexora-Ai`) :**
> - **Video de demonstration :** [Regarder la demo VeriClaim sur Google Drive](https://drive.google.com/file/d/1AE0M0Ed6Cj8JQWnHhTrH4cpUdHhsWehH/view?usp=sharing)
> - **Rapport technique PDF :** [docs/VeriClaim_Nexora_AI_Hackathon_Report.pdf](docs/VeriClaim_Nexora_AI_Hackathon_Report.pdf)
> - **Lancement Windows :** [WINDOWS_SETUP.md](WINDOWS_SETUP.md) / [`start_windows.bat`](start_windows.bat)

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
BRIEF.md                 Sujet et objectifs
ARCHITECTURE.md          Architecture cible et flux de demo
DATASETS.md              Donnees autorisees et regles de confidentialite
EVALUATION.md            Mesures et grille de notation
SUBMISSION.md            Checklist de rendu des equipes
EVALUATOR_GUIDE.md       Procedure de notation commune
contracts/               Contrats JSON de l'interface entre agents
data/sample-claim/       Dossier synthetique de demonstration
data/synthetic-dataset/  Cas, polices et contrat synthetiques
data/vehide/             Instructions pour le dataset image principal
```

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.

---

## Prototype Team Nexora-Ai — Installation & Lancement

### Prerequis et installation (`uv`, Python 3.12)

> **Utilisateurs Windows (erreur `4551` / `.venv` bloque / Python `3.14`) :** suivez le guide dedie [WINDOWS_SETUP.md](WINDOWS_SETUP.md) ou lancez directement `start_windows.bat` avec un interpreteur systeme signe Python `3.12`/`3.13`.

```bash
cp .env.example .env
uv python install 3.12
uv sync --dev
# Optionnel uniquement si vous lancez l'interface Next.js secondaire (`serve-ui`) :
# npm --prefix frontend install && npm --prefix frontend run build
```

### Activation optionnelle de `FreeLLMAPI` (LLM + Vision + Audio + Embeddings gratuits)

1. Demarrer la passerelle locale `freellmapi` sur le port `3001`.
2. Configurer `.env` dans ce projet (ne jamais commiter `.env`) :
   ```dotenv
   LLM_API_BASE=http://127.0.0.1:3001/v1
   LLM_API_KEY=votre-cle-unifiee-freellmapi
   LLM_MODEL=auto
   VERICLAIM_OFFLINE_MODE=false
   ```
3. Verifier la passerelle :
   ```bash
   uv run vericlaim probe-llm
   ```
Sans `FreeLLMAPI` actif, toute la chaine fonctionne en mode deterministe offline.

### Commandes CLI principales

```bash
# 1. Executer le dossier de demonstration (CLM-DEMO-001)
uv run vericlaim run-demo --offline

# 2. Executer les 4 cas obligatoires (CLM-SYN-001..004) et generer results/example-decision.json
uv run vericlaim run-synthetic --offline --write-example

# 3. Lancer le banc d'evaluation v2.0 (27 cas + OCR + RAG 25 clauses + export JSON/MD/PDF)
uv run vericlaim eval --offline --export

# 4. Evaluer l'agent de vision sur VehiDE + controles negatifs (test verrouille)
uv run vericlaim eval-vehide --split test --limit 0 --export --offline

# 5. Lancer FastAPI + interface francaise 360° active (web/index.html) sur http://127.0.0.1:8000
uv run vericlaim serve-api

# (Optionnel legacy) Lancer l'ancien serveur Next.js sur http://127.0.0.1:3000
# uv run vericlaim serve-ui

# 6. Tests automatises et qualite de code (pytest + ruff + mypy)
uv run pytest
uv run ruff check src tests scripts
uv run mypy src
```

Pour l'architecture complete et la passation equipe, voir [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md), [docs/ARCHITECTURE_NEXORA.md](docs/ARCHITECTURE_NEXORA.md) et [docs/SOUTENANCE_GUIDE.md](docs/SOUTENANCE_GUIDE.md).

### Moteur Vision Locale (`YOLO11s-seg` ONNX Runtime CPU)

- **Modele actif :** `models/yolo11s_seg/model.onnx` (Epoch 43/45, `640x640`, verification SHA-256 au demarrage, licence GNU AGPL-3.0).
- **Fallback leger optionnel :** `VERICLAIM_VISION_BACKEND=yolo_det` (`artifacts/training_review/exported_model/model.onnx`) ou `VERICLAIM_LOCAL_VISION=false` pour mode degrade sans modele local.
- **Calibration par classe (`models/yolo11s_seg/vision_thresholds.json`) :** seuils optimises strictement sur `VehiDE val` (`1 161` images valides, `seed=42`) + demi-lot `dev` de controles propres (`18` vehicules intacts) ; la classe `scratch` et les images sans detection sont orientees en revue humaine (`Clause C-03`).
- **Integrite perceptuelle :** empreintes `SHA-256` et `pHash` (64 bits) stockees dans `SQLiteClaimStore` pour detecter la reutilisation de photos entre dossiers (`VERICLAIM_PHASH_HAMMING_THRESHOLD=6`).
- **Evaluation verrouillee :** les resultats vision sur le jeu `VehiDE test` et les controles negatifs propres sont exportes dans `results/vision_eval_report.json` et `results/vision_eval_report.md`.

### Interface Demo 360° Connectee (`web/index.html`)

- **Demarrage unique :** `uv run vericlaim serve-api` sert automatiquement [`web/index.html`](web/index.html) sur `http://127.0.0.1:8000/` avec l'API REST.
- **Fonctionnalites connectees :** execution en direct des cas synthetiques `CAS 01..04` (`POST /claims/run-fixture/{id}` + perturbations), depot d'un nouveau dossier multimodal avec images/PDF/audio (`POST /claims/upload`), superposition des masques et boites `YOLO11s-seg` dans `AUDIT PREUVES`, navigation 3D sur les zones detectees, decision de revision humaine (`POST /review/{id}`) et telechargement du rapport PDF (`/eval/report/pdf`).