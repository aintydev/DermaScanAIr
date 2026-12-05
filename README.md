##DERMASCANAIR##


```text
DermaScanAIr/
├── README.md              # ce fichier
├── pyproject.toml         # dépendances (fastapi, scikit-learn, tensorflow, pillow...)
├── uv.lock                # versions figées
├── .venv/                 # créé par uv (non versionné)
├── .python-version        # Python utilisé par uv (3.13, comme l'image Docker)
├── Dockerfile             
├── docker-composer.yml    # orchestrateur des composants de l'application
├── .gitignore
├── run.sh                 # supprime la session docker en cours, build et le lance (FastAPI + Streamlit) 
├── api/
│   ├── __init__.py
│   ├── main.py            # routes FastAPI, chargement des modèles
│   ├── schemas.py         # schémas Pydantic (requêtes / réponses)
│   ├── model/
│   │   ├── __init__.py
│   │   └── models.py      # fonction pour gérer un modèle
│   └── preprocess/
│       ├── __init__.py
│       └── images.py      # image → tableau 28x28
├── front/
│   └── app.py             # Front Streamlit
├── models/
│   └── *.pth              # Modèles sauvegardés
├── notebooks/
│   └── *.py               # Notebooks de la formation, EDA en ML, Entrainements en DP
├── tests/
│   └── *.py               # Test unitaires
├── utils/
│   ├── __init__.py
│   ├── constants.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── train.py
│   └── xai.py              # utilitaires pour afficher comment voit le modèle sur une image
└── 

| Élément | Rôle |
|---|---|
| `api/main.py` | Routes `/health`, `/predict/text`, `/predict/image` |
| `api/schemas.py` | `TextRequest`, `TextResponse`, `ImageResponse` |
| `api/models/` | Création, chargement et prédiction de chaque modèle |
| `api/preprocess/` | Prétraitements séparés des modèles |
| `front/` | Interfaçage avec `Streamlit` |
```

##### ENTRAINEMENT
python src/train.py

#### EVALUEATION + METRIQUES
python src/evaluate.py


###################
## 1. Lancer le Backend FastAPI
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000

## 2. Frontend - Streamlit
streamlit run app_ui.py

## ou 3. lancer le main() pour 1. + 2.
python main.py

# DOCKERFILE
## Build
docker build -t dermascanair-app .

## Run the container
docker run -p 8000:8000 -p 8501:8501 dermascanair-app

## Avec docker-compose
## Arrêter et supprimer les conteneurs / réseaux créés :
docker compose down

# Pour lancer en arrière-plan afin de garder le terminal libre : 
docker compose up --build -d

# Lancer sans reconstruire l'image si pas de modifs :
docker compose up -d

# Voir les logs en temps réel (très utile pour débugger FastAPI / Streamlit) :
docker compose logs -f
# Etat des services
docker compose ps

## http://localhost:8501
```