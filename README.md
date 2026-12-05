##DERMASCANAIR##


```text
DermaScanAIr/
├── README.md              # ce fichier
├── pyproject.toml         # dépendances (fastapi, scikit-learn, tensorflow, pillow...)
├── uv.lock                # versions figées
├── .python-version        # Python utilisé par uv (3.13, comme l'image Docker)
├── Dockerfile             
├── docker-composer.yml    # orchestrateur des composants de l'application
├── .dockerignore
├── run.sh                 # supprime la session docker en cours, build et le lance (FastAPI + Streamlit) 
├── app/
│   ├── __init__.py
│   ├── main.py            # routes FastAPI, chargement des modèles
│   ├── schemas.py         # schémas Pydantic (requêtes / réponses)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── text_model.py  # TF-IDF + LogisticRegression
│   │   └── image_model.py # CNN Keras MNIST
│   └── preprocess/
│       ├── __init__.py
│       ├── text.py        # nettoyage du texte
│       └── image.py       # image → tableau 28x28
├── examples/examples/     # images de test (2.png, 4.png, 5.png, mnist_examples.png)
├── .venv/                 # créé par uv (non versionné)
└── image_model.keras      # généré au 1er lancement (non versionné)

| Élément | Rôle |
|---|---|
| `app/main.py` | Routes `/health`, `/predict/text`, `/predict/image` |
| `app/schemas.py` | `TextRequest`, `TextResponse`, `ImageResponse` |
| `app/models/` | Création, chargement et prédiction de chaque modèle |
| `app/preprocess/` | Prétraitements séparés des modèles |
| `examples/` | Images pour tester `/predict/image` |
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