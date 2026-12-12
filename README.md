## DERMASCANAIR 

Application DermaScanAIr a pour objectif d'analyser automatiquement des photographies de nævus mélanocytaires (grains de beauté) et de lésions cutanées afin d'en évaluer le niveau de risque potentiel.

Cette assistance à la décision a pour vocation de faciliter le travail des dermatologues en leur permettant de prioriser l'analyse des dossiers les plus sensibles. Toutefois, la solution ne se substituera en aucun cas à l'expertise médicale : le praticien conservera l'entière responsabilité de l'interprétation des résultats, de leur validation et de l'établissement du diagnostic final.

Une interface en Streamlit est proposée à travers une adresse en localhost ou déployable avec docker sur un hébergeur.
Une solution de FastAPI pour exposer les endpoints des services de l'application.

L'arborescence du projet est le suivant :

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
│   └── *.pth              # Modèles sauvegardés non chargés sur github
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
```

| Élément | Rôle |
|:---|:---|
| `api/main.py` | Routes `/`, `/config`, `/predict/binaire`, `/predict/multi` |
| `api/schemas.py` | `BinaryclassResponse`, `MulticlassResponse` |
| `api/model/models.py` | get_models, load_multiclass_model, predict_binaryclass, predict_multiclass |
| `api/preprocess/` | Prétraitements séparés des modèles : train_transform, strong_train_transform, val_transform |
| `front/app.py` | Interfaçage avec `Streamlit` |


```shell
###################
## 1. Lancer le Backend FastAPI
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

## 2. Frontend - Streamlit
streamlit run front/app.py --server.port 8501 --server.address 127.0.0.1

###################
## Tout en un : Lancer avec docker
./run.sh

## http://localhost:8501
```
