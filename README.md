## DERMASCANAIR ###


```shell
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

######### Etapes de build d'une nouvelle version 
# 1. Pyproject.toml
version = "x.0.0"

# 2. Git
git add .
git commit -m "Release x.0.0"

git tag -a vx.0.0 -m "Commentaire"

git push origin main
git push origin vx.0.0

# 3. Build docker
./build.sh

```

