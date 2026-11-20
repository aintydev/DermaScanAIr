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
### après une modification
docker compose down
docker compose build
docker compose up -d


## http://localhost:8501
```