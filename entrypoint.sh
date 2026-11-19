#!/bin/bash

# 1. Lance FastAPI en interne sur le port 8000
uvicorn api.app:app --host 0.0.0.0 --port 8000 &

# 2. Petite pause pour laisser le modèle charger
sleep 3

# 3. Start Streamlit frontend in the foreground on port 8501
streamlit run /app/api/app_ui.py --server.port=8501 --server.address=0.0.0.0