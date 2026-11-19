# Use a lightweight Python base image
FROM python:3.13-slim

# Installer le binaire uv depuis l'image officielle d'Astral
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory inside the container
WORKDIR /app

# Éviter la génération de fichiers .pyc
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for image processing (OpenCV/PIL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copier uniquement les fichiers de configuration du projet pour profiter du cache Docker
COPY pyproject.toml uv.lock* ./

# Synchroniser et installer les dépendances dans un environnement virtuel local (.venv)
# L'option --no-install-project évite d'installer le propre code source à cette étape
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

 # S'assurer que le path utilise l'environnement virtuel par défaut
ENV PATH="/app/.venv/bin:$PATH"

# Copy the rest of your project code (src/, api/, notebooks/, weights/, app_ui.py, etc.)
COPY entrypoint.sh .

# Make the entrypoint script executable
RUN sed -i 's/\r$//' entrypoint.sh && chmod +x entrypoint.sh

# Copier le reste du code de votre application (le dossier src, etc.)
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY assets/ ./assets/

# Définir le chemin de recherche Python (très important pour éviter le ModuleNotFoundError)
ENV PYTHONPATH=/app

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Set the entrypoint to run our orchestration script
ENTRYPOINT ["./entrypoint.sh"]