# Image légère Python 3.12 pour l'application Gradio AnonymAI
FROM python:3.12-slim

# Empêche Python d'écrire des fichiers .pyc et force l'affichage immédiat des logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# Installation de PyTorch CPU puis des dépendances du projet
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copie uniquement des fichiers nécessaires à l'inférence et à la baseline
COPY app.py .
COPY src/ ./src/
COPY data/processed/ ./data/processed/
COPY data/maison_train/ ./data/maison_train/

# Dossier prévu pour monter les poids CamemBERT (méthodes B et C)
RUN mkdir -p /app/models

EXPOSE 7860

CMD ["python", "app.py"]
