# CPU inference image for the TF-IDF + LinearSVC complaint classifier.
# The model file is not in git: create it with `python src/final_models.py` (see README) before `docker build`.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_PATH=/app/models/tfidf_linearsvc.pkl
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/api.py src/api.py
COPY models/tfidf_linearsvc.pkl models/tfidf_linearsvc.json models/

# Run as an unprivileged user
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "--app-dir", "src", "api:app", "--host", "0.0.0.0", "--port", "8000"]
