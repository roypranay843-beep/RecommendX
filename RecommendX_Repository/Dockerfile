FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine.py app.py index.html ./
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
