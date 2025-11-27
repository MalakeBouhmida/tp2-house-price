FROM python:3.10-slim

WORKDIR /app

# ⚠ corriger l'orthographe du fichier
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app.py train_model.py ./
COPY models ./models
COPY data ./data

RUN mkdir -p plots
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

EXPOSE 7860

CMD ["python", "app.py"]
