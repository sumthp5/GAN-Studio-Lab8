FROM python:3.12-slim

WORKDIR /app

COPY requirements-web.txt .

RUN pip install --no-cache-dir -r requirements-web.txt

COPY web/ ./web/
COPY models/dcgan.onnx ./models/dcgan.onnx

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "web/app.py", "--server.address=0.0.0.0", "--server.port=8501"]