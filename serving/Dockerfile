FROM python:3.11-slim
WORKDIR /app

COPY requirements-agents.txt ./requirements-agents.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-agents.txt fastapi uvicorn

COPY core ./core
COPY serving ./serving

ENV MODEL_URI=""
EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
