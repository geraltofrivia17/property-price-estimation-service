# Service image. Train first (python -m property_price all) so models/current exists.
FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir .
COPY models/current ./models/current
ENV PROPERTY_PRICE_ROOT=/app PROPERTY_PRICE_MODEL=/app/models/current
EXPOSE 8000
CMD ["uvicorn", "property_price.service:app", "--host", "0.0.0.0", "--port", "8000"]
