# Service image. Two targets:
#   service  the API with one model bundle copied in (local runs and CI)
#   lambda   the API and the AWS Lambda Web Adapter, without the bundle: on the first request
#            an instance fetches bundles/<BUNDLE>.tar.gz from the S3 bucket set in the function's
#            environment (PROPERTY_PRICE_BUNDLE_BUCKET) into /tmp (deployment)
# Build after `python -m property_price train` and `register`, passing the bundle folder name:
#   docker build --target service --build-arg BUNDLE=$(cat models/CHAMPION) -t property-price-service .

# The adapter image; the deploy workflow passes the same image through the ECR pull-through cache
# so that builds on shared CI runners do not depend on public ECR's anonymous download limit.
ARG ADAPTER_IMAGE=public.ecr.aws/awsguru/aws-lambda-adapter:1.0.1
FROM ${ADAPTER_IMAGE} AS adapter

FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install .

FROM base AS service
ARG BUNDLE
RUN test -n "$BUNDLE" || (echo "pass --build-arg BUNDLE=<models folder name>" && exit 1)
COPY models/${BUNDLE} /app/models/${BUNDLE}
ENV PROPERTY_PRICE_ROOT=/app PROPERTY_PRICE_BUNDLE=/app/models/${BUNDLE}
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "property_price.service:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS lambda
RUN pip install ".[aws]"
ARG BUNDLE
RUN test -n "$BUNDLE" || (echo "pass --build-arg BUNDLE=<bundle version>" && exit 1)
COPY --from=adapter /lambda-adapter /opt/extensions/lambda-adapter
# Importing the libraries takes longer than Lambda's 10 s init window on a new instance; with
# async init the adapter ends init at 9.8 s and finishes the readiness check in the first request,
# instead of Lambda restarting the init.
ENV PROPERTY_PRICE_ROOT=/app PROPERTY_PRICE_BUNDLE_VERSION=${BUNDLE} \
    AWS_LWA_PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/health AWS_LWA_ASYNC_INIT=true
USER app
CMD ["uvicorn", "property_price.service:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
