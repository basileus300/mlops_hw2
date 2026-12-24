# syntax=docker/dockerfile:1

# Два образа из одного кода:
#   docker build -t mnist-oip .                                          модель внутри (ДЗ1)
#   docker build --target k8s --build-arg APP_VERSION=2.0.0 -t ... .     модель на PVC (ДЗ2)

# Модель: https://huggingface.co/onnxmodelzoo/mnist-12, ревизия зафиксирована коммитом.
FROM scratch AS model
ADD --chmod=444 https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx /mnist-12.onnx

FROM python:3.13-slim AS deps
COPY requirements.txt .
RUN python -m venv --without-pip /venv \
    && pip --python /venv/bin/python install --no-cache-dir -r requirements.txt

FROM deps AS deps-k8s
COPY requirements-k8s.txt .
RUN pip --python /venv/bin/python install --no-cache-dir -r requirements-k8s.txt

FROM python:3.13-slim AS runtime
# pip в рантайме не нужен и только добавил бы лишнюю запись в SBOM.
RUN pip uninstall -y pip && useradd --system --uid 10001 app
WORKDIR /srv
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    MODEL_NAME=mnist-12 \
    MODEL_VERSION=1
EXPOSE 8080

# Модели в образе нет: её кладёт на том Job model-download, путь задаёт ConfigMap.
# Один процесс на Pod: масштабируют реплики, а readiness относится ко всему Pod.
FROM runtime AS k8s
COPY --from=deps-k8s /venv /venv
COPY app /srv/app
ARG APP_VERSION=2.0.0
ENV PYTHONDONTWRITEBYTECODE=1 \
    APP_VERSION=$APP_VERSION \
    MODEL_VERSION=$APP_VERSION \
    OUTPUT_DECIMALS=3
USER 10001
CMD ["uvicorn", "app.k8s:app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]

# Последняя стадия собирается по умолчанию, это образ ДЗ1.
FROM runtime
COPY --from=deps /venv /venv
COPY --from=model /mnist-12.onnx /model/mnist-12.onnx
COPY app /srv/app
ENV MODEL_PATH=/model/mnist-12.onnx
USER 10001
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2)"]
# Один поток BLAS на процесс: параллельность дают 4 воркера на 4 CPU.
CMD ["uvicorn", "app.main:app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--workers", "4", "--no-access-log"]
