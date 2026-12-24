"""Вариант сервиса для Kubernetes: сервер стартует сразу, модель загружается в фоне.

Файл модели лежит на PVC и появляется там только после Job model-download. Пока его нет,
/v2/health/live отвечает 200, а /v2/health/ready и остальные пути отвечают 503. Поэтому
реплика ждёт модель без перезапусков и переходит в Ready только после её загрузки.
"""

import asyncio
import logging
import os
import socket

from fastapi.responses import JSONResponse

from app.features import FeatureStore
from app.main import SERVER_VERSION, create_app, load_model

RETRY_SECONDS = 2
log = logging.getLogger("uvicorn.error")


class Service:
    """ASGI-приложение, которое после загрузки модели передаёт запросы в FastAPI."""

    def __init__(self):
        self._app = None
        self._infer_path = None
        self._features = FeatureStore.from_env()

    async def _load(self) -> None:
        while True:
            try:
                model = await asyncio.to_thread(load_model)
                break
            except Exception as exc:
                log.warning("модель не загружена, повтор через %s с: %s", RETRY_SECONDS, exc)
                await asyncio.sleep(RETRY_SECONDS)

        app = create_app(model, self._features)

        # Имя модели входит в пути протокола и меняется вместе с ConfigMap,
        # а /metadata и /infer остаются на месте.
        @app.get("/metadata", summary="Service Metadata")
        async def metadata() -> dict:
            return {
                "model_name": model.name,
                "model_version": model.version,
                "model_path": os.environ.get("MODEL_PATH"),
                "service_version": SERVER_VERSION,
                "feature_store": self._features is not None,
                "pod": socket.gethostname(),
            }

        self._infer_path = f"/v2/models/{model.name}/infer"
        self._app = app
        log.info("модель %s загружена, версия сервиса %s", model.name, SERVER_VERSION)

    async def _lifespan(self, receive, send) -> None:
        await receive()
        loading = asyncio.create_task(self._load())
        await send({"type": "lifespan.startup.complete"})
        await receive()
        loading.cancel()
        if self._features is not None:
            await self._features.close()
        await send({"type": "lifespan.shutdown.complete"})

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif self._app is not None:
            if scope.get("path") == "/infer":
                raw = self._infer_path.encode()
                scope = {**scope, "path": self._infer_path, "raw_path": raw}
            await self._app(scope, receive, send)
        elif scope["type"] == "http":
            if scope["path"] == "/v2/health/live":
                response = JSONResponse({"live": True})
            elif scope["path"] == "/v2/health/ready":
                response = JSONResponse({"live": True, "ready": False}, 503)
            else:
                response = JSONResponse({"error": "model is loading"}, 503)
            await response(scope, receive, send)


def app() -> Service:
    """Фабрика для uvicorn --factory."""
    return Service()
