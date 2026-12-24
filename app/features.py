"""База признаков: PostgreSQL, таблица features(entity_id, pixels)."""

import asyncio
import os

QUERY = "SELECT pixels FROM features WHERE entity_id = $1"
TIMEOUT = 3


class FeatureStoreError(Exception):
    """База недоступна или отклонила запрос."""


class FeatureStore:
    def __init__(self, **connection):
        self._connection = connection
        self._pool = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_env(cls) -> "FeatureStore | None":
        """Без DB_HOST сервис работает как раньше, только с тензором в запросе."""
        if not os.environ.get("DB_HOST"):
            return None
        return cls(
            host=os.environ["DB_HOST"],
            port=int(os.environ.get("DB_PORT", "5432")),
            database=os.environ["DB_NAME"],
            user=os.environ["DB_USER"],
            password=os.environ["DB_PASSWORD"],
        )

    async def _get_pool(self):
        # Пул создаётся при первом запросе: без базы инференс по тензору должен работать.
        async with self._lock:
            if self._pool is None:
                import asyncpg

                self._pool = await asyncpg.create_pool(
                    min_size=0, max_size=4, timeout=TIMEOUT, command_timeout=TIMEOUT,
                    **self._connection,
                )
        return self._pool

    async def get(self, entity_id: str) -> list[float] | None:
        import asyncpg

        try:
            pool = await self._get_pool()
            return await pool.fetchval(QUERY, entity_id, timeout=TIMEOUT)
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError) as exc:
            # Тип ошибки без текста: в тексте бывают адрес и имя пользователя.
            raise FeatureStoreError(f"feature store error: {type(exc).__name__}") from exc

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
