"""Загрузка модели на том: python -m app.download. Запускает Job model-download.

Файл с верной контрольной суммой повторно не скачивается. Новый файл появляется под
именем MODEL_PATH целиком: реплики не увидят недокачанную модель.
"""

import hashlib
import os
import urllib.request
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    target = Path(os.environ["MODEL_PATH"])
    url, expected = os.environ["MODEL_URL"], os.environ["MODEL_SHA256"]

    if target.exists() and sha256(target.read_bytes()) == expected:
        print(f"{target} уже на томе, загрузка не нужна")
        return

    print(f"Скачиваю {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if sha256(data) != expected:
        raise SystemExit(f"Контрольная сумма не совпала: {sha256(data)}, нужна {expected}")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_bytes(data)
    partial.chmod(0o444)
    os.replace(partial, target)
    print(f"Готово: {target}, {len(data)} байт, sha256 {expected}")


if __name__ == "__main__":
    main()
