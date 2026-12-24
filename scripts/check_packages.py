"""Проверяет, что в окружении только разрешенные пакеты и их зависимости.

    docker run --rm -i <image> python - < scripts/check_packages.py
"""

import re
from importlib.metadata import distributions

ALLOWED = {"fastapi", "uvicorn", "grpcio", "onnx", "safetensors"}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


installed = {norm(d.metadata["Name"]): d for d in distributions()}
reachable, queue = set(), [n for n in ALLOWED if n in installed]
while queue:
    name = queue.pop()
    if name in reachable:
        continue
    reachable.add(name)
    for req in installed[name].requires or []:
        dep = norm(re.match(r"[\w.-]+", req)[0])
        if "extra ==" not in req and dep in installed:
            queue.append(dep)

for name in sorted(installed):
    print(f"{name}=={installed[name].version}")
extra = set(installed) - reachable
if extra:
    raise SystemExit(f"Лишние пакеты: {sorted(extra)}")
