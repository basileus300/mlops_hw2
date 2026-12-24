# mnist-oip

Сервис распознавания рукописных цифр по [Open Inference Protocol V2](https://github.com/kserve/open-inference-protocol) (REST).

Модель: [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12), ONNX, 26 КБ. Скачивается при сборке образа с зафиксированного коммита.

## Запуск

```bash
docker run --rm -p 8080:8080 ghcr.io/basileus300/mlops_hw2:latest
```

Собрать локально: `docker build -t mnist-oip .`

Пример запроса:

```bash
python3 - <<'PY' | curl -s localhost:8080/v2/models/mnist-12/infer -H 'Content-Type: application/json' -d @-
import json
print(json.dumps({"id": "42", "inputs": [{"name": "Input3", "shape": [1, 1, 28, 28],
                                          "datatype": "FP32", "data": [0.0] * 784}]}))
PY
```

Вход: изображение 28x28, белая цифра на черном фоне, значения от 0 до 1. Выход: 10 логитов, индекс максимума и есть цифра.

## Эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2/health/live`, `/v2/health/ready` | Пробы |
| GET | `/v2` | Метаданные сервера |
| GET | `/v2/models` | Список моделей (расширение протокола) |
| GET | `/v2/models/mnist-12[/versions/1]` | Сигнатура модели |
| GET | `/v2/models/mnist-12[/versions/1]/ready` | Готовность модели |
| POST | `/v2/models/mnist-12[/versions/1]/infer` | Инференс |

Схема: `/openapi.json`, Swagger UI: `/docs`.

## Решения

- **Инференс без onnxruntime.** Его нет в списке разрешенных зависимостей, поэтому граф исполняет `onnx.reference`. Медленные Conv и MaxPool заменены numpy-версиями (`app/ops.py`): 0,7 мс вместо 7,6 мс на запрос. Тест сверяет их с эталоном.
- **Схема строится из модели.** Имя, форма, тип и диапазон чисел попадают в OpenAPI, поэтому фаззер видит те же ограничения, которые проверяет сервис.
- **Ошибки в формате протокола**, `{"error": "..."}`: 400 для неверного запроса, 404 для неизвестной модели, 413 для тела больше 1 МиБ.
- **NaN, Infinity и числа вне FP32 отклоняются.** Если допустимый вход переполнит вычисления, выход насыщается до границ FP32.
- **Батч не поддерживается**: форма входа модели фиксирована, `[1, 1, 28, 28]`.

## Kubernetes (ДЗ2)

Манифесты в [`k8s/`](k8s), параметры проверки в [`check.yaml`](check.yaml). Образы: `ghcr.io/basileus300/mlops_hw2:2.0.0` и `2.1.0`, код один, различается версия в метаданных: `versions` в `/v2/models/mnist-12` и `service_version` в `/metadata`. Модели в этих образах нет, она лежит на PVC.

Нужны права администратора кластера (`kubectl auth can-i '*' '*' --all-namespaces` отвечает `yes`), класс хранилища по умолчанию и metrics-server для HPA.

```bash
kubectl create namespace hw2
kubectl apply -n hw2 -f k8s/
kubectl rollout status -n hw2 deployment/inference
kubectl port-forward -n hw2 service/inference 8080:8080
```

Во втором терминале:

```bash
curl -s localhost:8080/metadata
curl -s localhost:8080/infer -d @examples/infer.json            # на картинке цифра 7
curl -s localhost:8080/infer -d @examples/infer-by-entity.json  # признаки из базы
```

Проверка чекером курса запускается из корня репозитория. С `-no-upload` он не отправляет результат и не тратит попытку:

```bash
hw2 -manifests -no-upload
```

Своя проверка тех же пунктов, она же идёт в CI: `bash scripts/check_k8s.sh`.

| Объект | Как устроен |
|---|---|
| Deployment `inference` | 2 реплики, образ с фиксированной версией, 200m-1 CPU, 192-384 МиБ |
| Service `inference` | ClusterIP, порт 8080 |
| ConfigMap `inference-config` | `MODEL_NAME` и `MODEL_PATH`. После изменения нужен `kubectl rollout restart deployment/inference` |
| Job `model-download` | Скачивает модель с Hugging Face, сверяет SHA-256 и кладёт на PVC. Готовый файл повторно не скачивает |
| PVC `inference-data` | В репликах смонтирован `readOnly` |
| HPA `inference` | От 2 до 3 реплик, цель 50% CPU от requests |
| Secret `inference-db` | Временный логин и пароль. Их читают и база, и сервис |
| Deployment `inference-db` | PostgreSQL с таблицей `features(entity_id, pixels)` |

- **Пробы.** Сервер отвечает сразу, модель загружается в фоне. `/v2/health/live` не зависит от модели, `/v2/health/ready` до её загрузки отвечает 503.
- **Стабильные пути.** Имя модели входит в пути протокола и меняется вместе с `MODEL_NAME`. Поэтому есть ещё `/metadata` и `/infer`.
- **Признаки из базы.** С `parameters.entity_id` вход модели берётся из базы, а тензор из `inputs` нужен, только если такого объекта в базе нет. Источник виден в ответе, в поле `features_source`.
- **Округление.** Логиты округляются до трёх знаков (`OUTPUT_DECIMALS`), потому что последние знаки float32 зависят от процессора, а чекер сравнивает ответ точно.
- **Реплики на одной ноде.** Том `ReadWriteOnce` подключается только к одной ноде, поэтому реплики держит вместе `podAffinity`. Для отказоустойчивости нужен том `ReadWriteMany`.

Обновление и откат:

```bash
kubectl set image -n hw2 deployment/inference inference=ghcr.io/basileus300/mlops_hw2:2.1.0
kubectl rollout undo -n hw2 deployment/inference
```

Изменение признаков: `demo` из семёрки становится единицей, и ответ модели меняется.

```bash
kubectl exec -n hw2 deployment/inference-db -- psql -U inference -d features -c \
  "UPDATE features SET pixels = (SELECT pixels FROM features WHERE entity_id = 'digit-1') WHERE entity_id = 'demo'"
```

## CI/CD

`.github/workflows/ci.yml`: тесты, сборка, проверка размера и пакетов, запуск с лимитами 4 CPU и 16 ГБ, фаззинг, нагрузочный тест, публикация в GHCR вместе с SBOM. В pull request публикации нет.

`.github/workflows/hw2.yml` (ветка `hw2`): тесты, сборка обеих версий для Kubernetes, `scripts/check_k8s.sh` в кластере kind и публикация. `latest` этот workflow не меняет.

## Разработка

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python scripts/load_test.py --url http://localhost:8080
```

Нагрузочный тест: [docs/load-test.md](docs/load-test.md).
