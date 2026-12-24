#!/usr/bin/env bash
# Проверяет все пункты ДЗ2 во временном namespace текущего кластера и удаляет его.
#
#   bash scripts/check_k8s.sh              все проверки, 5-7 минут
#   SKIP_HPA=1 bash scripts/check_k8s.sh   без нагрузки, 2-3 минуты
set -uo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1  # Git Bash не должен переделывать пути вида /metadata

NS=inference-check-$RANDOM
K8S_DIR=${K8S_DIR:-k8s}
V2_IMAGE=$(sed -n 's/^updateImage: *//p' check.yaml | tr -d '\r')
UPDATE_SQL="UPDATE features SET pixels = (SELECT pixels FROM features WHERE entity_id = 'digit-1') WHERE entity_id = 'demo'"
passed=0 failed=0 pf=

k() { kubectl -n "$NS" "$@"; }
ok() { echo "  OK    $1"; passed=$((passed + 1)); }
bad() { echo "  FAIL  $1"; failed=$((failed + 1)); }
check() { local name=$1; shift; if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi; }
equal() { if [ "$2" = "$3" ]; then ok "$1: $2"; else bad "$1: получено '$2', ожидалось '$3'"; fi; }

cleanup() {
  [ -n "$pf" ] && kill "$pf" 2>/dev/null
  if [ "$failed" -gt 0 ]; then
    k get pods,job,pvc,hpa; k get events --sort-by=.lastTimestamp | tail -15
    k logs deploy/inference --tail=15; k logs job/model-download --tail=10
  fi
  kubectl delete namespace "$NS" --wait=false >/dev/null 2>&1
}
trap cleanup EXIT

# HTTP-запрос из самого Pod: call <pod> <путь> [файл с телом запроса]
CLIENT='
import sys, urllib.request as u
url, body = sys.argv[1], sys.stdin.buffer.read()
print(u.urlopen(u.Request(url, body or None), timeout=10).read().decode())'
call() { k exec -i "$1" -- python -c "$CLIENT" "http://127.0.0.1:8080$2" <"${3:-/dev/null}"; }
field() { sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p"; }
digit() { sed 's/.*"data": *\[//; s/\].*//' | tr ',' '\n' |
  awk 'NR == 1 || $1 + 0 > max { max = $1 + 0; i = NR - 1 } END { print i }'; }
ready_pods() { k get pods -l app=inference --field-selector=status.phase=Running \
  -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.metadata.deletionTimestamp}{"\n"}{end}' |
  awk 'NF == 1 { print $1 }'; }
rollout() { k rollout status deploy/inference --timeout=180s >/dev/null; }
# Старые Pod завершаются после rollout, поэтому ждём, пока останутся только новые.
settle() { rollout; for _ in $(seq 30); do [ "$(k get pods -l app=inference --no-headers | wc -l)" -eq "${1:-2}" ] && return; sleep 2; done; }
replicas() { k get deploy inference -o jsonpath='{.status.readyReplicas}'; }
wait_replicas() { for _ in $(seq "$2"); do [ "$(replicas)" = "$1" ] && return; sleep 5; done; return 1; }

echo "Кластер: $(kubectl config current-context), namespace: $NS"
if [ "$(kubectl auth can-i '*' '*' --all-namespaces 2>/dev/null)" = yes ]; then
  ok "права администратора кластера"
else
  bad "права администратора кластера"
fi

echo "1. Deployment, версия образа, ресурсы"
kubectl create namespace "$NS" >/dev/null || exit 1
k apply -f "$K8S_DIR/" >/dev/null || { bad "kubectl apply"; exit 1; }
check "Job model-download завершён" k wait --for=condition=complete job/model-download --timeout=240s
check "Deployment развёрнут" rollout
settle
equal "готовых реплик" "$(replicas)" 2
image=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].image}')
case $image in *:latest) bad "версия образа не зафиксирована" ;; *:*) ok "образ $image" ;; *) bad "у образа нет тега" ;; esac
resources=$(k get deploy inference -o jsonpath='{range .spec.template.spec.containers[0].resources}{.requests.cpu} {.requests.memory} {.limits.cpu} {.limits.memory}{end}')
equal "заданных requests и limits" "$(echo "$resources" | wc -w | tr -d ' ')" 4

echo "2. Service"
dns=$(k run dns-check --image="$image" --restart=Never --rm -i --quiet --command -- \
  python -c "$CLIENT" http://inference:8080/metadata </dev/null 2>/dev/null)
equal "имя модели по DNS из отдельного Pod" "$(echo "$dns" | field model_name)" mnist-12
port=$((20000 + RANDOM % 10000))
kubectl -n "$NS" port-forward svc/inference "$port:8080" >/dev/null 2>&1 & pf=$!
sleep 3
equal "метаданные через port-forward" "$(curl -s "localhost:$port/metadata" | field model_name)" mnist-12
equal "ответ модели через port-forward" "$(curl -s "localhost:$port/infer" --data-binary @examples/infer.json | digit)" 7
kill $pf; wait $pf 2>/dev/null; pf=

echo "3. ConfigMap"
k patch configmap inference-config -p '{"data":{"MODEL_NAME":"renamed-model"}}' >/dev/null
k rollout restart deploy/inference >/dev/null; settle
for pod in $(ready_pods); do
  equal "новое имя в $pod" "$(call "$pod" /metadata | field model_name)" renamed-model
done
k patch configmap inference-config -p '{"data":{"MODEL_NAME":"mnist-12"}}' >/dev/null
k rollout restart deploy/inference >/dev/null; settle

echo "4. PVC"
stamp='import os; s = os.stat(os.environ["MODEL_PATH"]); print(s.st_ino, s.st_mtime_ns)'
before=
for pod in $(ready_pods); do
  equal "инференс в $pod" "$(call "$pod" /infer examples/infer.json | digit)" 7
  before=$(k exec "$pod" -- python -c "$stamp")
  message=$(k exec "$pod" -- sh -c 'touch "$(dirname "$MODEL_PATH")/x"' 2>&1)
  case $message in *Read-only*) ok "том в $pod только для чтения" ;; *) bad "том в $pod доступен для записи" ;; esac
done

echo "5. Пробы и восстановление"
probes=$(k get deploy inference -o jsonpath='{.spec.template.spec.containers[0].readinessProbe.httpGet.path} {.spec.template.spec.containers[0].livenessProbe.httpGet.path}')
equal "пробы" "$probes" "/v2/health/ready /v2/health/live"
victim=$(ready_pods | head -1)
k delete pod "$victim" >/dev/null; settle
equal "готовых реплик после удаления Pod" "$(replicas)" 2
new=$(k get pods -l app=inference --sort-by=.metadata.creationTimestamp -o name | tail -1 | sed 's|pod/||')
equal "новый Pod видит тот же файл" "$(k exec "$new" -- python -c "$stamp")" "$before"
equal "запусков Job" "$(k get job model-download -o jsonpath='{.status.succeeded}')" 1
equal "инференс в новом Pod" "$(call "$new" /infer examples/infer.json | digit)" 7

echo "6. Обновление и откат"
versions() { for pod in $(ready_pods); do call "$pod" /metadata | field service_version; done | sort -u | tr '\n' ' '; }
equal "до обновления" "$(versions)" "2.0.0 "
k set image deploy/inference inference="$V2_IMAGE" >/dev/null; settle
equal "после обновления" "$(versions)" "2.1.0 "
k rollout undo deploy/inference >/dev/null; settle
equal "после отката" "$(versions)" "2.0.0 "

echo "8. База признаков"
check "база готова" k rollout status deploy/inference-db --timeout=120s
pod=$(ready_pods | head -1)
equal "ответ для entity_id=demo" "$(call "$pod" /infer examples/infer-by-entity.json | digit)" 7
k exec deploy/inference-db -- sh -c 'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "$1"' sh "$UPDATE_SQL"
equal "ответ после изменения признаков" "$(call "$pod" /infer examples/infer-by-entity.json | digit)" 1
# Новый пароль получают и база, и сервис: значит, он действительно приходит из Secret.
k patch secret inference-db -p '{"stringData":{"DB_PASSWORD":"another-temporary"}}' >/dev/null
k rollout restart deploy/inference-db >/dev/null; k rollout status deploy/inference-db --timeout=120s >/dev/null
if call "$pod" /infer examples/infer-by-entity.json >/dev/null 2>&1; then
  bad "старый пароль всё ещё подходит"
else
  ok "со старым паролем база не отвечает"
fi
k rollout restart deploy/inference >/dev/null; settle
equal "ответ с новым паролем из Secret" "$(call "$(ready_pods | head -1)" /infer examples/infer-by-entity.json | digit)" 7

if [ -z "${SKIP_HPA:-}" ]; then
  echo "7. HPA"
  for _ in $(seq 24); do
    [ -n "$(k get hpa inference -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')" ] && break
    sleep 5
  done
  equal "реплик без нагрузки" "$(replicas)" 2
  k run load --image="$image" --restart=Never -i --quiet --command -- \
    python - --url http://inference:8080 --concurrency 16 --duration 90 <scripts/load_test.py >/dev/null 2>&1 &
  load=$!
  if wait_replicas 3 24; then ok "под нагрузкой 3 реплики"; else bad "HPA не увеличил число реплик"; fi
  if wait $load; then ok "под нагрузкой нет ошибок"; else bad "под нагрузкой были ошибки"; k logs load | tail -4; fi
  if wait_replicas 2 60; then ok "после нагрузки 2 реплики"; else bad "HPA не вернул 2 реплики"; fi
  restarts=$(k get pods -l app=inference -o jsonpath='{range .items[*]}{.status.containerStatuses[0].restartCount}{"\n"}{end}' | awk '{ n += $1 } END { print n + 0 }')
  equal "перезапусков под нагрузкой" "$restarts" 0
fi

echo; echo "Пройдено: $passed, ошибок: $failed"
[ "$failed" -eq 0 ]
