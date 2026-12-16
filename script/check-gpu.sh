#!/usr/bin/env bash
# Build an isolated pair. Do not bind host ports or mount production caches.
set -euo pipefail
id="glados-test-${GITHUB_RUN_ID:-local}-$$"
cleanup() {
  docker logs "$id" 2>&1 || true
  docker rm -f "$id" >/dev/null 2>&1 || true
  docker volume rm "$id" >/dev/null 2>&1 || true
  docker image rm "$id:builder" "$id:runtime" "$id:benchmark" >/dev/null 2>&1 || true
}
trap cleanup EXIT
for target in builder runtime benchmark; do
  docker build -f docker/Dockerfile --target "$target" -t "$id:$target" .
done
docker volume create "$id"
docker run --rm --gpus all -v "$id:/usr/src/models" "$id:builder"
docker run --rm --gpus all -v "$id:/usr/src/models:ro" "$id:builder" --local
docker run -d --name "$id" --gpus all -v "$id:/usr/src/models:ro" "$id:runtime"
for i in {1..90}; do
  if docker logs "$id" 2>&1 | grep -q 'Server started and listening'; then break; fi
  test "$(docker inspect -f '{{.State.Running}}' "$id")" = true
  sleep 1
done
docker logs "$id" 2>&1 | grep -F 'Loading verified plans for glados, speaker id 2'
docker run --rm --network "container:$id" "$id:benchmark" --check --repeats 1
