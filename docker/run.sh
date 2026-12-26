#!/usr/bin/env bash
# Run recallml in the container with networking off and nothing writable except the two mounts:
#   docker/run.sh audit --model-before before.joblib ... --out audits/req_0042
# Paths are relative to the current directory. RECALLML_IMAGE picks the image, RECALLML_KEYS the key directory.
set -euo pipefail
keys="${RECALLML_KEYS:-$HOME/.recallml}"
mkdir -p "$keys"
exec docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" -v "$PWD:/work" -v "$keys:/keys" ${RECALLML_DOCKER_ARGS:-} \
  "${RECALLML_IMAGE:-recallml}" "$@"
