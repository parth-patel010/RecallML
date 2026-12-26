#!/usr/bin/env bash
# Audits an honest and a leaky demo deletion in the container, offline, and checks the gate's answers.
#   docker/smoke_test.sh [image]
set -euo pipefail
export RECALLML_IMAGE="${1:-recallml}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export RECALLML_KEYS="$tmp/keys"
cd "$tmp"
run="$repo/docker/run.sh"
fail() { echo "FAILED: $1"; exit 1; }

in_image() { docker run --rm --user "$(id -u):$(id -g)" -v "$tmp:/work" -v "$repo/examples:/ex:ro" --entrypoint python "$@"; }
if in_image --network none "$RECALLML_IMAGE" -c "import socket; socket.create_connection(('1.1.1.1', 443), 3)" 2>/dev/null
then fail "the container can reach the network"; fi
in_image --network none "$RECALLML_IMAGE" /ex/make_demo.py demo          # same scikit-learn version as the audit
"$run" keygen
for m in good leaky; do
  "$run" audit --model-before demo/before.joblib --model-after "demo/after_$m.joblib" --reference demo/reference.joblib \
    --data demo/train.csv --holdout demo/holdout.csv --forget-ids demo/forget_ids.csv --shadows 32 --out "audits/$m"
done
"$run" gate audits/good/certificate.json --max-lira-gap 0.05 || fail "the honest deletion did not pass"
code=0; "$run" gate audits/leaky/certificate.json --max-lira-gap 0.05 || code=$?
[ "$code" = 1 ] || fail "the leaky deletion got exit code $code instead of 1"
sed -i 's/leakage_detected/no_detectable_leakage/' audits/leaky/certificate.json
if "$run" verify audits/leaky/certificate.json; then fail "an edited certificate was accepted"; fi
echo "OK: offline audit, signing, gate and tamper check work in $RECALLML_IMAGE"
