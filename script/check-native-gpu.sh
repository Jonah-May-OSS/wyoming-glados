#!/usr/bin/env bash
# Use the hosted image build outputs directly on a Linux GPU runner.
set -euo pipefail
root="$(realpath "${1:?expected extracted artifact directory}")"
cd "$root"
tar -xzf builder.tar.gz
chmod +x glados-native benchmark
export LD_LIBRARY_PATH="$root/opt/glados/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ESPEAK_DATA_PATH="$root/opt/espeak/share"
export MODELS_DIR="$root/models" VOICE_NAME=glados SPEAKER=p2 STREAMING=true
mkdir "$MODELS_DIR"
./usr/local/bin/prepare
./usr/local/bin/prepare --local 2>&1 | tee reuse.log
grep -F 'Reusing ' reuse.log
./glados-native --uri tcp://127.0.0.1:10201 >server.log 2>&1 &
pid=$!
cleanup() {
  kill "$pid" 2>/dev/null || true
  wait "$pid" || true
  cat server.log
}
trap cleanup EXIT
for i in {1..90}; do
  if grep -q 'Server started and listening' server.log; then break; fi
  kill -0 "$pid"
  sleep 1
done
grep -F 'Loading verified plans for glados, speaker id 2' server.log
./benchmark --check --repeats 1
