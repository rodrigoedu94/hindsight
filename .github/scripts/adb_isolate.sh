#!/usr/bin/env bash
# Run candidate builds and imports without the runner workspace, token, Docker socket or command files.
set -euo pipefail
node=$(dirname "$(readlink -f "$(command -v node)")")
STATE=$(realpath "$STATE")
python_root=$(uv python dir)
sandbox=(bwrap --unshare-all --share-net --die-with-parent --new-session --clearenv
  --cap-drop ALL
  --ro-bind /usr /usr --ro-bind /etc /etc --symlink usr/bin /bin --symlink usr/lib /lib
  --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp
  --ro-bind "$python_root" "$python_root" --ro-bind "$(dirname "$node")" "$(dirname "$node")"
  --ro-bind "$STATE-venv" "$STATE-venv"
  --ro-bind "$PWD/.github/scripts" /harness
  --setenv HOME /tmp --setenv PATH "$node:/usr/bin:/bin" --setenv LANG C.UTF-8
  --setenv NEXT_TELEMETRY_DISABLED 1)
build="$RUNNER_TEMP/client-build"
if [[ $1 == build ]]; then
  # On Ubuntu /etc/resolv.conf can point outside /etc. Expose only its target to npm.
  resolver=$(realpath /etc/resolv.conf)
  sandbox+=(--ro-bind "$resolver" "$resolver")
  cp -a candidate "$build"
  "${sandbox[@]}" --bind "$build" /candidate --chdir /candidate bash -ec '
    npm ci --ignore-scripts --no-audit --no-fund --workspace=hindsight-clients/typescript --workspace=hindsight-control-plane
    npm run build --workspace=hindsight-control-plane'
  exit
fi

# Never mount the checkout over the harness. Only overlay application packages, not pytest config or hooks.
mount_package() {
  local source="$1/$2"
  test -d "$source" && test "$(realpath "$source")" = "$source" || exit 1
  sandbox+=(--ro-bind "$source" "$PWD/$2")
}
api="$PWD/hindsight-api-slim"
sandbox+=(--ro-bind "$api" "$api")
mount_package "$PWD/candidate" hindsight-api-slim/hindsight_api
if [[ "$SUITE" == canary ]]; then
  sandbox+=(--ro-bind "$PWD/previous/hindsight-api-slim" /previous --setenv ADB_BASELINE /previous)
  for sdk in hindsight_client hindsight_client_api; do
    mount_package "$PWD/candidate" "hindsight-clients/python/$sdk"
  done
  for output in hindsight-clients/typescript hindsight-control-plane/standalone node_modules; do
    mount_package "$build" "$output"
  done
fi
git show "$ADB_SHA:hindsight-api-slim/tests/atp_cases.json" > "$RUNNER_TEMP/cases.json"
"${sandbox[@]}" \
  --ro-bind "$RUNNER_TEMP/cases.json" "$api/tests/atp_cases.json" \
  --ro-bind "$STATE" /adb --chdir "$api" --setenv ADB_FREE_STATE /adb \
  --setenv PYTHONPATH "$api" --setenv ADB_SHA "$ADB_SHA" \
  --setenv ADB_RESULT /dev/stdout "$STATE-venv/bin/python" -B /harness/adb_suite.py "$SUITE"
