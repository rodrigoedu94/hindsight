#!/bin/bash
# Regression tests for scripts/dev/checkout-env.sh:
# - Never print HINDSIGHT_API_DATABASE_URL (DSN or credentials)
# - Never delete concurrent or pid-less port claims
# - Serialize stale claim reclamation under flock without races

set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/dev/checkout-env.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

mkdir -p "$TMP/home" "$TMP/checkout" "$TMP/bin" "$TMP/noflock-bin"

cat > "$TMP/bin/lsof" <<'EOF'
#!/bin/sh
exit 1
EOF
chmod +x "$TMP/bin/lsof"

# Minimal PATH without flock for fallback test.
for tool in bash shasum cat mkdir mv rm printf tr cut pwd dirname kill lsof; do
  target="$(command -v "$tool" || true)"
  if [ -n "$target" ]; then
    ln -sf "$target" "$TMP/noflock-bin/$tool"
  fi
done

# 1. Explicit DSN with credentials must not be printed, but must be exported.
secret_dsn="postgresql://alice:super-secret-pass@db.internal:5432/hindsight?sslmode=require"
printf 'HINDSIGHT_API_DATABASE_URL=%s\n' "$secret_dsn" > "$TMP/checkout/.env"
out="$(
  cd "$TMP/checkout"
  env -i HOME="$TMP/home" PATH="$TMP/bin:/usr/bin:/bin" bash -c '
    set -euo pipefail
    source "$1"
    [ "$HINDSIGHT_API_DATABASE_URL" = "$2" ] || exit 42
  ' _ "$SCRIPT" "$secret_dsn" 2>&1
)" || fail "explicit DSN was not preserved or sourcing failed"
case "$out" in
  *"$secret_dsn"*|*"super-secret-pass"*|*"alice:"*) fail "stdout/stderr leaked DSN or credentials: $out" ;;
esac
rm -f "$TMP/checkout/.env"

# 2. Generated local pg0 DSN must not be printed, but must be exported.
out="$(
  cd "$TMP/checkout"
  env -i HOME="$TMP/home" PATH="$TMP/bin:/usr/bin:/bin" bash -c '
    set -euo pipefail
    source "$1"
    case "$HINDSIGHT_API_DATABASE_URL" in
      pg0://*) ;;
      *) exit 43 ;;
    esac
  ' _ "$SCRIPT" 2>&1
)" || fail "local pg0 DSN was not generated or sourcing failed"
case "$out" in
  *"pg0://"*) fail "stdout/stderr leaked generated pg0 DSN: $out" ;;
esac

# 3. Missing, empty, non-numeric, and zero pid claims must not be deleted.
ports_dir="$TMP/home/.hindsight/dev-ports"
mkdir -p "$ports_dir/9100" "$ports_dir/9101" "$ports_dir/9102" "$ports_dir/9103"
: > "$ports_dir/9101/pid"
printf 'not-a-pid\n' > "$ports_dir/9102/pid"
printf '0\n' > "$ports_dir/9103/pid"

picked="$(
  cd "$TMP/checkout"
  env -i HOME="$TMP/home" PATH="$TMP/bin:/usr/bin:/bin" bash -c '
    set -euo pipefail
    source "$1" >/dev/null
    PORT=$(free_port_from 9100)
    printf "%s:%s\n" "$PORT" "$$"
  ' _ "$SCRIPT"
)"
port="${picked%%:*}"
caller_pid="${picked##*:}"
[ "$port" = "9104" ] || fail "expected port 9104, got $port"
for p in 9100 9101 9102 9103; do
  [ -d "$ports_dir/$p" ] || fail "claim dir $p was deleted unexpectedly"
done
[ "$(cat "$ports_dir/9104/pid")" = "$caller_pid" ] || fail "expected caller pid $caller_pid in claim 9104"
rm -rf "$ports_dir/9104"

# 4. Stale dead numeric pid is reclaimed under flock.
dead_pid="$(bash -c 'echo $$')"
if PATH="$TMP/bin:/usr/bin:/bin" command -v flock >/dev/null 2>&1; then
  mkdir -p "$ports_dir/9110"
  printf '%s\n' "$dead_pid" > "$ports_dir/9110/pid"
  picked="$(
    cd "$TMP/checkout"
    env -i HOME="$TMP/home" PATH="$TMP/bin:/usr/bin:/bin" bash -c '
      set -euo pipefail
      source "$1" >/dev/null
      PORT=$(free_port_from 9110)
      printf "%s:%s\n" "$PORT" "$$"
    ' _ "$SCRIPT"
  )"
  port="${picked%%:*}"
  caller_pid="${picked##*:}"
  [ "$port" = "9110" ] || fail "expected stale port 9110 to be reclaimed, got $port"
  [ "$(cat "$ports_dir/9110/pid")" = "$caller_pid" ] || fail "expected reclaimed pid $caller_pid"
  rm -rf "$ports_dir/9110"
else
  echo "SKIP: stale claim reclamation requires flock"
fi

# 5. Without flock, stale claims are skipped instead of risking ABA deletion.
mkdir -p "$ports_dir/9120" "$ports_dir/9121"
printf '%s\n' "$dead_pid" > "$ports_dir/9120/pid"
port="$(
  cd "$TMP/checkout"
  env -i HOME="$TMP/home" PATH="$TMP/noflock-bin" bash -c '
    set -euo pipefail
    source "$1" >/dev/null
    free_port_from 9120
  ' _ "$SCRIPT"
)"
[ "$port" = "9122" ] || fail "expected no-flock fallback to pick 9122, got $port"
[ -d "$ports_dir/9120" ] || fail "no-flock fallback deleted stale claim 9120"
[ -d "$ports_dir/9121" ] || fail "no-flock fallback deleted pid-less claim 9121"
rm -rf "$ports_dir/9120" "$ports_dir/9121" "$ports_dir/9122"

# 6. Concurrent claims (including seeded stale dead pid) produce unique intact claims.
mkdir -p "$ports_dir/9200"
printf '%s\n' "$dead_pid" > "$ports_dir/9200/pid"
results="$TMP/results"
ready="$TMP/ready"
done_dir="$TMP/done"
mkdir -p "$results" "$ready" "$done_dir"
go_file="$TMP/go"
release_file="$TMP/release"
workers=()
cleanup_workers() {
  for pid in "${workers[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  rm -rf "$TMP"
}
trap cleanup_workers EXIT

await_markers() {
  local dir=$1 deadline=$((SECONDS + 30)) i
  for i in "${!workers[@]}"; do
    while [ ! -f "$dir/$((i + 1))" ]; do
      kill -0 "${workers[$i]}" 2>/dev/null || fail "worker $((i + 1)) exited before ${dir##*/}"
      (( SECONDS < deadline )) || fail "timeout waiting for worker $((i + 1)) at ${dir##*/}"
      sleep 0.02
    done
  done
}

for i in $(seq 1 16); do
  (
    cd "$TMP/checkout"
    exec env -i HOME="$TMP/home" PATH="$TMP/bin:/usr/bin:/bin" bash -c '
      set -euo pipefail
      source "$1" >/dev/null
      : > "$2/$3"
      while [ ! -f "$4" ]; do sleep 0.02; done
      PORT=$(free_port_from 9200)
      printf "%s\n" "$PORT" > "$5/$3"
      : > "$6/$3"
      while [ ! -f "$7" ]; do sleep 0.02; done
      [ -f "$DEV_PORTS_DIR/$PORT/pid" ] || exit 44
      [ "$(cat "$DEV_PORTS_DIR/$PORT/pid")" = "$$" ] || exit 45
    ' _ "$SCRIPT" "$ready" "$i" "$go_file" "$results" "$done_dir" "$release_file"
  ) &
  workers+=("$!")
done
await_markers "$ready"
: > "$go_file"
await_markers "$done_dir"
: > "$release_file"
for i in "${!workers[@]}"; do
  wait "${workers[$i]}" || fail "worker $((i + 1)) exited with status $?"
  unset 'workers[i]'
done
trap 'rm -rf "$TMP"' EXIT

unique_count="$(cat "$results"/* | sort -u | wc -l | tr -d ' ')"
total_count="$(cat "$results"/* | wc -l | tr -d ' ')"
[ "$total_count" = "16" ] && [ "$unique_count" = "16" ] || fail "expected 16 unique concurrent ports, got $unique_count/$total_count"

echo "PASS: checkout-env.sh tests passed"
