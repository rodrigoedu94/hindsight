# Sourced by start-api.sh and start-worker.sh from the checkout root.
#
# A checkout's .env is optional: settings every checkout shares can come from the shell.
# Without HINDSIGHT_API_DATABASE_URL, each checkout (git worktree) gets a database of its own:
# its own embedded Postgres, data in .local-db/dev of the checkout. The API and the worker of
# one checkout share it; two checkouts never do. Removing the checkout removes the database.
if [ -f .env ]; then
  echo "Loading environment from .env"
  set -a
  source .env
  set +a
fi

if [ -z "${HINDSIGHT_API_DATABASE_URL:-}" ]; then
  _checkout=$(pwd -P)
  _slug=$(printf %s "${_checkout##*/}" | tr -c 'A-Za-z0-9-' '-' | cut -c1-30)
  _hash=$(printf %s "$_checkout" | shasum -a 256 | cut -c1-6)
  export HINDSIGHT_API_DATABASE_URL="pg0://hindsight-dev-$_slug-$_hash?data_dir=$_checkout/.local-db/dev"
  echo "Database: local embedded pg0"
  unset _checkout _slug _hash
else
  echo "Database: configured via HINDSIGHT_API_DATABASE_URL"
fi

# First free port from $1 up, so several checkouts can run at once. The port is also
# claimed (a folder holding this script's pid) until the script exits: the API opens it only
# after loading its models, and a checkout starting meanwhile would otherwise pick it too.
# Claims are checked/reclaimed under flock when available; claims without a valid numeric
# pid are left untouched so concurrent creators are never deleted.
DEV_PORTS_DIR="$HOME/.hindsight/dev-ports"
free_port_from() {
  local port=$1
  local owner_pid pid_file pid_tmp can_reclaim=0
  mkdir -p "$DEV_PORTS_DIR"
  if [ "${_HINDSIGHT_PORT_LOCKED:-0}" -eq 0 ] && command -v flock >/dev/null 2>&1; then
    (
      flock -x 9 || exit 1
      _HINDSIGHT_PORT_LOCKED=1 free_port_from "$port"
    ) 9>"$DEV_PORTS_DIR/.lock"
    return $?
  fi
  if [ "${_HINDSIGHT_PORT_LOCKED:-0}" -eq 1 ]; then
    can_reclaim=1
  fi
  while :; do
    if ! lsof -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
      if mkdir "$DEV_PORTS_DIR/$port" 2>/dev/null; then
        pid_file="$DEV_PORTS_DIR/$port/pid"
        pid_tmp="$DEV_PORTS_DIR/$port/.pid.$$"
        if printf '%s\n' "$$" > "$pid_tmp" && mv -f "$pid_tmp" "$pid_file"; then
          echo "$port"
          return 0
        fi
        rm -rf "$DEV_PORTS_DIR/$port"
        return 1
      fi
      owner_pid=$(cat "$DEV_PORTS_DIR/$port/pid" 2>/dev/null || true)
      if [ "$can_reclaim" -eq 1 ] && [[ "$owner_pid" =~ ^[1-9][0-9]*$ ]] && ! kill -0 "$owner_pid" 2>/dev/null; then
        rm -rf "$DEV_PORTS_DIR/$port"
        continue
      fi
    fi
    port=$((port + 1))
  done
}
