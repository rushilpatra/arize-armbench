#!/bin/zsh
# Launch from Finder or an existing Terminal. Never persist credentials.
set -eu
cd "${0:A:h}"
umask 077
mode=smoke
if [[ "${1:-}" == --full ]]; then
  mode=full
  print "Full benchmark. Total cap USD ${CAP_USD:-60}. Completed decisions will be reused."
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p work
for tool in ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { print "Missing $tool. Install FFmpeg with brew install ffmpeg."; exit 1; }
done
if [[ ! -x .venv/bin/python ]]; then
  if command -v python3.11 >/dev/null; then python3.11 -m venv .venv
  else python3 -m venv .venv
  fi
fi
source .venv/bin/activate
without_keys() {
  env -u OPENAI_API_KEY -u ARIZE_SPACE_ID -u ARIZE_API_KEY "$@"
}
print "Installing project dependencies…"
without_keys python -m pip install --disable-pip-version-check -q -r requirements.txt
without_keys python -c 'from phoenix.client import Client; from arize import ArizeClient; from bench.ax import AXExporter'
if [[ "$mode" == full ]]; then
  without_keys python -c 'from bench.study import require_smoke; require_smoke()'
fi

phoenix_ready() {
  curl -fsS --max-time 3 http://127.0.0.1:6006/healthz >/dev/null 2>&1
}
server_pid=''
stop_local_server() {
  if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; fi
}
trap stop_local_server EXIT
if ! phoenix_ready; then
  print 'Setting up the local Phoenix server in its own environment…'
  [[ -x work/phoenix-env/bin/python ]] || without_keys python -m venv work/phoenix-env
  without_keys work/phoenix-env/bin/python -m pip install --disable-pip-version-check -q -r requirements-phoenix.txt
  print 'Starting local Phoenix…'
  env -u OPENAI_API_KEY -u ARIZE_SPACE_ID -u ARIZE_API_KEY PHOENIX_HOST=127.0.0.1 PHOENIX_PORT=6006 work/phoenix-env/bin/phoenix serve >work/phoenix-server.log 2>&1 &
  server_pid=$!
  for attempt in {1..120}; do
    phoenix_ready && break
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 1
  done
  phoenix_ready || { print 'Phoenix failed to start. Check work/phoenix-server.log.'; exit 1; }
fi
open http://localhost:6006
print "Checking the main archive and local clips. The first download is bounded to ${PREFIX_MIB:-4096} MiB plus metadata."
without_keys python -m bench acquire
open work/index.html
keys=(ARIZE_SPACE_ID ARIZE_API_KEY)
if [[ "$mode" == smoke ]] && without_keys python -c 'from bench.study import cached_smoke, load, MAN; raise SystemExit(0 if cached_smoke(next(c for c in load(MAN)["clips"] if c["split"]=="train")) else 1)'; then
  print "Saved smoke verdict found. Reusing it without an OpenAI call."
else
  keys=(OPENAI_API_KEY "${keys[@]}")
fi
for key in "${keys[@]}"; do
  if [[ -z "${(P)key:-}" ]]; then
    [[ -t 0 ]] || { print "Missing $key. Launch from Terminal or Finder."; exit 1; }
    read -rs "value?$key (hidden): "
    print
    [[ -n "$value" ]] || { print "Missing $key."; exit 1; }
    export "$key=$value"
    unset value
  fi
done
if [[ "$mode" == full ]]; then
  print 'Running development, checking its cost projection, then running held-out clips.'
else
  print 'Checking the smoke run in Phoenix and AX. The full benchmark will stay paused.'
fi
if ! python -u -m bench "$mode"; then
  without_keys python -m bench report
  print 'Run stopped. Saved results are in work/index.html.'
  exit 1
fi
unset OPENAI_API_KEY ARIZE_API_KEY ARIZE_SPACE_ID
open work/index.html
if [[ "$mode" == full ]]; then
  print 'Review the comparison in work/index.html and the counts in work/test-paired.csv.'
else
  print 'Review the clip, usage, Phoenix experiment and AX trace above.'
fi
if [[ -n "$server_pid" ]]; then
  print 'Leave this window open for Phoenix. Press Return when finished to stop the server.'
  read -r
fi
