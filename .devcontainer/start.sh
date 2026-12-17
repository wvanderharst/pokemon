#!/usr/bin/env bash
# Starts the bot in a GitHub Codespace and prints the address to play at.
# Runs each time the codespace is opened; a bot that is already running is left alone.
cd "$(dirname "$0")/.."
PORT=8000
URL="https://${CODESPACE_NAME:-localhost}-$PORT.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"

show_url() {
  echo
  echo "Play at: $URL"
  echo "  (on a phone too). Pick a name, import a team in the Teambuilder, then"
  echo "  find the user vgcbot and challenge it. Teams: data/teams_regmd.txt"
  echo
}

if pgrep -f "vgcbot.play" >/dev/null; then
  echo "The bot is already running."
  show_url
  exit 0
fi
if [ ! -x .venv/bin/python ]; then
  echo "Setup has not finished. Run: TORCH_CUDA=cpu bash setup.sh   and then: bash .devcontainer/start.sh"
  exit 1
fi

.venv/bin/python -m vgcbot.play --port "$PORT" &
BOT=$!
until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  kill -0 "$BOT" 2>/dev/null || { echo "The bot stopped; see the messages above."; exit 1; }
  sleep 1
done
# Showdown's client (on psim.us) can only reach a public port.
if [ -n "${CODESPACE_NAME:-}" ] && ! gh codespace ports visibility "$PORT:public" -c "$CODESPACE_NAME" >/dev/null 2>&1; then
  echo "Make the port public by hand: Ports tab > right-click (or long-press) port $PORT > Port Visibility > Public."
fi
show_url
wait "$BOT"
