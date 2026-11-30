#!/usr/bin/env bash
# Store GEMINI_API_KEY in .env without showing it on screen or saving it in shell history.
#
#   bash scripts/set_gemini_key.sh
#   bash scripts/set_gemini_key.sh --clipboard   (macOS: copy the key first)
#
# The key is read with `read -s` (hidden input), written to .env with permissions 600,
# and only its length is printed. .env is listed in .gitignore.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || cp .env.example .env

clean() { printf '%s' "$1" | tr -d '[:space:]"'"'"; }

KEY=""
if [ "${1:-}" = "--clipboard" ]; then
  # macOS: read the key that is on the clipboard (copy it first); nothing is printed
  KEY="$(clean "$(pbpaste)")"
  [ -n "$KEY" ] || { echo "The clipboard is empty. Copy the key first, then run this again." >&2; exit 1; }
else
  # drop anything already typed or pasted before the prompt (e.g. a stray Enter)
  while IFS= read -rs -t 1 _junk 2>/dev/null; do :; done
  for attempt in 1 2 3; do
    printf "Paste your Gemini API key (input is hidden), then press Enter: "
    IFS= read -rs KEY || true
    echo
    KEY="$(clean "$KEY")"
    [ -n "$KEY" ] && break
    echo "Nothing was received. Paste with Cmd+V, then press Enter once." >&2
  done
  if [ -z "$KEY" ]; then
    echo "No key entered; .env unchanged. Alternative: copy the key, then run: bash scripts/set_gemini_key.sh --clipboard" >&2
    exit 1
  fi
fi
case "$KEY" in
  AIza*) ;;
  *) echo "Warning: Gemini API keys usually start with 'AIza'. Check that you copied the whole key." >&2 ;;
esac

# rewrite .env: drop old GEMINI_API_KEY lines, append the new one (the key goes through the
# environment, never through command-line arguments, so it does not appear in `ps`)
umask 077
tmp="$(mktemp .env.XXXXXX)"
grep -v '^[[:space:]]*\(export[[:space:]]\+\)\?GEMINI_API_KEY[[:space:]]*=' .env > "$tmp" || true
GEMINI_KEY_VALUE="$KEY" awk 'BEGIN { print "GEMINI_API_KEY=" ENVIRON["GEMINI_KEY_VALUE"] }' >> "$tmp"
mv "$tmp" .env
chmod 600 .env
unset KEY

# make sure LLM_PROVIDER is gemini and has no inline comment
if grep -q '^LLM_PROVIDER=' .env; then
  sed -i.bak 's/^LLM_PROVIDER=.*/LLM_PROVIDER=gemini/' .env && rm -f .env.bak
else
  echo "LLM_PROVIDER=gemini" >> .env
fi

echo "Saved to .env (permissions 600). Checking what Python reads:"
if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
PYTHONPATH=src "$PY" -c "from opsagent import config; config.load_env(); print(' ', config.key_status())" \
  || echo "  (could not run the check; activate .venv and run it again)"
