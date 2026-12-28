#!/bin/zsh
set -eu
cd "${0:A:h}/.."
export NORTH_DATA=$(mktemp -d /tmp/north-interface.XXXXXX)
: "${NORTH_TEST_IMAGE:?Set NORTH_TEST_IMAGE to a local car photograph}"
export NORTH_TEST_IMAGE="${NORTH_TEST_IMAGE:A}"
.venv/bin/python -u studio.py > "$NORTH_DATA/url" 2>"$NORTH_DATA/errors.log" &
PID=$!
trap 'kill $PID' EXIT
for i in {1..150}; do
    [[ -s "$NORTH_DATA/url" ]] && break
    sleep .2
done
"${PLAYWRIGHT_PYTHON:-python3}" -u tests/ui.py
