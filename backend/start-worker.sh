#!/bin/sh
set -eu

is_supported_python() {
    command -v "$1" >/dev/null 2>&1 &&
        "$1" -I -S -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) and sys.version_info.major == 3 else 1)' >/dev/null 2>&1
}

if [ -n "${SPCUDA_PYTHON:-}" ]; then
    if ! is_supported_python "$SPCUDA_PYTHON"; then
        echo "SPCUDA_PYTHON must identify a working Python 3.8 or newer interpreter." >&2
        exit 1
    fi
    interpreter=$SPCUDA_PYTHON
else
    interpreter=
    for candidate in python3 python; do
        if is_supported_python "$candidate"; then
            interpreter=$candidate
            break
        fi
    done
    if [ -z "$interpreter" ]; then
        echo "Python 3.8 or newer is required; neither python3 nor python is usable." >&2
        exit 1
    fi
fi

exec "$interpreter" "$(dirname "$0")/deploy.py" "$@"
