#!/usr/bin/env bash
# Usage: source /path/to/X2Studio/env.sh
export X2STUDIO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${ISAACLAB_ROOT:-}" ]; then
    _sibling_isaaclab="$(dirname -- "$X2STUDIO_ROOT")/isaaclab3_1"
    if [ -d "$_sibling_isaaclab" ]; then
        export ISAACLAB_ROOT="$_sibling_isaaclab"
    else
        export ISAACLAB_ROOT="$HOME/isaaclab3_1"
    fi
    unset _sibling_isaaclab
fi

if [ -f "$ISAACLAB_ROOT/activate.sh" ]; then
    # shellcheck disable=SC1091
    source "$ISAACLAB_ROOT/activate.sh"
elif [ -f "$ISAACLAB_ROOT/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$ISAACLAB_ROOT/.venv/bin/activate"
else
    echo "Error: IsaacLab v3.1.0 venv not found at $ISAACLAB_ROOT" >&2
    return 1 2>/dev/null || exit 1
fi
