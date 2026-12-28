#!/bin/sh
set -eu

fail() {
    echo "Install failed: $*" >&2
    exit 1
}

command -v uv >/dev/null || fail "uv is required. Install uv and retry."
cd "$(dirname "$0")"

# Allow room for scikit-learn, NumPy, SciPy, lint tools and the uv cache.
minimum_mib=1024
storage=
for base in "$HOME/goinfre" "$HOME"; do
    [ -d "$base" ] && [ -w "$base" ] || continue
    free_kib=$(df -Pk "$base" | awk 'NR == 2 {print $4}')
    [ "${free_kib:-0}" -ge "$((minimum_mib * 1024))" ] || continue
    if mkdir -p "$base/.rag-42" && [ -w "$base/.rag-42" ]; then
        storage="$base/.rag-42"
        break
    fi
done
[ -n "$storage" ] || fail "Need $minimum_mib MiB free in writable ~/goinfre or HOME."

# Separate checkouts may have different lockfiles. Share only the uv cache.
checkout=$(pwd -P | sha256sum | cut -c1-16)
environment="$storage/venv-$checkout"
if [ -L .venv ]; then
    case "$(readlink .venv)" in
        "$HOME/goinfre/.rag-42/venv-$checkout"|"$HOME/.rag-42/venv-$checkout") ;;
        *) fail "An unrelated .venv link already exists. Leaving it unchanged." ;;
    esac
elif [ -e .venv ]; then
    [ -f .venv/pyvenv.cfg ] || fail ".venv is not a Python environment."
    if [ -e .venv.local ] || [ -L .venv.local ]; then
        fail "Cannot preserve .venv because .venv.local already exists."
    fi
fi

echo "Installing into $environment"
export UV_PROJECT_ENVIRONMENT="$environment"
export UV_CACHE_DIR="$storage/uv-cache"
export UV_PYTHON_INSTALL_DIR="$storage/python"
uv sync --locked
"$environment/bin/python" --version

# Expose the synced environment to subsequent plain uv commands.
if [ -d .venv ] && [ ! -L .venv ]; then
    mv .venv .venv.local
    echo "Previous environment preserved in .venv.local"
fi
if [ ! -L .venv ] || [ "$(readlink .venv)" != "$environment" ]; then
    ln -sfnT "$environment" .venv
fi
