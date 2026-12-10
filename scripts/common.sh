ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
THIRD="$ROOT/third_party"
CKPT="$ROOT/checkpoints"
ENVS="$THIRD/envs"
mkdir -p "$THIRD" "$CKPT" "$ENVS"

clone() {
    local url=$1 destination=$2 commit=$3
    if [ ! -d "$destination/.git" ]; then
        git clone "$url" "$destination"
    fi
    if ! git -C "$destination" checkout --quiet "$commit" 2>/dev/null; then
        git -C "$destination" fetch --quiet origin
        git -C "$destination" checkout --quiet "$commit"
    fi
}

conda_env() {
    local prefix=$1
    shift
    if [ ! -f "$prefix/conda-meta/.complete" ]; then
        rm -rf "$prefix"
        conda create -y -p "$prefix" "$@"
        touch "$prefix/conda-meta/.complete"
    fi
}

fetch() {
    local url=$1 destination=$2
    if [ ! -s "$destination" ]; then
        mkdir -p "$(dirname "$destination")"
        curl -fL --retry 3 -A "Mozilla/5.0" -o "$destination.part" "$url"
        mv "$destination.part" "$destination"
    fi
}
