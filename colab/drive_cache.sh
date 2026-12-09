#!/bin/bash
# Shared Google Drive cache helper for Colab VMs (cuts 30-40 min setup/Hessian dumps to ~30s).
# Usage on Colab (after `colab drivemount -s <session> /content/drive`):
#   source /content/drive_cache.sh
#   drive_cache_pull /content/models/OBL_Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf models/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
#   drive_cache_push /content/hdump_obl hdump_obl_65k
set -euo pipefail

DRIVE_CACHE_ROOT="${DRIVE_CACHE_ROOT:-/content/drive/MyDrive/qwen4_cache}"

drive_cache_available() {
    [ -d "/content/drive/MyDrive" ]
}

drive_cache_pull() {
    local dst="$1" rel="$2"
    drive_cache_available || return 1
    local src="${DRIVE_CACHE_ROOT}/${rel}"
    if [ -f "$src" ] && [ -s "$src" ]; then
        mkdir -p "$(dirname "$dst")"
        echo "[drive_cache] pull file ${rel} -> ${dst}"
        cp -f "$src" "$dst"
        return 0
    elif [ -d "$src" ] && [ -n "$(ls -A "$src" 2>/dev/null)" ]; then
        mkdir -p "$dst"
        echo "[drive_cache] pull dir ${rel} -> ${dst}"
        cp -rf "${src}/." "$dst/"
        return 0
    fi
    return 1
}

drive_cache_push() {
    local src="$1" rel="$2"
    drive_cache_available || return 0
    local dst="${DRIVE_CACHE_ROOT}/${rel}"
    mkdir -p "$(dirname "$dst")"
    if [ -f "$src" ] && [ -s "$src" ]; then
        echo "[drive_cache] push file ${src} -> ${rel}"
        cp -f "$src" "${dst}.tmp" && mv -f "${dst}.tmp" "$dst"
    elif [ -d "$src" ] && [ -n "$(ls -A "$src" 2>/dev/null)" ]; then
        mkdir -p "$dst"
        echo "[drive_cache] push dir ${src} -> ${rel}"
        cp -rf "${src}/." "$dst/"
    fi
}
