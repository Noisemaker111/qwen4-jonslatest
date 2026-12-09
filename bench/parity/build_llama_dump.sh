#!/usr/bin/env bash
# Builds bench/parity/llama_dump.cpp as llama.cpp's own example target (CPU build on the VPS):
#   bash build_llama_dump.sh /srv/qwen4/llama.cpp
set -euo pipefail
LCPP="${1:?llama.cpp tree}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$LCPP/examples/parity-dump"
cp "$HERE/llama_dump.cpp" "$LCPP/examples/parity-dump/llama_dump.cpp"
cat > "$LCPP/examples/parity-dump/CMakeLists.txt" <<'EOF'
set(TARGET llama-parity-dump)
add_executable(${TARGET} llama_dump.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
EOF
grep -q "parity-dump" "$LCPP/examples/CMakeLists.txt" || echo "add_subdirectory(parity-dump)" >> "$LCPP/examples/CMakeLists.txt"
cmake -S "$LCPP" -B "$LCPP/build" >/dev/null
nice -n 10 cmake --build "$LCPP/build" --target llama-parity-dump -j 6
