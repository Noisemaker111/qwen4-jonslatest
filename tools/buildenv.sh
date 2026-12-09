# Sourced before building llama.cpp: points cmake at the scratch MSVC, Windows SDK and CUDA.
S=$(cygpath -w "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")
VC="$S\\msvc\\VC\\Tools\\MSVC\\14.44.35207"
KIT="$S\\msvc\\Windows Kits\\10"
V=10.0.26100.0
CU=$(cygpath -w "$LOCALAPPDATA/q4cuda/Library")
export INCLUDE="$VC\\include;$KIT\\Include\\$V\\ucrt;$KIT\\Include\\$V\\um;$KIT\\Include\\$V\\shared;$KIT\\Include\\$V\\winrt"
export LIB="$VC\\lib\\x64;$KIT\\Lib\\$V\\ucrt\\x64;$KIT\\Lib\\$V\\um\\x64"
export PATH="$(cygpath -u "$VC\\bin\\Hostx64\\x64"):$(cygpath -u "$KIT\\bin\\$V\\x64"):$(cygpath -u "$CU\\bin"):$PATH"
export CUDA_PATH="$CU"
