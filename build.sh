#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p bin

CXX=${CXX:-g++}
FLAGS="-std=c++17 -O2 -Wall -Wextra -Isrc"
COMMON="src/Global.cpp src/WRSN_Env.cpp src/BaselinePolicy.cpp"

echo "[1/3] Building bin/trgp ..."
${CXX} ${FLAGS} -o bin/trgp src/main_trgp.cpp src/GP_Core.cpp src/INMA_Policy.cpp ${COMMON}

echo "[2/3] Building bin/comparison ..."
${CXX} ${FLAGS} -o bin/comparison src/main_comparison.cpp src/HeuristicPolicy.cpp ${COMMON}

echo "[3/3] Building bin/inma ..."
${CXX} ${FLAGS} -o bin/inma src/main_inma.cpp src/GP_Core.cpp src/INMA_Policy.cpp ${COMMON}

echo "Build OK: bin/trgp, bin/comparison, bin/inma"
