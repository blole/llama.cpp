#!/bin/bash
# build.sh <commit, branch or tag>: llama.cpp for our cards, into ~/out
set -euo pipefail

here=$(realpath "$(dirname "$0")")
export PATH=/usr/local/cuda/bin:$PATH
lap() { echo "::notice::$1: ${SECONDS} s"; }

sudo tar --zstd -xf /home/runner/toolkit/cuda.tar.zst -C /
# a link through /etc/alternatives in the image
sudo ln -sfn /usr/local/cuda-* /usr/local/cuda
sudo dpkg -i /home/runner/toolkit/*.deb >/dev/null
lap tools
mkdir -p "$CCACHE_DIR" "$NVCC_CACHE_DIR"

# always the same directory, as its name is in what the caches go by. The
# history without trees, for the build number in llama-server --version
sudo install -d -o "$USER" /src
cd /src
git init -q
git remote add origin https://github.com/blole/llama.cpp.git
git fetch -q --filter=tree:0 origin "$1"
git checkout -q FETCH_HEAD
git log --oneline -1
lap source
mkdir -p ~/out
git rev-parse HEAD >~/out/commit
if [ -z "${FRESH:-}" ] && curl -sfILo /dev/null "https://github.com/$GITHUB_REPOSITORY/releases/download/builds/$(cat ~/out/commit).tar.gz"; then
  echo "::notice::built already"
  exit
fi

# as docker/llama-cpp.Dockerfile in thicket says why; -real: code for the two
# cards alone, without PTX for later ones. Flash attention for the three types of
# KV cache we use: f8_e4m3 alone was the slowest file of all, and llama-server
# says so if it's asked for one
cmake -G Ninja -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$here/nvcc-cache.py" \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=mold \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CUDA=ON \
  "-DCMAKE_CUDA_ARCHITECTURES=52-real;61-real" \
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16" \
  -DGGML_RPC=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_OPENMP=OFF \
  -DLLAMA_OPENSSL=ON \
  -DOPENSSL_USE_STATIC_LIBS=TRUE \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF >cmake.log 2>&1 || { tail -40 cmake.log; tail -60 build/CMakeFiles/CMakeConfigureLog.yaml; exit 1; }
lap cmake

ccache -z >/dev/null
rm -f "$NVCC_CACHE_LOG"
status=0
# all the errors at once
cmake --build build --target llama-server ggml-rpc-server llama-bench llama-perplexity \
  test-backend-ops test-llama-archs $(grep -qs test-backend-allreduce tests/CMakeLists.txt && echo test-backend-allreduce) \
  -- -k 0 >build.log 2>&1 || status=$?
lap compiled
ccache -s | sed -n 1,4p
awk '$1 == "file" { n[$2]++ } $1 == "step" { m[$2 " " ($3 == "hit" ? "hit" : "run")]++ }
     END { for (k in n) print "CUDA files", k, n[k]; for (k in m) print "steps", k, m[k] }' "$NVCC_CACHE_LOG" | sort
awk '!/^#/ { printf "%.1f s %s\n", ($2 - $1) / 1000, $4 }' build/.ninja_log | sort -rn | sed -n 1,12p
if [ $status -ne 0 ]; then
  grep -E -A12 'error|FAILED' build.log | head -150
  exit $status
fi

find build/bin -maxdepth 1 -type f -executable -exec cp -t ~/out {} +
strip ~/out/{llama,ggml,test}-*
# what the caches may not change
(cd build && find . -name '*.o' -exec sha256sum {} + | sort -k2 >~/out/objects)
(cd ~/out && ls -la && sha256sum -- *)
