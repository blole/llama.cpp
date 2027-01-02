#!/bin/bash
# build.sh: llama.cpp for our cards, into ~/out, in one job or several (#66):
#
#   build.sh setup <commit, branch or tag>   # its source, ready to be compiled
#   build.sh share     # what the other machines should do, for $GITHUB_OUTPUT:
#   build.sh cuda <object>...    # these CUDA files
#   build.sh rest <n>/<of>       # a part of what isn't CUDA
#   build.sh all       # whatever is left, and the programs
set -euo pipefail

here=$(realpath "$(dirname "$0")")
export PATH=/usr/local/cuda/bin:$PATH
step=$1
shift
lap() { echo "::notice::$1: ${SECONDS} s" >&2; }

setup() {
  sudo tar --zstd -xf /home/runner/toolkit/cuda.tar.zst -C /
  # a link through /etc/alternatives in the image
  sudo ln -sfn /usr/local/cuda-* /usr/local/cuda
  sudo dpkg -i /home/runner/toolkit/*.deb >/dev/null
  lap tools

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
  if [ "$GITHUB_JOB" = build ] && [ -z "${FRESH:-}" ] && curl -sfILo /dev/null "https://github.com/$GITHUB_REPOSITORY/releases/download/builds/$(cat ~/out/commit).tar.gz"; then
    echo "::notice::built already"
    echo built=true >>"$GITHUB_OUTPUT"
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
}

if [ "$step" = setup ]; then
  setup "$1"
  exit
fi

mkdir -p "$CCACHE_DIR" "$NVCC_CACHE_DIR"
cd /src/build
targets=(llama-server ggml-rpc-server llama-bench llama-perplexity test-backend-ops test-llama-archs test-moe-cache-ops)
if grep -qs test-backend-allreduce ../tests/CMakeLists.txt; then
  targets+=(test-backend-allreduce)
fi

case $step in
share)
  # each with a name for what it adds to the cache; `finish` does rest 0/3 itself
  "$here/nvcc-cache.py" --share "${targets[@]}" | jq -r --arg name "$SEGMENT" '
    (if . == [] then [] else map("cuda " + join(" ")) + ["rest 1/3", "rest 2/3"] end) |
    to_entries | map({number: .key, command: .value, segment: "\($name)-\(.key).tar"}) |
    "shares=" + tojson, "segments=" + (map(.segment) | join(" "))'
  echo "commit=$(cat ~/out/commit)"
  lap share
  ;;
cuda)
  "$here/nvcc-cache.py" --compile "$@"
  lap compiled
  ;;
rest)
  # errors come up again in `all`
  ninja -t commands "${targets[@]}" | grep -oP '(?<= -o )\S+\.(c|cc|cpp)\.o(?= )' | sort -u |
    awk -v "n=${1%/*}" -v "of=${1#*/}" 'NR % of == n' | xargs ninja -k 0 >/dev/null || true
  lap "all but CUDA, $1"
  ;;
all)
  touch "$NVCC_CACHE_LOG"
  status=0
  # all the errors at once
  ninja -k 0 "${targets[@]}" >../build.log 2>&1 || status=$?
  lap compiled
  ccache -s | sed -n 1,4p
  awk '$1 == "file" { n[$2]++ } $1 == "step" { m[$2 " " ($3 == "hit" ? "hit" : "run")]++ }
       END { for (k in n) print "CUDA files", k, n[k]; for (k in m) print "steps", k, m[k] }' "$NVCC_CACHE_LOG" | sort
  awk '!/^#/ { printf "%.1f s %s\n", ($2 - $1) / 1000, $4 }' .ninja_log | sort -rn | sed -n 1,12p
  if [ $status -ne 0 ]; then
    grep -E -A12 'error|FAILED' ../build.log | head -150
    exit $status
  fi

  find bin -maxdepth 1 -type f -executable -exec cp -t ~/out {} +
  strip ~/out/{llama,ggml,test}-*
  # what the caches may not change
  find . -name '*.o' -exec sha256sum {} + | sort -k2 >~/out/objects
  (cd ~/out && ls -la && sha256sum -- *)
  ;;
esac
