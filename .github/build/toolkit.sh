#!/bin/bash
# toolkit.sh <image> <directory>: ccache and mold, as packages; and nvcc, the headers and what llama.cpp links to,
# out of NVIDIA's image: cuBLAS only as the stubs that come with it, since the
# real ones are most of the 4 GB and nothing runs here
set -euo pipefail

mkdir -p "$2"
sudo apt-get update -qq
sudo apt-get install -yqq --download-only --no-install-recommends ccache mold >/dev/null
cp /var/cache/apt/archives/*.deb "$2"

docker pull --quiet "$1"
# not its entrypoint, which prints a banner
docker run --rm --entrypoint bash "$1" -c '
  set -e
  cd /
  top=$(realpath usr/local/cuda)
  top=${top#/}
  {
    echo usr/local/cuda
    find $top/bin $top/include $top/nvvm $top/lib64 $top/targets/x86_64-linux ! -type d \
      ! -path "*nsight*" ! -name "libnpp*" ! -name "libcufft*" ! -name "libcusparse*" \
      ! -name "libcusolver*" ! -name "libnvjpeg*" ! -name "*.a"
    find $top/targets/x86_64-linux -path "*/stubs/*"
    find $top/targets/x86_64-linux -name "libcudart_static.a" -o -name "libcudadevrt.a" -o -name "libculibos.a"
    # so that the links in lib64 lead somewhere
    find $top -maxdepth 1 -type l
    find usr/include usr/lib/x86_64-linux-gnu -name "*nccl*" ! -name "*.a"
  } | grep -vE "/libcublas(Lt)?\.so\.|/lib/libcublas(Lt)?\.so$" | sort -u >/tmp/files
  tar -c --files-from=/tmp/files' |
  zstd -T0 -3 -q -o "$2/cuda.tar.zst"
ls -la "$2"
