# 4. ROCm 7.2.4 and a gfx1013 rocBLAS

The engine uses AMD's HIP. The PS5 kernel already has `amdgpu` and KFD, so only the user-space ROCm is installed.
**Do not install `amdgpu-dkms`** or any AMD kernel driver.

Everything in this step lives on the USB stick (`/opt/rocm`, `/home/ps5/...`), so it survives an M.2 format.

## 4.1 ROCm 7.2.4 user space

The ROCm 7.2.4 packages are built for Ubuntu 24.04 ("noble"). They install on the image's Ubuntu 26.04 with the ROCm
repository pinned above Ubuntu's own older packages.

```sh
sudo cp ~/strata-ps5/linux/rocm/rocm.list /etc/apt/sources.list.d/rocm.list
sudo cp ~/strata-ps5/linux/rocm/rocm.pref /etc/apt/preferences.d/rocm.pref
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  rocm-hip-runtime rocblas hipblas rocminfo rocblas-dev hipcc hip-dev \
  hipblas-dev hipblaslt-dev cmake ninja-build libopenblas-dev \
  libmsgpack-cxx-dev pkg-config python3-venv git
```

`rocm.list` uses `[trusted=yes]` because the image had no AMD signing key. For a console you keep, import AMD's key
(see [ROCm's install guide](https://rocm.docs.amd.com/)) and remove `trusted=yes`.

Check:

```sh
/opt/rocm/bin/rocminfo | grep -m1 -A3 gfx1013     # gfx1013, 36 compute units
```

## 4.2 Two old libraries for ROCm's linker

ROCm 7.2.4's `lld` needs `libxml2.so.2`; Ubuntu 26.04 has `libxml2.so.16`. Put the Ubuntu 24.04 libraries in a private
folder instead of replacing the system's:

```sh
mkdir -p ~/compat /tmp/compat-debs && cd /tmp/compat-debs
apt-get download libxml2:amd64=2.9.14+dfsg-1.3ubuntu3.10 libicu74:amd64=74.2-1ubuntu3.1 2>/dev/null \
  || echo "download the two .deb files from archive.ubuntu.com (noble-updates) by hand"
for d in libxml2_*.deb libicu74_*.deb; do dpkg-deb -x "$d" x; done
cp -a x/usr/lib/x86_64-linux-gnu/libxml2.so.2* x/usr/lib/x86_64-linux-gnu/libicuuc.so.74* \
      x/usr/lib/x86_64-linux-gnu/libicudata.so.74* ~/compat/
```

`apt-get download` only finds them if a noble source is configured. Otherwise download
`libxml2_2.9.14+dfsg-1.3ubuntu3.10_amd64.deb` and `libicu74_74.2-1ubuntu3.1_amd64.deb` from
`archive.ubuntu.com/ubuntu/pool/main/` and run the last three lines.

## 4.3 rocBLAS built for gfx1013

AMD's rocBLAS ships no gfx1013 kernels. Two prebuilt shortcuts were tried and rejected
([background/PS5_GFX1013_PORT.md](background/PS5_GFX1013_PORT.md) §4). What works is building rocBLAS 5.8 from
boondocklabs' open ROCm pull request #8838, which adds gfx1013:

```sh
git clone --filter=blob:none --sparse --depth 1 --branch gfx1013-cyanskillfish \
  https://github.com/boondocklabs/rocm-libraries.git ~/rocm-libraries
cd ~/rocm-libraries
git sparse-checkout set projects/rocblas shared/tensile shared/hip shared/rocroller cmake deps
git rev-parse HEAD > ~/rocm-libraries.commit      # keep it: the branch can move

export LD_LIBRARY_PATH="$HOME/compat:/opt/rocm/lib"
cmake -S projects/rocblas -B build-rocblas-gfx1013 -G Ninja \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/opt/rocblas-gfx1013" \
  -DGPU_TARGETS=gfx1013 -DTensile_ARCHITECTURE=gfx1013 -DTensile_LAZY_LIBRARY_LOADING=OFF \
  -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF \
  -DLINK_BLIS=OFF -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas.so \
  -Dmsgpack-cxx_DIR=/usr/lib/x86_64-linux-gnu/cmake/msgpack-cxx
cmake --build build-rocblas-gfx1013 -j8      # 20-40 minutes, 491 targets
cmake --install build-rocblas-gfx1013
```

The original build used the branch as it was on 1 Nov 2026; its commit was not written down. If a newer state of the
branch fails, look for a commit from late October 2026.

## 4.4 Check the GPU with a matrix multiply

```sh
cd ~/strata-ps5/linux/rocm
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
/opt/rocm/bin/hipcc --offload-arch=gfx1013 -O2 rocblas_gemm_test.cpp -o rocblas_test \
  -I/opt/rocm/include -L$HOME/opt/rocblas-gfx1013/lib -lrocblas
./rocblas_test 128     # GEMM OK, C[0]=128
./rocblas_test 512     # GEMM OK, C[0]=512
```

## The environment every engine run uses

```sh
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export HSA_ENABLE_SDMA=0       # 1 failed the driver check on this console
export GPU_MAX_HW_QUEUES=1
```

The engine also needs `LD_PRELOAD=/opt/rocm/lib/librocroller.so.1`, but **only in its own process**. The server runner
sets it for the engine. Do not export it in your shell: it breaks `timeout`, `sudo` and some tools.
