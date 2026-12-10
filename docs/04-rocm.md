# 4. ROCm libraries and the gfx1013 rocBLAS

The SSD system of step 3 already has the ROCm 7.2.4 user space (`/opt/rocm`). Two things are missing for this GPU,
and both go into `/home/ps5` on the console. **Do not install `amdgpu-dkms`** or any AMD kernel driver: the PS5
kernel has its own `amdgpu` and KFD.

Check ROCm first:

```sh
/opt/rocm/bin/rocminfo | grep -m1 -A3 gfx1013     # gfx1013, 36 compute units
id                                                # ps5 is in the video and render groups
```

On the ps5-linux system instead of the SSD system, install ROCm the same way the SSD build does:

```sh
sudo cp ~/strata-ps5/linux/rocm/rocm.list /etc/apt/sources.list.d/rocm.list
sudo cp ~/strata-ps5/linux/rocm/rocm.pref /etc/apt/preferences.d/rocm.pref
sudo apt-get update
sudo apt-get install -y --no-install-recommends rocm-hip-runtime rocminfo rocblas rocblas-dev hipblas hipblas-dev \
  hipblaslt hipblaslt-dev hipcc hip-dev libopenblas-dev libmsgpack-cxx-dev cmake ninja-build pkg-config git
```

The ROCm 7.2.4 packages are built for Ubuntu 24.04 ("noble"); the pin puts AMD's repository above Ubuntu's own older
ROCm packages. `rocm.list` uses `[trusted=yes]`; for a console you keep, import AMD's signing key (ROCm's install
guide) and remove `trusted=yes`.

## 4.1 Two old libraries for ROCm's linker

ROCm 7.2.4's `lld` (used when the engine is built) needs `libxml2.so.2`; Ubuntu 26.04 has `libxml2.so.16`. Put the
Ubuntu 24.04 libraries into a private folder instead of replacing the system's:

```sh
mkdir -p ~/compat /tmp/compat-debs && cd /tmp/compat-debs
# from https://archive.ubuntu.com/ubuntu/pool/main/ : the noble (24.04) packages libxml2 (2.9.14) and libicu74 (74.2)
curl -fLO https://archive.ubuntu.com/ubuntu/pool/main/libx/libxml2/libxml2_2.9.14+dfsg-1.3ubuntu3.10_amd64.deb
curl -fLO https://archive.ubuntu.com/ubuntu/pool/main/i/icu/libicu74_74.2-1ubuntu3.1_amd64.deb
for d in libxml2_*.deb libicu74_*.deb; do dpkg-deb -x "$d" x; done
cp -a x/usr/lib/x86_64-linux-gnu/libxml2.so.2* x/usr/lib/x86_64-linux-gnu/libicuuc.so.74* \
      x/usr/lib/x86_64-linux-gnu/libicudata.so.74* ~/compat/
ls ~/compat      # libicudata.so.74(.2) libicuuc.so.74(.2) libxml2.so.2(.9.14)
```

If a download fails, the version moved on: open the two pool folders in a browser and take the current noble
version of each (any 2.9.14 libxml2 and 74.x libicu74 work).

## 4.2 rocBLAS built for gfx1013

AMD's rocBLAS ships no gfx1013 kernels. Building rocBLAS from boondocklabs' open ROCm pull request #8838, which adds
gfx1013, works:

```sh
sudo apt-get install -y --no-install-recommends libopenblas-dev libmsgpack-cxx-dev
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
cmake --build build-rocblas-gfx1013 -j8      # 20-40 minutes
cmake --install build-rocblas-gfx1013
```

The build used here was made from the branch as it was on 1 Nov 2026 (its commit was not written down). If a newer
state of the branch fails, try a commit from late October 2026. Details of the gfx1013 port:
[archive/docs/background/PS5_GFX1013_PORT.md](../archive/docs/background/PS5_GFX1013_PORT.md).

## 4.3 Check the GPU with a matrix multiply

```sh
cd ~/strata-ps5/linux/rocm
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
/opt/rocm/bin/hipcc --offload-arch=gfx1013 -O2 rocblas_gemm_test.cpp -o /tmp/rocblas_test \
  -I/opt/rocm/include -L$HOME/opt/rocblas-gfx1013/lib -lrocblas
/tmp/rocblas_test 128     # GEMM OK, C[0]=128
/tmp/rocblas_test 512     # GEMM OK, C[0]=512
```

## The environment every engine run uses

The server config ([`q4-default.json`](../qwen4/config/q4-default.json)) sets it for the engine; for your own runs:

```sh
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export ROCBLAS_LIBRARY_PATH="$HOME/opt/rocblas-gfx1013/lib/rocblas/library"
export HSA_ENABLE_SDMA=0       # the copy engines are not used on this GPU
export GPU_MAX_HW_QUEUES=1
```

The engine and the picture reader also need `LD_PRELOAD=/opt/rocm/lib/librocroller.so.1`, but **only in their own
process** (the config and the reader's wrapper set it). Do not export it in your shell: it breaks `timeout`, `sudo`
and other tools.
