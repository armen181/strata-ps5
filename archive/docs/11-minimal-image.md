# 11. An optional small Linux image

`linux/image/` is a build kit that turns the ps5-linux Ubuntu 26.04 image into a 6 GiB headless image for a Strata
server: no desktop, no compiler, only the HIP runtime, the gfx1013 rocBLAS, the driver fix and the Python server.
It was built on a PC on 6 Nov 2026. **It was never booted on the PS5.** Use the normal ps5-linux image for this guide;
treat this kit as a starting point.

## What it needs

- The source image the kit was written for: `ps5-ubuntu2604-current.img.xz`, SHA-256
  `06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932` (from the ps5-linux project). Another source
  image needs the scripts and package lists checked again.
- A `runtime/` folder next to `build-minimal.sh`, taken from your own working console. It is not in this repository
  because it holds binaries:

  ```text
  runtime/boot/                          vmlinuz-7.2.3, initrd.img-7.2.3
  runtime/lib/modules/7.2.3/updates/     the driver of step 3 (ps5-q38/amdgpu.ko)
  runtime/lib/firmware/nxp/              the IW620 Wi-Fi firmware
  runtime/etc/modprobe.d/                ps5-q38-runlist.conf
  runtime/home/ps5/opt/rocblas-gfx1013/  the rocBLAS of step 4.3
  runtime/home/ps5/compat/               the libraries of step 4.2
  runtime/home/ps5/Strata/               serve/, strata_control/, strata_cli/, tools/ of Strata ffa80d7
  ```

- On the PC: `xz`, `e2fsprogs`, `mtools`, `python3`, `util-linux` (`unshare`), `rsync`.

## Build

```sh
cd linux/image
PS5_PASSWORD='choose-one' ./build-minimal.sh --key ~/.ssh/id_ed25519.pub            # prints the plan only
PS5_PASSWORD='choose-one' ./build-minimal.sh --key ~/.ssh/id_ed25519.pub --apply
```

The image has no default password: the build stops unless you set one. It puts your public key in
`/home/ps5/.ssh/authorized_keys`. The details, the package lists and the validators are in `linux/image/README.md`,
`MANIFEST.md` and `validation/`.

## Before you share an image

A built image contains the Linux kernel (GPL: you must offer its source), AMD's ROCm libraries, Ubuntu packages and
firmware, each under its own license. It also contains your SSH key and password. Share the build kit, not the image,
unless you have checked all of that.
