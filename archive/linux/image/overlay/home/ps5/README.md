# Strata minimal PS5 image

This is a private, headless Ubuntu 26.04 image for the PS5 (`gfx1013`) that
contains the operating-system side of a Strata HIP deployment.  It boots to a
console login and SSH, not to a desktop.

## What is in the image

- The PS5 `linux-ps5` 7.2.3 kernel, modules and headers, with the Option A
  route from `ps5/MINIMAL_OS_PLAN.md`: the existing PS5 boot chain is kept.
- The PS5 NXP IW620 Wi-Fi modules and firmware, the GPU firmware staging
  services, `grow-rootfs`, and the kernel-to-ESP deploy hook.
- ROCm 7.2.4 runtime userland: HIP, HSA, rocBLAS, rocSOLVER, hipBLAS,
  hipBLASLt, comgr, rocprofiler-register and roctracer.
- The community gfx1013 rocBLAS 5.8 build at
  `/home/ps5/opt/rocblas-gfx1013`, plus the `compat` ICU/libxml2 libraries
  used by that build.
- The patched `amdgpu.ko` runlist candidate from 2026-11-04, selected through
  `/etc/modprobe.d/ps5-q38-runlist.conf`, with the stock module still present
  as a fallback.
- The Python Strata server (`serve`, `strata_control`, `strata_cli`, `tools`)
  from the working console tree.
- NetworkManager, SSH, sudo, the kernel module build tools, and a small set of
  diagnostic tools (`curl`, `rsync`, `nvme-cli`, `smartmontools`, `lshw`,
  `lm-sensors`, `pciutils`, `usbutils`).
- Mesa RADV / Vulkan 26.0.8, so the alternative llama.cpp Vulkan profile can
  run without installing more user-space packages.

**Not included, deliberately:** the Strata engine binary and any model file.
The model and engine are large and are supplied by the user.  The systemd unit
skips itself until both are present.

## First contact

The wired interface gets a DHCP address from the network.  The console's
current lease is `<ps5-ip>`; a new DHCP lease may differ.  Use the router
or the HDMI console to find the address.

```
user     : ps5
password : <the password you set with PS5_PASSWORD>            (private image; change it after the first login)
ssh      : ssh ps5@<address>
sudo     : the ps5 user is in the sudo group
```

The build host's public key (`id_ed25519.pub`) is installed in
`/home/ps5/.ssh/authorized_keys`.  To use a different key, replace that file.
This image is marked **private**: it contains a personal key and a known
password.  Do not publish or redistribute it as-is.

## Put the engine and model in place

The exact paths expected by `/etc/strata/q36-iq2m-server.json` are:

```
/home/ps5/Strata/build-hip-gfx1013/strata
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin
/data/models/qwen36-iq2m-tokenizer/tokenizer
```

`/data` is a separate ext4 filesystem, normally the M.2 disk (`LABEL=ps5-data`).
It is mounted by `/etc/fstab` with `nofail`; the model server will not start
until it is mounted.  **The M.2 is not touched by this image**: it is mounted
by label, never formatted or repartitioned, so the existing model files remain
in place.  The server writes its log to
`/data/models/q36-iq2m-server.log`, so make the model directory writable by
the service user after copying:

```
sudo chown -R ps5:ps5 /data/models
```

Before overwriting the USB root, copy the working engine off the console (the
image deliberately does not contain it):

```
scp ps5@<ps5-ip>:/home/ps5/Strata/build-hip-gfx1013/strata .
sha256sum strata   # expect 3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142
```

Copy the engine and model from the working console or from the build host, for
example:

```
ssh ps5@<address> 'mkdir -p /home/ps5/Strata/build-hip-gfx1013'
scp ./strata ps5@<address>:/home/ps5/Strata/build-hip-gfx1013/strata
ssh ps5@<address> 'chmod 755 /home/ps5/Strata/build-hip-gfx1013/strata'
```

The engine must have been built with the gfx1013 rocBLAS and the Qwen3.6 128K
patch.  The image contains the runtime, not a compiler for HIP kernels; this
is intentional: the engine is a frozen artifact built on the working console.

The measured baseline checksums are:

```
engine  3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142
config  a013e1ba94034aa62634644734878381c2e736defb381073b54b9cfe16f6a9cc
```

The model and sidecar checksums are recorded in `ps5/PS5_QWEN36_IQ2M.md`:
`b989da14b63b29bd469cb1fab5bd16b422ab921787569b4b2bb4fd61e26129b8` for
the 11,882,969,376-byte GGUF and the 9,949,536,256-byte sidecar.

## Start, check, stop

```
sudo systemctl start strata
sudo systemctl status strata
ps5-status
curl -s http://127.0.0.1:8081/health
```

The API listens on `127.0.0.1:8081` only.  From another machine, forward it:

```
ssh -L 8081:127.0.0.1:8081 ps5@<address>
# then use http://127.0.0.1:8081/v1 from the local machine
```

The web page is the same address.  To expose it on the LAN, edit the
`--host` argument in `/etc/strata/strata.env`/the unit and add an API key with
`--api-key`; do not expose an unauthenticated model to an untrusted network.

`strata.service` has `MemorySwapMax=0`, `MemoryHigh=10G`, `MemoryMax=12G`,
`OOMPolicy=stop` and `OOMScoreAdjust=200`.  `sshd` has
`OOMScoreAdjust=-500`.  The 12 GiB cap is a planning bound for the measured
Qwen3.6 configuration, not a benchmark result; re-measure it before changing
it.  The model uses a file-backed 9.27 GiB expert sidecar on `/data`, so part
of its working set is page cache and is reclaimable.

The default config uses the measured top-4 routing and 7 CPU workers.  Top-4
passed the recorded 10-reference and 6-hard-probe gate but is not a fully
qualified default.  Remove `STRATA_Q36_TOPK` from the JSON to use the model's
top-8 routing (slower, the older baseline).

## Logs and diagnostics

```
journalctl -u strata -b          # volatile journal, capped at 32 MiB
cat /data/models/q36-iq2m-server.log
ps5-status
rocminfo | head -40
vulkaninfo --summary
dmesg | tail -50
```

The kernel command line is the PS5 image's original line, including
`mitigations=off` and `amdgpu.gttsize=13200`.  `mitigations=off` is a
performance choice with a security cost; do not expose this image to an
untrusted network.

## What was intentionally removed

GNOME, GDM, snapd, cloud-init, CUPS, Avahi, Bluetooth, ModemManager, fwupd,
PackageKit, apport/whoopsie, unattended upgrades, Ubuntu Advantage, SSSD,
OpenVPN, Samba, the desktop fonts/wallpapers/themes, audio/pipewire, input
methods and the X server.  The detailed package list and the purge transcript
are in `ps5/iso/manifest/`.

## Rebuilding

`ps5/iso/build.sh` reproduces the image from the recorded source image and
the pinned ROCm `.deb` files.  It verifies the source checksum, works only on a
copy, and refuses to run without an explicit `--apply`.  See
`ps5/iso/README.md` for the build host requirements and the exact commands.
