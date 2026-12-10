# 3. The GPU driver fix (gfx1013 runlist)

The `amdgpu` module of the PS5 kernel works for the desktop and for small compute jobs. Under the long, memory-heavy
model runs it produced GPU page faults and a corrupted cleanup pointer (3 Nov 2026,
[background/QWEN38_DRIVER_CRASH.md](background/QWEN38_DRIVER_CRASH.md)). The fix is a rebuilt `amdgpu` module with two
small changes:

1. The PS5's PCI ID `13fc` joins the existing gfx1013 PASID check (the stock code covers only `13fe` and `13fb`).
   File: `linux/driver/gfx1013-pasid-13fc.patch`.
2. An **opt-in** rebuild of the compute runlist after every KFD/SVM map and unmap, so the GPU does not keep stale
   address translations. Module parameter `ps5_gfx1013_runlist_flush` (0 off, 1 unmap, 2 map, **3 both**). Only on
   gfx10.1.3 with hardware scheduling and no MES. File: `linux/driver/gfx1013-runlist-flush.patch`.

The idea comes from the BC-250 work of GabriWar and akandr (credits in [THIRD_PARTY.md](../../THIRD_PARTY.md)). Details
and measurements: [background/QWEN38_DRIVER_RUNLIST.md](background/QWEN38_DRIVER_RUNLIST.md).

## Build (as `ps5`, not root)

```sh
mkdir -p /data/build/ps5-driver
cp ~/strata-ps5/linux/driver/* /data/build/ps5-driver/
cd /data/build/ps5-driver
PS5_DRIVER_RUNLIST=1 PS5_DRIVER_BUILD_MODULE=1 bash build_ps5_driver_candidate.sh
```

The script refuses to run on any kernel but 7.2.3. It downloads the Linux 7.2.3 source (SHA-256 checked) and the
pinned PS5 kernel patch (`ps5-linux-patches` at `a3e684661f53`), applies only the AMD GPU parts plus the two patches,
builds only the `amdgpu` module, and writes it to `/data/build/ps5-driver-runlist`. It installs nothing.

You need the kernel headers of the running kernel (the ps5-linux image has them) and the usual build tools:
`sudo apt install build-essential bc flex bison libelf-dev libssl-dev`.

## Install for the next boot

```sh
sudo python3 ps5_driver_install.py --install
```

This copies the module to `/lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko` and writes
`/etc/modprobe.d/ps5-q38-runlist.conf` (`options amdgpu ps5_gfx1013_runlist_flush=3`). It does **not** load or unload
`amdgpu` now, and it does not touch `bzImage`, `initrd.img`, `cmdline.txt` or `vram.txt`. It keeps the original module.

Power the console off fully, start it again and boot Linux. Then check:

```sh
python3 ps5_driver_install.py --status
cat /sys/module/amdgpu/parameters/ps5_gfx1013_runlist_flush      # 3
python3 /data/build/q38-iq3s-rebuild-20261110/q38_stage_bench.py --check-driver   # after step 5 copied console/
```

The installed module measured on the console had SHA-256 `314817fc5549eb5d7ebe5191784aa17f3558b08286039d68237373b722cdcb0b`.
Your build can differ by a byte or two (build paths); the parameter and the loaded build ID are what count.

## Roll back

```sh
sudo python3 ps5_driver_install.py --rollback
```

Then power off and on. The rollback keeps the running module until the restart, and refuses to delete files that were
changed after the install. The install's bookkeeping lives in `/data/build/ps5-driver-runlist/activation` on the M.2.
If the M.2 was formatted, roll back by hand:

```sh
sudo rm /lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko /etc/modprobe.d/ps5-q38-runlist.conf
sudo depmod -a 7.2.3
```

## Do not

- unload, reload or reset `amdgpu` on the running system;
- copy this module to another kernel or another GPU;
- treat it as fully qualified: it addresses the mechanism that was seen, and the 13 Nov measurements ran with it,
  but it does not prove that every cause of the 3 Nov crash is gone.
