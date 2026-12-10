# 2. The M.2 SSD as Linux storage

Linux boots from the USB stick. The M.2 drive in the PS5's expansion slot holds the models, the packs and the builds
at `/data`. The PS5 OS cannot read this drive. What matters is that the PS5 OS **leaves it alone** when you go back to
it to start Linux again.

## The layout that the PS5 OS accepted

| Part | Value |
| --- | --- |
| Partition table | GPT |
| Partitions | exactly one, from sector 2048 to the end of the drive |
| Partition type | `8300` (Linux filesystem, GUID `0fc63daf-8483-4772-8e79-3d69d8477de4`) |
| Partition name | `ps5-data` |
| Filesystem | ext4, label `ps5-data` |
| Mount | `/etc/fstab`: `LABEL=ps5-data /data ext4 defaults,nofail 0 2` |

With this layout the PS5 OS booted **without asking to format the M.2** (checked on 1 Nov 2026, 1 TB Phison drive,
the same console). `nofail` lets Linux boot even when the M.2 is missing or unreadable.

## Make it

On the PS5, in Linux, as a user with sudo. Check which drive is the M.2 first:

```sh
lsblk -o NAME,SIZE,MODEL,TRAN,FSTYPE,LABEL,MOUNTPOINTS
```

The M.2 is `nvme0n1` (`TRAN nvme`). The USB stick that runs Linux is `sda` (`TRAN usb`). Then:

```sh
cd ~/strata-ps5/linux/m2
sudo ./prepare-m2.sh /dev/nvme0n1           # prints the plan, changes nothing
sudo ./prepare-m2.sh /dev/nvme0n1 --apply   # erases the drive; asks you to type /dev/nvme0n1
sudo ./prepare-m2.sh --check                # later: is the layout still right?
```

The script refuses the drive that holds the running Linux, any drive with a mounted partition, and anything that is not
NVMe. It keeps a copy of `/etc/fstab` before it adds the line. By hand, the same steps are:

```sh
sudo sgdisk --zap-all /dev/nvme0n1
sudo sgdisk -n 1:2048:0 -t 1:8300 -c 1:ps5-data /dev/nvme0n1
sudo mkfs.ext4 -L ps5-data /dev/nvme0n1p1
sudo mkdir -p /data
echo 'LABEL=ps5-data /data ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab
sudo mount /data && sudo chown ps5:ps5 /data
```

## Rules that keep it

1. **Never accept a format prompt for the M.2 in the PS5 OS.** Not at start-up, not in Settings → Storage. If a prompt
   appears, choose the option that does not format, power off, and check from Linux (`prepare-m2.sh --check`).
2. **Do not use the drive for PS5 games** ("extended storage"). The PS5 OS formats it with its own filesystem, and
   everything Linux kept on it is gone.
3. **Do not run other M.2 tools** on this drive (for example the `m2_init` / `m2_install.sh` scripts that some PS5
   Linux images include for installing Linux onto the M.2). Linux stays on the USB stick.
4. **Do not add other `/dev/nvme0n1*` lines to `/etc/fstab`.** Keep `nofail` on the `/data` line.
5. **Keep a copy of what is hard to rebuild** (the packs and builds take hours). The model downloads can be repeated.

## What happened during this project

The record is honest about this: the layout above was accepted on 1 Nov, and still the drive was formatted by the PS5
OS twice later.

| Date | What was found | Cause |
| --- | --- | --- |
| 8 Nov 2026 | During a native PS5 OS session, the drive showed up as PS5 extended storage (`/mnt/ext1`, filesystem `bfs`). On 10 Nov, Linux found `nvme0n1` with no partition table. The models, packs and all builds under `/data` were lost. | Not recorded. The PS5 OS formatted it; the notes do not say whether a prompt was accepted. |
| 10 Nov 2026 | The drive was made Linux storage again with the same layout (above). | - |
| 13 Nov 2026, 15:12 | The PS5 OS formatted it again as extended storage. | This was during the native PS5 app work, which needs the models on PS5-formatted storage. |

So the honest rule is: **a Linux M.2 and a PS5-formatted M.2 exclude each other.** The Linux setup in this guide needs
the ext4 layout. The [native PS5 app](10-native-ps5-app.md) needs the PS5 format. Pick one use for the drive. If you
switch, expect to download the models and rebuild the packs again.

## If the drive was formatted anyway

1. In Linux: `lsblk -f`. If `nvme0n1` has no `ps5-data` partition, the data is gone (the PS5 format does not keep it).
2. Make the layout again with `prepare-m2.sh` (above).
3. Repeat [step 5](05-engine.md) (engine builds live under `/data/build`) and [step 6](06-models.md) (models and packs).
   The driver from [step 3](03-gpu-driver.md) and ROCm from [step 4](04-rocm-rocblas.md) live on the USB stick and
   survive.

## Why a USB SSD is not the answer

Linux reads the M.2 at up to about 5.3 GB/s. The cheap 64 GB USB SSD tested here read at 38-90 MB/s. A good 1 TB NVMe in
a 10 Gb/s USB enclosure wrote at about 930 MB/s on the front USB-C port: useful as a second copy of the experts beside
the M.2 (engine patch `mirror-read`, `STRATA_PS5_MIRROR=PATH`), not as the main drive. That mirror was built and
checked for correct answers, but its speed was not measured.

## Moving to a faster M.2

`console/n12-exact/M2_MIGRATION_PLAN.md` describes the copy through a USB enclosure, the swap and the first boot. A
drive with its own DRAM cache should read the whole 50 GB expert file faster (estimate: 6.3-7.0 GB/s instead of 4.6).
This was planned, not done.
