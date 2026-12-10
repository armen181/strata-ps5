# 2. The M.2 SSD as Linux storage (`/data`)

The M.2 drive in the PS5's expansion slot holds the model and the builds at `/data`. The engine reads experts from it
during every answer, so it must be the internal NVMe drive, not a USB disk. The PS5 OS cannot read this drive; what
matters is that it **leaves it alone** when you go back to it to start Linux again.

Do this step from the ps5-linux system you boot today (or later from the SSD system of step 3: both mount `/data` the
same way).

## The layout that the PS5 OS accepted

| Part | Value |
| --- | --- |
| Partition table | GPT |
| Partitions | exactly one, from sector 2048 to the end of the drive |
| Partition type | `8300` (Linux filesystem, GUID `0fc63daf-8483-4772-8e79-3d69d8477de4`) |
| Partition name | `ps5-data` |
| Filesystem | ext4, label `ps5-data` |
| Mount | `/etc/fstab`: `LABEL=ps5-data /data ext4 defaults,nofail 0 2` (the SSD system of step 3 has this line already) |

With this layout the PS5 OS booted **without asking to format the M.2** (1 TB Phison drive). `nofail` lets Linux boot
even when the M.2 is missing or unreadable.

## Make it

On the PS5, in Linux. Find the M.2 first:

```sh
lsblk -o NAME,SIZE,MODEL,TRAN,FSTYPE,LABEL,MOUNTPOINTS
```

The M.2 is `nvme0n1` (`TRAN nvme`); the USB drive Linux runs from is `sda` (`TRAN usb`). Then:

```sh
cd ~/strata-ps5/linux/m2
sudo ./prepare-m2.sh /dev/nvme0n1           # prints the plan, changes nothing
sudo ./prepare-m2.sh /dev/nvme0n1 --apply   # ERASES the drive; asks you to type /dev/nvme0n1
sudo ./prepare-m2.sh --check                # later: is the layout still right?
```

The script refuses the drive that holds the running Linux, any drive with a mounted partition, and anything that is not
NVMe. It keeps a copy of `/etc/fstab` before it adds the `/data` line. By hand, the same steps are:

```sh
sudo sgdisk --zap-all /dev/nvme0n1
sudo sgdisk -n 1:2048:0 -t 1:8300 -c 1:ps5-data /dev/nvme0n1
sudo mkfs.ext4 -L ps5-data /dev/nvme0n1p1
sudo mkdir -p /data
echo 'LABEL=ps5-data /data ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab
sudo mount /data && sudo chown ps5:ps5 /data
```

Space: about 70 GB for this setup (the model's runtime files ~53 GB, files needed only while preparing them ~16 GB,
the source and builds under 1 GB).

## Rules that keep it

1. **Never accept a format prompt for the M.2 in the PS5 OS.** Not at start-up, not in Settings → Storage. If a prompt
   appears, choose the option that does not format, power off, and check from Linux (`prepare-m2.sh --check`).
2. **Do not use the drive for PS5 games** ("extended storage"): the PS5 OS formats it with its own filesystem, and
   everything Linux kept on it is gone.
3. **Do not run other M.2 tools** on this drive (for example the `m2_init` / `m2_install.sh` scripts some PS5 Linux
   images include for installing Linux onto the M.2).
4. **Keep `nofail`** on the `/data` line and do not add other `/dev/nvme0n1*` lines to `/etc/fstab`.
5. **Keep a copy of what is slow to rebuild** (converted model files, builds). The downloads can be repeated.

During the earlier work on this console (November 2026) the PS5 OS formatted the drive twice, both times while the
console was also used for PS5-side experiments that need PS5-formatted storage (see
[archive/docs/02-m2-ssd.md](../archive/docs/02-m2-ssd.md)). A Linux `/data` drive and a PS5-formatted drive exclude
each other: pick one use for the M.2.

## If the drive was formatted anyway

1. In Linux: `lsblk -f`. If `nvme0n1` has no `ps5-data` partition, the data is gone.
2. Make the layout again (above), then repeat steps 5-7 (builds and model live on `/data`). The SSD system of step 3
   and everything of step 4 (in `/opt/rocm` and `/home/ps5`, on the SSD) are not affected.
