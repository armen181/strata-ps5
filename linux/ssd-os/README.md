# The PS5 LLM OS (minimal Ubuntu 26.04 on a USB SSD)

`sudo ./build-ssd.sh --disk /dev/disk/by-id/usb-... --boot-files DIR --ssh-key KEY.pub` builds it on a PC with Docker:
GPT (FAT32 `PS5LLMBOOT` + ext4 `ps5llm`), `mmdebstrap` with `packages.txt`, `configure.sh` (the files in `overlay/`,
user `ps5`, services, ROCm 7.2.4), the password, the kernel from `../kernel`, `cmdline.txt`,
and `vram.txt` (with `ps5_autoloader/`, if you have one) from your ps5-linux boot drive. **It erases the disk you name.** Guide: [docs/03-linux-ssd.md](../../docs/03-linux-ssd.md).

| `overlay/` file | What |
| --- | --- |
| `etc/systemd/network/20-ethernet.network` | Ethernet by DHCP (same client id as NetworkManager) |
| `etc/systemd/system/qwen4.service`, `usr/local/sbin/qwen4-start` | the LLM server at boot ([docs/07](../../docs/07-service.md)) |
| `etc/systemd/journald.conf.d/ps5llm.conf` | journal in RAM only, 16 MiB |
| `etc/systemd/zram-generator.conf` | 1 GiB zram swap |
| `etc/systemd/system/systemd-networkd-wait-online.service.d/` | boot waits at most 60 s for the network |
| `etc/modprobe.d/ps5llm-unused-hardware.conf` | Wi-Fi, Bluetooth, HDMI audio, KVM not loaded |
| `etc/modprobe.d/ps5-gfx1013-runlist.conf` | `amdgpu ps5_gfx1013_runlist_flush=3` |
| `etc/ssh/sshd_config.d/ps5llm.conf` | no root logins |
| `etc/apt/...` | no recommended packages; AMD's ROCm 7.2.4 repository, pinned |
