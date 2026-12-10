# Preparing native PS5 remote access

8 November 2026. Initial preparation notes. Console execution has since been
established at `<ps5-ip>:9021`; firmware `13.590.001` was read remotely.
See [track.md](track.md) for the current state. The original checklist follows.

## Minimum preparation on the console

1. Use native PS5 OS, sign into the normal local user, and keep that user active.
   Connect the console to the same local network as the development computer.
2. Activate the existing homebrew environment using the usual working method.
   Enable its network ELF loader. `elfldr` normally listens on TCP 9021; report
   the configured port if different. Leave the console awake.
3. Provide the native OS IP address, exact firmware version, and the names of
   installed homebrew tools. Include whether etaHEN and ShadowMountPlus or
   another native-title loader are present. Do not change firmware for this task.

The native OS IP may differ from the address used under Linux. It is shown in
Settings → Network → Connection Status → View Connection Status.

## Helpers that can be started remotely

An available network ELF loader allows compatible helper binaries to be sent
from the development computer. These need not all be installed manually first.

| Service | Usual port | Purpose |
| --- | --- | --- |
| [elfldr](https://github.com/ps5-payload-dev/elfldr) | TCP 9021 | Start compatible homebrew ELF binaries |
| [ftpsrv](https://github.com/ps5-payload-dev/ftpsrv) | TCP 2121 | Transfer application files, fixtures and results |
| [shsrv](https://github.com/ps5-payload-dev/shsrv) | TCP 2323 | Basic remote file/process commands and payload execution |
| Native-title loader, such as ShadowMountPlus | Depends on setup | Register and run the application as a native title |

The listed ports are upstream defaults, not detected console services. `shsrv`
is a small command server, not a full Linux shell or an SSH environment.

Once compatible services work, builds, transfers, test launches, result
collection and updates can be handled from the development computer. Native
title launch needs the active local user and a working title loader. Its first
registration may require console interaction, depending on the installed tools.
Reboots/crashes may require the existing homebrew activation again.

See [PS5LM's remote application workflow](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/scripts/ps5lm-app.sh)
for an existing FTP/ELF-loader example. Its helpers do not mean our title is
already linked or packaged; that integration remains to be completed.

## Preserve the existing storage

Keep the M.2 and Linux USB layout unchanged, following
[the recorded storage policy](../docs/background/CRITICAL_M2_PS5_STORAGE.md). Do not accept an
M.2 format prompt. The older record describes ext4 Linux data. Later native
probes found a mounted `bfs` volume at `/mnt/ext1` and verified our fresh files
there, without partition changes. Existing Linux model-file access and the
exact older partition mapping remain unverified. Native `/data` means internal
storage.

Latest read-only discovery completed without truncation or read errors and found
no real model files under native `/mnt/ext1`. Its `user/` has only `bgft/`.
All three logical M.2 devices (`/dev/ssd1`, `/dev/ssd1.user`, `/dev/ssd1.system`)
returned EACCES. Opening raw `/dev/nvme1ns1` stalled before an open result and
the host transport timed out; remote process termination is unconfirmed. Do not
repeat that raw-device attempt. No mount, format or partition change was made.
Full loader access does not itself supply an ext4 filesystem reader or expose
Linux `/data/models` to the native application.

Do not move model files as a preparation step. Readable paths and the native
M.2 compatibility route must be established before planning those transfers.

The user subsequently authorized a **fresh IQ2_XS download** into
`/mnt/ext1/strata-native/models/qwen38-iq2-xs`. Both shards are now complete and
SHA-256 verified. The fixed-file receiver on TCP 9023 stopped, and the relay
exited. No general shell/FTP service was installed. The existing Linux files/
layout were not intentionally changed. Bounded native GGUF reinspection passes;
check [track.md](track.md) and the download receipt for evidence. Native title
registration still requires a compatible active title launcher in this session.

The latest ordinary SystemService/login launch also returned `0x80940031` with
a valid logged-in user and no other running app. The exact staged title is now
`build-title-dense-gdn-v2`. Read-only metadata identifies the separate
`PPSA99000` as ProsperoStore; it was preserved. Which native title launcher is
currently enabled remains unconfirmed. Do not repeat AppInstUtil module-load
probes: two stalled before returning, and a firmware guard now disables that
diagnostic on 12+. See [CURRENT_STATE.md](CURRENT_STATE.md) for process identities,
backups and the latest health/launch evidence.
