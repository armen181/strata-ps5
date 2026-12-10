# The PC-side tool box for build-ssd.sh: mmdebstrap and the file system tools, from the same Ubuntu as the SSD.
FROM ubuntu:26.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    mmdebstrap e2fsprogs dosfstools ca-certificates gnupg ubuntu-keyring util-linux fdisk rsync python3 file zstd \
    && rm -rf /var/lib/apt/lists/*
