# Native title dependencies

The title uses the native startup and clean-room runtime from PS5_Vulkan by
BlackBearReloaded and Mihawk-99, GPL-3.0-or-later, revision
f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed:
https://github.com/mihawk-99/PS5_Vulkan/tree/f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed

The public SDK platform layer is from Mihawk-99, GPL-3.0-or-later, revision
b83202be73e930050e00de0f1b4d9ec46c0391bf:
https://github.com/mihawk-99/PS5_PayloadSDK/tree/b83202be73e930050e00de0f1b4d9ec46c0391bf

The combined native executable is distributed under GPL-3.0-or-later. Its
original Strata bring-up sources retain their individual MIT notices. The
build retains the dependency licenses and source references alongside the title.
No proprietary runtime binary or firmware dump is used.

The optional `--gpu-check` build links Mesa/RADV from Mihawk-99's public port,
revision `1ba9874f478657ccf6da72ce55f0260164cc0bd0`. The title retains its build
provenance, source URL and license texts. That build runs a finite shader
arithmetic check after memory admission. It is not a full model engine.

This is a finite headless memory, storage and optional GPU admission application.
It cannot generate text yet. PPSA99584 is a
local development identity, not an official allocation. The installer refuses
an existing title directory and does not register titles or modify databases.
