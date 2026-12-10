#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Build the Strata dashboard as a native PS5 title on the pinned
# ps5-homebrew-ui application kit. This is the working app path: the kit's
# title CRT, runtime and OpenGL/AGC stack launch on the console where our
# hand-rolled title container did not.
#
# It fetches the kit at a fixed commit, installs the Strata design, sets the
# title identity, and builds dist/PPSA99584. Run it from anywhere; it does not
# modify the Strata engine sources.
#
# Environment:
#   PS5_OPENGL_PREFIX  an extracted ps5-opengl SDK to use instead of the
#                      pinned mirror below (must have manifest.sha256).
#   HUI_KIT            where to keep the kit (default .cache/ps5-homebrew-ui).
#   PS5_CLANG          host clang to use (default: clang).
#   USE_CCACHE=0       disable ccache if it is not installed.

set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd) # ps5-native/
kit=${HUI_KIT:-$root/.cache/ps5-homebrew-ui}
commit=bbe19054ee2e7ec069254775273aeb8846c4bd3e
title=PPSA99584

export PS5_CLANG=${PS5_CLANG:-clang}
export USE_CCACHE=${USE_CCACHE:-0}

if [[ ! -f $kit/Makefile ]]; then
    echo "==> [strata] Fetching ps5-homebrew-ui $commit" >&2
    mkdir -p "$(dirname "$kit")"
    archive=$(mktemp)
    curl -fsSL --retry 3 --max-time 300 \
        "https://codeload.github.com/Phononenom/ps5-homebrew-ui/tar.gz/$commit" \
        -o "$archive"
    rm -rf -- "$kit"
    mkdir -p "$kit"
    tar -xzf "$archive" -C "$kit" --strip-components=1
    rm -f -- "$archive"
fi

echo "==> [strata] Setting identity $title (Strata)" >&2
TITLE_ID=$title APP_NAME=Strata CONTENT_SUFFIX=STRATANATIVE0001 \
    make -C "$kit" init

echo "==> [strata] Installing the Strata design" >&2
cp "$here/strata.cpp" "$kit/src/concepts/strata.cpp"
cp "$here/strata_live.h" "$kit/src/strata_live.h"
cp "$here/strata_live.cpp" "$kit/src/strata_live.cpp"
python3 - "$kit/src/concepts/concepts.hpp" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
needle = "std::unique_ptr<app::Concept> make_aurora(app::Context &context);"
if "make_strata" not in text:
    text = text.replace(needle, "std::unique_ptr<app::Concept> make_strata(app::Context &context);\n" + needle)
path.write_text(text)
PY

cat > "$kit/src/concepts/registry.cpp" <<'EOF'
// ps5-homebrew-ui - The list of UI designs, in switcher order.
// SPDX-License-Identifier: GPL-3.0-or-later

#include "concepts/concepts.hpp"

namespace hui::app
{

std::span<const ConceptFactory> concept_registry()
{
    // The kit's shell requires at least two designs for its L1/R1 switcher
    // test. Strata is first, so the app opens on it; the second is the kit's
    // own dashboard, a useful control if the Strata screen ever regresses.
    static constexpr ConceptFactory kFactories[] = {
        concepts::make_strata,
        concepts::make_dashboard,
    };
    return kFactories;
}

} // namespace hui::app
EOF

# The host Clang here is 22; its builtins archive calls the bounds-checked
# string entry points, which the console libc does not export.
shims="$kit/src/runtime/runtime_shims.c"
if ! grep -q '__memset_chk' "$shims"; then
    printf '\n\n' >> "$shims"
    cat "$here/runtime_chk.c" >> "$shims"
fi

# The original ps5-opengl 1.0.2 release is gone. PS5LM republished the 1.0.0
# extracted SDK; its file manifest is checked by the kit's prepare step.
if [[ -z ${PS5_OPENGL_PREFIX:-} ]]; then
    cache="$kit/.deps/ps5-opengl"
    sdk="$cache/ps5-opengl-sdk-1.0.0/sdk"
    if [[ ! -f $sdk/manifest.sha256 ]]; then
        mkdir -p "$cache"
        archive="$cache/ps5-opengl-sdk-1.0.0-extracted.tar.gz"
        curl -fL --retry 2 --max-time 600 \
            "https://github.com/cobanov/PS5LM/releases/download/deps-ps5-opengl-1.0.0/ps5-opengl-sdk-1.0.0.tar.gz" \
            -o "$archive.part"
        echo "a3ce70a1d3278a2367c3135f034d4925dc85cc4bda30916f44aa474d37241053  $archive.part" |
            sha256sum --check --status
        tar -xzf "$archive.part" -C "$cache"
        rm -f -- "$archive.part"
    fi
    export PS5_OPENGL_PREFIX=$sdk
fi

echo "==> [strata] Preparing ps5-opengl" >&2
make -C "$kit" opengl

echo "==> [strata] Building the title" >&2
make -C "$kit"

echo "App folder: $kit/dist/$title"
