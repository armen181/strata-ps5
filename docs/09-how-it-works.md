# 9. How it works, and what was tried

The full record, with every measurement, is in [`qwen4/notes/`](../qwen4/notes). This page is the summary.

## Where the model lives

Qwen4-35B-A3B has 40 layers with 256 experts each (10,240 experts, 12.1 GB in IQ3_XXS) plus dense weights; each token
uses a handful of experts per layer. The console has 14.4 GiB of RAM for everything, shared by CPU and GPU, so the
experts sit in three tiers:

| Tier | Size | How the GPU reads it |
| --- | --- | --- |
| GPU memory ("expert cache") | 3,000 MiB (`--expert-cache`) | directly; the starting set comes from the profile, the adaptive tier swaps in hot experts as the conversation goes |
| RAM tier, page-locked | 3.3 GiB (`--resident-budget-gib`) | over the bus, straight from RAM (`--pcie-mode direct`) |
| M.2 (`experts.bin`) | the rest (~6 GB) | read with O_DIRECT into page-locked buffers when a layer routes to them; the GPU computes them from there (`STRATA_PS5_STAGE_PCIE`); the buffer pool grows into a cache of recently read experts (`STRATA_PS5_STAGE_GROW`) |

The K/V cache (int8) is allocated in 2 MiB steps as the conversation grows (`--kv-grow`) and trimmed afterwards, so a
short chat leaves the RAM to the experts and a 256K conversation still fits. The 970 MiB embedding table stays on the M.2;
its rows are read on demand (`STRATA_PS5_EMBED_STAGED`). Free RAM during a 250K prompt stays above 1.2 GiB.

## One answer step

The drafter (Qwen's own draft layer, run as a small model) proposes 3 tokens; the model checks the 3 plus one more in a
single pass and keeps the ones it agrees with: ~2.7 tokens per step on code, fewer on prose. A step takes ~37 ms, of
which ~32 ms is GPU work: experts in GPU memory ~6 ms, waiting for M.2 reads ~6 ms, the hyper-connection read ~5 ms,
output head ~2 ms, draft ~2 ms, adaptive tier ~2 ms. The expert kernels run at about a third of the memory bandwidth:
decoding the IQ3/IQ2/IQ1 formats (codebook lookups) is the limit, not reading them.

## Pictures and RAM

The picture reader needs ~1.4 GiB while it runs (951 MiB of GPU memory). It starts with the first picture: the server
asks the engine for room (`elastic_mib` 3100), and the engine

1. gives back the read buffers its cache grew (they are `mmap`ed, so the memory really returns to Linux),
2. gives back the last 1,200 MiB of its RAM tier (`STRATA_PS5_RAM_TAIL_MIB`; ~1,060 of the least used experts, which
   are read from the M.2 meanwhile), and
3. keeps its buffer pool small while the reader runs (`STRATA_PS5_HOLD_STAGE_CAP`).

With `"shared_ram": true` in the config's `vision` section (the default since 17 Dec 2026) the server also looks at the RAM
first. When less than `stop_below_mib` (2,700) is free after the engine made room, the reader stops right after each picture
instead of after 120 s, and when there is too little to read the picture at all, the picture is left out: the model gets a
short note in its place and the conversation goes on. Free at that point on this console: 2.9-3.1 GiB in short chats,
2.2-2.5 GiB from about 100K tokens on. It also stops before a prompt of more than 65,536 tokens (`stop_above_tokens`), and at the
start of any request when it has been idle for 120 s.

When the reader stops (120 s without a picture), the engine reads those experts back from the files (~0.3 s). The
same parts are given back when a long conversation's K/V needs the room, and taken back when it shrinks. The answers are
bit-identical whether the parts are in RAM or not (checked with the exact test of [08](08-tests.md)).

One detail that cost a day: after `hipHostUnregister` the GPU driver still tracks the range and faults the pages back
in within ~2 s if they were only `MADV_DONTNEED`ed. A part is therefore unmapped and mapped fresh at the same address.

## The switches

The config's `env` section. "patch" = added by `ps5-qwen4-strata-v0229.patch` (opt-in; off without the variable),
"Strata" = an upstream switch. All the ones marked "same output" were checked with the exact test and the
teacher-forced comparison.

| Switch | From | What | Output |
| --- | --- | --- | --- |
| `STRATA_PIN_RESERVE_GIB=1`, `STRATA_STAGE_PIN=1` | Strata | page-lock the whole RAM tier; M.2 reads land in page-locked buffers | same |
| `STRATA_PS5_STAGE_PCIE=1` | patch | the GPU computes the M.2-read experts from the read buffers (was: the CPU), overlapped with the reads | same tokens on every run |
| `STRATA_PS5_STAGE_NC=1` | patch | the read buffers as non-coherent page-locked memory | same |
| `STRATA_PS5_DIRECT_DST=1` | patch | O_DIRECT reads straight into those buffers, no CPU copy (+16-21 % decode) | same |
| `STRATA_PS5_STAGE_GROW=768` | patch | the read-buffer pool grows into an LRU cache of M.2 experts (up to 768 more buffers; trimmed before long prompts and when RAM runs low) | same |
| `STRATA_PS5_KV_GROW_RESIDENT=1`, `STRATA_PS5_MAP_GUARD=1` | patch | `--kv-grow` beside the RAM tier; a short settle before new K/V memory is first used (fixed the long-answer GPU faults of kernel 7.2.3) | same |
| `STRATA_PS5_POOLED_ELASTIC=1` | patch | the long-context index keys grow with the K/V instead of being allocated for 256K up front | same |
| `STRATA_PS5_EMBED_STAGED=1` | patch | embedding rows read on demand (970 MiB of RAM saved) | same |
| `STRATA_PS5_GEMM=1` | patch | a gfx1013 matrix kernel for prompts (2.5x rocBLAS on this GPU) | rounding (near-tie tokens) |
| `STRATA_PS5_EXPERT_BATCH=8` | patch | prompt expert products in groups of 8 experts per launch | rounding (summation order) |
| `STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_LM_HIP=1`, `STRATA_PREFILL_LM_TOKENS=8192` | Strata | prompts layer by layer over 8,192-token chunks (each expert read once per chunk) | same as 4096 chunks |
| `STRATA_ATTN_PRE75=1` | Strata | Strata's newer attention kernel (DPP lane exchange) on this GPU (+7 % prompt) | same |
| `STRATA_PS5_PATTN=1` | patch | Strata's split attention kernel for prompts, ported to this GPU (wave32): the attention part of a 35K prompt takes 3.2 s instead of 11.2 s | same |
| `STRATA_SCORES_THREAD=1`, `STRATA_PS5_SCORES_THREAD_MIN_BLOCKS=1024` | Strata, patch | scores the context blocks on a thread for long prompts (+13 % at 144K) | same |
| `STRATA_PS5_GEMM_TAIL=1` | patch | a smaller matrix tile for experts with few rows left (+2 % prompt) | same |
| `STRATA_PS5_LM_IMAGE=1` | patch | prompts with pictures layer by layer too (+10 % prompt) | rounding (picture prompts only) |
| `STRATA_PS5_MMVQ_WAVE=2` | patch | one wavefront per row for the dense matrix-vector products | same |
| `STRATA_EXP_MODE=8`, `STRATA_PS5_PCIE_FULL=1` | Strata, patch | the fused gate/up + shared-memory down expert kernels, also for RAM-tier experts | same |
| `STRATA_ROUTE_WIN=1`, `STRATA_LOOKAHEAD=0`, `STRATA_VERIFY_DEVICE_PLAN=1` | Strata | routing for the whole verify window at once, no router look-ahead, the expert plan built on the GPU | same |
| `STRATA_SPEC_COST=1` | Strata | each step's draft length by expected tokens per millisecond (from measured costs), not a fixed probability threshold | rounding (window size); the exact test turns it off |
| `STRATA_PS5_RAM_TAIL_MIB=1200`, `STRATA_PS5_HOLD_STAGE_CAP=128` | patch | the releasable RAM-tier tail and the buffer cap while the picture reader runs | same |
| `STRATA_RESIDENT_HEADROOM_GIB=1`, `STRATA_UMA_RESERVE_GIB=1` | Strata | RAM kept free beside the tiers | - |
| `HSA_ENABLE_SDMA=0`, `GPU_MAX_HW_QUEUES=1` | ROCm | no copy engines, one hardware queue (what works on this GPU) | - |

The patch also has two switches that the config leaves **off**: `STRATA_PS5_KV_DEMOTE=1` with `STRATA_RAM_ADAPT=1` keeps the
experts that a long conversation pushes out of GPU memory in RAM instead of reading them from the M.2. Measured: at
200K tokens follow-up answers are ~10 % faster and the first answer after the prompt 15-65 % faster, at 100K nothing changes,
and short chats are 3-5 % slower. The results are the same bits (three 110K-token requests, 200 positions each). Worth trying
if you mostly work above 150K tokens.

The patch also contains: the q5_1 K/V format (`--kv q5_1`, Hadamard-rotated, 768 bytes per cell), the engine's RAM
handling for the picture reader (`VRAM` command), the PS5 drafter tool `mtp_qwen4_rt_ps5.py`, gfx1013 build fixes, the
web page's K/V labels, and the fix of an engine deadlock (below).

## K/V cache formats

Teacher-forced against an fp16 K/V run, 13,651 positions:

| K/V | top-1 agreement | KL | 256K fits? |
| --- | ---: | ---: | --- |
| fp16, rounding control (a second fp16 run with other rounding) | 0.858 | 0.257 | - |
| **int8** (default) | 0.852 | 0.272 | yes (with `ttm.pages_limit`), lowest free RAM 1.2 GiB |
| q5_1 (rotated) | 0.849 | 0.290 | yes, but only ~300 MiB free at 256K |
| q4_0 (the earlier default) | 0.824 | 0.360 | yes |

## Kernel and driver

- **Linux 7.3.3** with ps5-linux-patches `da36fbe`: the gfx1013 TLB flush fix (when a process's GPU address space
  changed, the driver did not invalidate the GPU's translations on this chip), GPU clock up to 2230 MHz, CPU clock control.
- **`gfx1013-runlist-flush.patch`** (ours, opt-in, `amdgpu ps5_gfx1013_runlist_flush=3`): rebuilds the compute runlist
  after every KFD/SVM map and unmap so the GPU drops stale translations. Written for kernel 7.2.3 (idea from the BC-250
  community); kept on with 7.3.3.
- **`ps5-tmr-reclaim.patch`** (from [ps5-bazzite-deck](https://github.com/VivaLaVent/ps5-bazzite-deck), GPL-2.0-only):
  reads the loader's preserved TMR table (HPSM) during early boot and releases the reserved DRAM around the
  hardware-protected TMR ranges back to Linux — the base/Slim 16 MiB-1 GiB window and the Pro DDR5 windows. Unrecognized
  layouts are left unchanged without probing; invalid tables keep the conservative window. It only pays off on newer
  firmware: on firmware <= 7.x with linux-loader 2.5 it *lowers* MemTotal (7991984 kB -> 7053064 kB), while on
  firmware > 7.x with a recent loader it reclaims the window back — hence the two kernel builds in `make-kernel.sh`
  (`--no-tmr` = Option A for firmware <= 7.x + loader 2.5, `--tmr` = Option B for firmware > 7.x + a recent loader).
- **`ttm.pages_limit`** and **`amdgpu.no_system_mem_limit`**: see [03](03-linux-ssd.md).

## Problems found and fixed

| Problem | Cause | Fix |
| --- | --- | --- |
| GPU page fault in long answers (~40-80K context) | a new K/V memory chunk used while the driver was moving the GPU's memory | `STRATA_PS5_MAP_GUARD` (0 of 164 stress grows faulted), then the kernel's TLB fix |
| the engine stopped ("no progress for 60 s") when RAM ran low during an answer | a deadlock: freeing a page-locked buffer under a lock waits for the GPU, the GPU waited for the host, the host for the lock | the trim is deferred to the next quiet point |
| the same stop in normal chats, with RAM free ([issue #2](https://github.com/armen181/strata-ps5/issues/2), fixed 17 Dec 2026) | the same deadlock on another path: the thread that grows the read-buffer pool (`STRATA_PS5_STAGE_GROW`) page-locked a buffer nobody needed and freed it again under the lock | that thread no longer frees page-locked memory, and every other place frees it after the lock is released; `tools/test_ps5_grower.py` (in the patched Strata tree) reproduces it without a GPU |
| the service stopped when a picture came into a long conversation (seen on 10 Dec 2026) | out of RAM: the reader was started although the engine had no RAM to give, and every killed server left its picture files in `/tmp`, which is RAM | since 17 Dec 2026 `"shared_ram": true` (above), and the server removes the files of dead servers when it starts. The crash did not come back in two tries with the old version, so this is a protection, not a proven cure |
| sometimes slightly different results for the same prompt, mostly after long prompts (fixed 17 Dec 2026) | `STRATA_VERIFY_DEVICE_PLAN=1` lets the GPU start layer 1 without waiting for the host when every expert of layer 0 is in GPU memory. The host was then still reading the new words' n-gram rows from the M.2, so layer 1 used the rows of the words before, and the conversation's state stayed wrong from there on. Also in upstream Strata v0.2.29 | layer 1 waits for the rows (`STRATA_PLE_FENCE=0` turns the wait off, to compare) |
| after a picture the reader never stopped while requests followed each other without a pause: long prompts had ~1 GiB less RAM (lowest 251 MiB, in a 250K prompt after a picture and six long chats), and Q4_K_S answered about 25 % slower (fixed 17 Dec 2026, second update) | a timer stopped the idle reader, and it only got a turn when no request was running | the request itself stops the reader before its prompt is read (`_vision_before_prompt` in `server.py`): 927 MiB in the same order, 1.3-1.8 GiB when the 250K prompt comes right after the picture |
| freed RAM did not come back | glibc kept freed buffers; the GPU driver re-faulted unregistered pages | `mmap`ed buffers + `malloc_trim`; unmap and map fresh |
| int8 at 256K refused, multi-second GPU pauses | the kernel let the GPU use only half the RAM | `ttm.pages_limit=2621440` |
| picture reader refused GPU memory with RAM free | the compute driver's system limit counts the page-locked tier | `amdgpu.no_system_mem_limit=1` |

## What was tried for more speed

The goal after this setup was 80 tok/s decode with the output unchanged. Measured and dropped (no gain, or not
exact): a 1 GiB larger RAM tier (+10-15 % on the command line, nothing in the server: the read-buffer cache already
does that job), CPU boost and the GPU performance governor, the router look-ahead, overlapping the adaptive tier's
copies with decode (the copies share the GPU's only queue), adaptive-tier tuning (changes which experts are in GPU
memory, so it changes rounding), staged codebook tables (-1 to -2 %), more rows per block in the down kernel (-2.9 %
of the expert kernel time, ~0.5 % of a step; not adopted yet). What is left is small: the output head and the drafter
(a few %). Larger gains would need changes that alter rounding (accepted only with the teacher-forced proof), or a
faster expert format at the cost of fewer experts in GPU memory.
