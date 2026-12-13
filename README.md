# gomlx gobackend (+GOEXPERIMENT=simd, darwin/arm64): Conv outputs are nondeterministic — same Executable, same input, different results on every call

Verified minimal reproduction for a suspected bug in
[gomlx/compute](https://github.com/gomlx/compute) `internal/gobackend`
(v0.1.41, go1.27.5, `GOEXPERIMENT=simd`, darwin/arm64, Apple M4).

Three programs live in this repo:

- **`nativerepro/`** — no ONNX at all. A single `graph.Convolve` (3×3,
  channels-last, constant weights) executed repeatedly with identical input
  on a fresh backend returns a different output on almost every call. A
  same-size `graph.MatMul` is bit-stable. **Start here.**
- **`selfcheck/`** — hash-based self-consistency checker for the ONNX model:
  the same Executable + input is executed N times per scenario and we count
  *distinct outputs* (plus max element-wise deviation and an input-mutation
  check). Needs no ground truth, so it is the objective detector used for
  the matrix below. Scenarios: fresh backend with a single Executable and no
  releases (A/B), and the arming sequence (reference Executables run once +
  `Finalize`d, then the shape-Executables alone) (C/D).
  `GOEXPERIMENT=simd go run ./selfcheck [model.onnx] [rounds=10]`
- **`main.go`** — the original PP-OCRv6 text-det ONNX repro, kept because it
  shows the production impact (grossly wrong outputs in deep conv stacks).

`ppocr/` holds the PP-OCR pre-processing shared by `main.go` and
`selfcheck`; `onnx/` is a minimal protobuf reader for this model; `build/`
compiles the parsed graph to gomlx Builder ops (the official
`gomlx/ml/model/onnx` loader targets the onnxruntime backend, so it cannot
drive gobackend). The builder holds no cross-call state:
BatchNormalization is folded to constants at build time, the graph has no
variables, and input buffers are checksum-verified unmodified before/after
every execution.

## TL;DR of the verified facts

| Configuration (same program, same inputs) | Result |
|---|---|
| `GOEXPERIMENT=simd` + gobackend | **broken** — outputs differ per call |
| gobackend **without** `GOEXPERIMENT=simd` | clean (bit-identical every call) |
| `GOEXPERIMENT=simd` + `GOMLX_GO_SIMD_SME=false` | **clean** |
| `GOEXPERIMENT=simd` + `GOMAXPROCS=1` | **clean** |
| `GOEXPERIMENT=simd` + `GODEBUG=asyncpreemptoff=1` | still broken |
| `GOEXPERIMENT=simd` + `GOMLX_GO_SIMD_NEON=false` (SME-only) | still broken |
| `onnxruntime` backend (compute-onnx) + `GOEXPERIMENT=simd` | clean |
| **linux/amd64** (Kylin V10, 16C, AVX2+AVX512) + `GOEXPERIMENT=simd` | clean — diff **exactly 0** in all rounds, all three programs |

- The ONNX repro is polluted in **10/10 processes**; a *single native Conv*
  already returns bit-different output in ~19/20 consecutive calls
  (`nativerepro`).
- **Nothing about release/Finalize, shared backends, or multiple Executables
  is required**: a fresh backend with a single Executable and zero
  `Finalize` calls reproduces it, and per-Exec-backend isolation makes no
  difference. The `Executable` lifecycle contract (`Finalize` optional and
  idempotent) is irrelevant here.
- Within a process, the same `(Executable, input)` pair yields up to 10
  distinct outputs in 10 calls; the differences range from ~1e-9 (parallel
  accumulation-order noise, present even in otherwise-correct rounds) to
  **full-scale corruption** (max |Δ| ≈ 1.0 on probability maps in [0,1]).
- Reference outputs are not trustworthy either: across processes, the same
  input produced reference sums of 48.1 (×6), 12.88, 6.4e4, 28.96 and 124.6 —
  only the majority value appears to be correct. The linux/amd64 run (clean)
  produces exactly those majority values (48.1 / 102.1), confirming which
  side is wrong on darwin/arm64.
- The "execute twice and keep the second result" workaround we used in
  production is **not reliable**: in a 10-round self-consistency test, round 2
  matched round 1 in only 1/10 runs.

## Root-cause localization (black-box bisects + source reading)

The Conv op has its own SME implementation on darwin/arm64
(`ops/neon/conv_arm64.go: execConvGeneralSME` → `execConvStandardSME`, FMOPA
ZA-tile kernels). Its worker protocol allows **two concurrent streaming-SME
workers per L2 cluster**:

```go
// internal/gobackend/ops/neon/conv_arm64.go:1038 (execConvStandardSME)
clusterID, useSME, isEfficiencyCore := simdarch.AcquireSMEWithLimit(2, 1)
```

The matmul SME implementation, on the same hardware with the same workloads,
allows only **one** concurrent user per cluster and *spins* to get it
(`dot/matmul/neon/sme_arm64.go:285`,
`AcquireSMEWithSpin(SMEWorkersPerCluster=1, ...)`) — and it is bit-stable in
every test, including with NEON fallback disabled (SME-only).

Bisect results (single native Conv, 20 rounds; deeper models behave the same
but with larger deltas):

| Knob | Effect |
|---|---|
| `GOMLX_GO_SIMD_SME=false` | clean → the SME path is required |
| `GOMLX_GO_SIMD_NEON=false` (no NEON fallback; SME×SME concurrency only) | still broken → not an SME×NEON mixing problem |
| `GOMAXPROCS=1` (≤1 worker ⇒ no concurrent SME users) | **clean** |
| `GODEBUG=asyncpreemptoff=1` (no SIGURG preemption) | still broken → the Z31 "signal canary" retry protocol is not implicated |
| multi-worker (default) | broken |

Single-threaded execution (`GOMAXPROCS=1`) runs the same FMOPA assembly
kernels and is clean, so the per-tile kernels themselves produce correct
results in isolation. The corruption requires **≥2 workers using SME
concurrently**, which the Conv forward path explicitly permits
(`AcquireSMEWithLimit(2, 1)`).

The same three programs on **linux/amd64** with `GOEXPERIMENT=simd` enabled
(AVX2/AVX-512 assembly paths active, 16 workers) are clean with round-to-round
differences of **exactly zero** — the x86 Conv path doesn't even show the
~1e-8 accumulation-order jitter seen on darwin/arm64 in otherwise-correct
rounds. The defect is specific to the arm64 SME Conv execution strategy.

### Upstream intent & regression window (from the git history)

The `(2, 1)` limit is a **deliberate performance feature**, not an accident.
It was introduced in PR #55 (Nov 2026) with this doc comment:

> `SMEAcquireClusterWithLimit` ... allows specifying a higher concurrency
> limit on fast clusters (Super and Performance) for **two-stage pipelines
> (such as ConvGeneral) where each SME worker spends substantial time on its
> private CPU core packing LHS before entering SMSTART**.

i.e. the design accepts two streaming-SME workers per L2 cluster, betting
that their SMSTART phases barely overlap. PR #63 (Nov 2026, shipped in
**v0.1.26**) then centralized the lock into `simdarch` and — crucially —
**replaced the cluster-attribution method**: up to v0.1.25 the core's tier
was estimated with a ~300 ns timing probe (`smeProbeCoreClockTicks`,
measuring CNTVCT_EL0 ticks of NEON VFMLAs); since v0.1.26 it is read
directly from `TPIDR_EL0` (`(TPIDR_EL0 >> 12) & 0xff`). The conv call site
kept its `(2, 1)` unchanged through the refactor.

Empirical version bisect of `nativerepro` on the same M4
(`GOEXPERIMENT=simd`, 3 runs each):

| compute | gomlx | PRs in window | conv SME locking | Result |
|---|---|---|---|---|
| v0.1.23 | v0.1.28.27 | #52/#53 | exclusive `SMEAcquireCluster()` (limit 1) | clean ×3 |
| v0.1.24 | v0.28.28 | **#55** introduces `(2,1)` | counter limit, timing-probe attribution | clean ×3 |
| v0.1.25 | v0.28.29 | #62 | same | clean ×2 |
| **v0.1.26** | v0.28.30 | **#63** centralizes simdarch, TPIDR_EL0 attribution, 5-tier hybrid scheduling, split scheduler queues | same `(2,1)`, new attribution + scheduler context | **NONDETERMINISTIC ×3** |

So the regression window starts at **v0.1.26 / PR #63**. Note the upstream
tracker already has SME silent-wrong-results precedent: #94 (SME kernels
assuming 512-bit SVL, fixed) and #96 (still open).

Our working hypothesis (unverified — the limit is hardcoded, we could not
flip it to `(1,1)` from outside): on Apple M4, two threads in SME streaming
mode sharing one L2 cluster's SME unit corrupt each other's results, and/or
macOS thread migration across clusters breaks the per-cluster counter
invariant — `runtime.LockOSThread()` pins a goroutine to a thread but
nothing pins the thread to a core/cluster, while `CurrentSMECluster()`
(TPIDR_EL0) is sampled only once at acquire time. The TPIDR_EL0-based
attribution introduced in #63 is our prime suspect for *why* v0.1.26 changed
behavior where v0.1.24/25 with the same `(2, 1)` were clean.

Separately, even rounds that agree to ~1e-8 show bit-level differences in
every output element depending on how tiles were distributed between the SME
and NEON code paths — i.e. parallel execution on gobackend is not
deterministic even when it is correct. Fine for training noise, a problem
for reproducibility-sensitive inference.

## Reproduction

```sh
go mod tidy

# 0. native repro, no model file needed:
GOEXPERIMENT=simd go run ./nativerepro
#   → Conv: ~19/20 rounds with distinct outputs; MatMul control: 1/20
#   control runs that are clean:
#     GOEXPERIMENT=simd GOMLX_GO_SIMD_SME=false go run ./nativerepro
#     GOEXPERIMENT=simd GOMAXPROCS=1 go run ./nativerepro
#     go run ./nativerepro   # without GOEXPERIMENT=simd

# 1. ONNX repro (production-shaped; deep conv stack shows gross corruption):
mkdir -p models
curl -L -o models/PP-OCRv6_det_small.onnx \
  "https://modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx"

# 2. run. Test images are synthesized on first run if missing
#    (img1 900×260 → 896×256 input, img2 822×14196 → 224×4000 input):
GOEXPERIMENT=simd go run . models/PP-OCRv6_det_small.onnx img1.png img2.png
```

Typical `nativerepro` output (gobackend, `GOEXPERIMENT=simd`, M4):

```text
Conv 3x3 (256x896x32 -> ch64)   20 rounds -> 19 distinct outputs, maxDelta=8.941e-07 [NONDETERMINISTIC]
MatMul (256x512)·(512x512) [control]  20 rounds ->  1 distinct outputs, maxDelta=0 [OK]
```

Typical ONNX repro output (same flags; the diff is against single-run
references on separate fresh backends, which are themselves sometimes wrong —
see above):

```text
input1 896x256 (688128 values), input2 224x4000 (2688000 values)
output1 sum=48.1 absmax=0.001659, output2 sum=102.1 absmax=0.0007058 (non-trivial outputs required for detection)
round 1: input1 diff 0.156, input2 diff 0.000297  [POLLUTED]
round 2: input1 diff 0.156, input2 diff 0.997     [POLLUTED]
round 3: input1 diff 0.156, input2 diff 0.00421   [POLLUTED]
```

Typical `selfcheck` output (gobackend, `GOEXPERIMENT=simd`, M4 — same
program, 10 calls per scenario):

```text
A fresh backend, exec1, no releases          10 rounds -> 10 distinct outputs (maj= 1), maxDelta=0.9989 [NONDETERMINISTIC]
B fresh backend, exec2, no releases          10 rounds -> 10 distinct outputs (maj= 1), maxDelta=0.001224 [NONDETERMINISTIC]
C armed (refs Finalize'd), exec1             10 rounds -> 10 distinct outputs (maj= 1), maxDelta=0.003809 [NONDETERMINISTIC]
D armed (refs Finalize'd), exec2             10 rounds -> 10 distinct outputs (maj= 1), maxDelta=0.004137 [NONDETERMINISTIC]
```

Same command on linux/amd64: `1 distinct outputs (maj=10), maxDelta=0 [OK]`
for all four scenarios.

## What we ruled out

- **The onnxruntime backend**: the identical program on
  `onnxbackend.New("")` backends ran clean (4 configs × 10 rounds
  bit-identical), including the armed/shared-backend scenarios.
- **GOEXPERIMENT without simd / no SIMD asm**: `GOMLX_GO_NEON_ASM=false`
  disables the handwritten kernels; results then still vary between rounds
  but only by ~1e-8 (parallel accumulation order), never by the corruption
  magnitude seen with SME enabled.
- **Release/Finalize lifecycle**: not required at all (see TL;DR). The
  `backendtest.TestFinalize`-style arming sequence makes no difference.
- **Async signal/preemption** (`GODEBUG=asyncpreemptoff=1`): still broken;
  the SME kernels' Z31 signal-canary retry protocol is not the trigger.
- **ONNX/parsing/preprocessing**: the native repro bypasses all of it.
- **Input-buffer mutation**: input checksums are identical before/after
  every call.
- **Builder state**: the compiled graph is a pure function (BN folded to
  constants, no variables/`model.Store` entries).
- **Data races** (Go-level): `go test -race` is clean on our production
  repro; the corruption happens inside a single op's worker pool.

## Workarounds (verified)

1. `GOMLX_GO_SIMD_SME=false` — clean in all our tests (4 scenarios × 10
   rounds, bit-identical; perf cost: Conv loses its SME path).
2. `GOMAXPROCS=1` — clean, but destroys inference throughput.
3. Build without `GOEXPERIMENT=simd` — clean.

The "run every inference twice and keep the second result" workaround from
our production pipeline is **not** reliable in controlled tests (see TL;DR);
it only appeared to work because the polluted outputs happened to cluster.

## Production impact

Our PP-OCRv6 pipeline (det at several input sizes + cls + rec, 8 Executables
cached per document, one shared backend) intermittently loses 20+ detection
boxes and degrades recognition to garbage. The first execution of an
Executable is the typical victim, but any round can be hit; outputs across
rounds of the same Executable disagree at up to full scale.

Happy to test patches (in particular: conv forward with
`AcquireSMEWithLimit(1, 1)`/spin, to confirm the hypothesis) or provide more
traces.

## Second symptom observed: matmul-large crash (2026-12-13)

Running the same PP-OCRv6 det pipeline (83 convolutions, `GOEXPERIMENT=simd`,
darwin/arm64, compute v0.1.41) as a CLI process, an **intermittent panic**
hits at ~1/6 pages. Unlike the wrong-values symptom above, this one **crashes
the process**, and the stack lands in the **matmul large kernel** (the path
that 1×1 convolutions expand into), not conv:

```text
panic: runtime error: slice bounds out of range [:128] with capacity 0

goroutine 41 [running]:
.../gobackend/dot/matmul/neon.neonLargeMatrixSliceFloat32(...)
    compute@v0.1.41/internal/gobackend/dot/matmul/neon/large.go:1722
.../gobackend/dot/matmul/neon.neonLargeParallelWithParamsFloat32.func3()
    .../large.go:842
.../scheduler.(*Scheduler).fanOut.func5() / workerLoop
    .../scheduler/scheduler.go:621 / 198
```

The faulting line slices a per-worker tile buffer
(`accumBuffer[:accumPanelStride]` / `packedOutput[:accumPanelStride]`) with
**capacity 0** — the buffer is unallocated (or already reset) by the time a
scheduler worker reaches it. The same function calls
`neonPackLHSSME(..., useSME)` a few lines above.

Isolation (single page looped, same binary):

| Configuration | Result |
|---|---|
| darwin/arm64, compute v0.1.41, concurrent load | panic ~1/6 runs |
| darwin/arm64, `GOMLX_GO_SIMD_SME=false` | **15/15 clean** |
| darwin/arm64, compute **v0.1.25** | **20/20 clean** |
| **linux/amd64** (E5-2680 v4, `GOAMD64=v3`, AVX2 asm) | **20/20 clean** |

Same regression window (v0.1.26 / PR #63), same SME gating, different
symptom (crash vs wrong values) and different code path (matmul-large tile
buffers vs conv SME streaming). No standalone native repro for the crash
yet — observed through the real pipeline; a small matmul-only reproducer is
follow-up work. Filed as a comment on gomlx/compute#108.
