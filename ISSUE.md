# Submitted as gomlx/compute#108 — this file mirrors the issue body.

---

With `GOEXPERIMENT=simd` on darwin/arm64, `gobackend` Conv executions are nondeterministic: a single Executable with one `graph.Convolve`, executed repeatedly with identical inputs on a fresh backend (no `Finalize`, no sharing, no ONNX) returns a different output on almost every call. A same-size `graph.MatMul` on the same hardware is bit-stable.

**Minimal repro (no model file needed):** https://github.com/3th1nk/gomlx-exec-pollution-repro

```sh
GOEXPERIMENT=simd go run ./nativerepro
```

```text
Conv 3x3 (256x896x32 -> ch64)         20 rounds -> 19 distinct outputs, maxDelta=8.941e-07 [NONDETERMINISTIC]
MatMul (256x512)·(512x512) [control]  20 rounds ->  1 distinct outputs, maxDelta=0 [OK]
```

In a deep conv stack (our PP-OCRv6 text-det model: 83 Conv + 2 ConvTranspose via a hand-rolled ONNX loader, `GOEXPERIMENT=simd go run . model.onnx a.png b.png`) this compounds into grossly wrong outputs: 10/10 processes polluted, diffs up to ~1.0 (full scale on probability maps), which rounds/inputs get hit varies per process. In production OCR this silently drops 20+ detection boxes.

**Isolation matrix** (same programs, same inputs):

| Configuration | Result |
|---|---|
| gobackend + `GOEXPERIMENT=simd` | broken |
| gobackend **without** `GOEXPERIMENT=simd` | clean (bit-identical) |
| gobackend + simd + `GOMLX_GO_SIMD_SME=false` | **clean** |
| gobackend + simd + `GOMAXPROCS=1` | **clean** |
| gobackend + simd + `GODEBUG=asyncpreemptoff=1` | still broken |
| gobackend + simd + `GOMLX_GO_SIMD_NEON=false` (SME-only) | still broken |
| onnxruntime backend (compute-onnx) + simd | clean |
| **linux/amd64** (AVX2/AVX-512 asm active) + `GOEXPERIMENT=simd` | clean — diff exactly 0, all three programs |

**Localization:** the Conv forward path has its own SME execution strategy that, unlike matmul, permits **two concurrent streaming-SME workers per L2 cluster**:

```go
// internal/gobackend/ops/neon/conv_arm64.go:1038 (execConvStandardSME)
clusterID, useSME, isEfficiencyCore := simdarch.AcquireSMEWithLimit(2, 1)
```

whereas matmul's SME path admits a single user per cluster and spins for it (`dot/matmul/neon/sme_arm64.go:285`, `AcquireSMEWithSpin(SMEWorkersPerCluster, SMEWorkersPerCluster, ...)` with `SMEWorkersPerCluster = 1`) and is bit-stable in all our tests.

**History/intent (from your git history):** the `(2, 1)` limit is a deliberate performance feature, introduced in PR #55 (Nov 2026) whose doc comment says it exists "for two-stage pipelines (such as ConvGeneral) where each SME worker spends substantial time on its private CPU core packing LHS before entering SMSTART" — i.e. it bets that two workers' streaming-SME phases barely overlap. PR #63 (shipped in v0.1.26) then centralized the lock into `simdarch` and replaced the core-tier attribution (a ~300 ns timing probe, `smeProbeCoreClockTicks`, up to v0.1.25 → `TPIDR_EL0` since) while carrying conv's `(2, 1)` over unchanged. Empirical bisect on the same M4 with the native repro (`GOEXPERIMENT=simd`, 3 runs each):

| compute | conv SME locking | Result |
|---|---|---|
| v0.1.23 | `SMEAcquireCluster()` exclusive (limit 1) | clean |
| v0.1.24 (PR #55 introduces `(2,1)`) | counter limit, timing-probe attribution | clean |
| v0.1.25 | same | clean |
| **v0.1.26 (PR #63)** | same `(2,1)`, TPIDR_EL0 attribution, 5-tier hybrid scheduling, split scheduler queues | **nondeterministic** |

So the regression window starts at **v0.1.26 / PR #63**. We also note the tracker's prior SME silent-wrong-results precedent (#94, fixed; #96, open).

Supporting bisects on a single native Conv:

- `GOMLX_GO_SIMD_SME=false` → clean ⇒ the SME path is required.
- `GOMAXPROCS=1` → clean ⇒ the same FMOPA kernels in isolation are correct; the corruption needs ≥2 workers.
- `GODEBUG=asyncpreemptoff=1` → still broken ⇒ the Z31 signal-canary retry protocol is not the trigger.
- `GOMLX_GO_SIMD_NEON=false` → still broken ⇒ not an SME×NEON mixing problem.
- A single Conv alone shows ~1e-6 round-to-round differences; deep stacks compound these (plus occasional larger corruption events) into full-scale wrong outputs.
- The identical programs on **linux/amd64** with `GOEXPERIMENT=simd` (AVX2/AVX-512 assembly, 16 workers) are clean with round-to-round differences of **exactly zero** — the x86 Conv path doesn't even show the ~1e-8 accumulation-order jitter. The linux run also reproduces the darwin/arm64 majority outputs exactly (output sums 48.1 / 102.1), confirming which side of the diff is wrong on arm64.

**Working hypothesis (unverified — the `(2, 1)` limit is hardcoded, we could not flip it to `(1, 1)` from outside):** two threads in SME streaming mode sharing one L2 cluster's SME unit interfere on Apple M4, and/or the per-cluster counter invariant is broken by macOS thread migration — `runtime.LockOSThread()` pins goroutine-to-thread but nothing pins the thread to a core/cluster, and `CurrentSMECluster()` (TPIDR_EL0) is sampled once at acquire time. The TPIDR_EL0-based attribution introduced in #63 is our prime suspect for why v0.1.26 changed behavior where v0.1.24/25 with the same `(2, 1)` were clean. We'd be grateful if you could test conv forward with `AcquireSMEWithLimit(1, 1)`/spin semantics; we're happy to run any patch through the repro.

**Contract-relevant observations:**

- Execution on gobackend is not deterministic even when correct: rounds that agree to ~1e-8 still differ in every output element depending on how tiles land on the SME vs NEON paths. If that's expected (parallel accumulation order), it may be worth documenting; the SME corruption is a separate, correctness-level failure.
- Single-run reference outputs are not trustworthy either (~40% of processes produce a wrong single-run reference in our tests), so any repro comparing a "polluted" run against a single reference run should use majority/self-consistency instead.

**Verified workarounds:** `GOMLX_GO_SIMD_SME=false`, `GOMAXPROCS=1`, or building without `GOEXPERIMENT=simd` — all bit-stable across our scenarios. "Execute twice and keep the second result" is *not* reliable (in a 10-round test, round 2 matched round 1 in 1/10 runs).

Happy to provide traces, perf numbers with SME disabled, or test patches.
