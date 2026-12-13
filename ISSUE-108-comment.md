### Related: same regression window, same SME gating — second symptom is a crash in the matmul large kernel

While running our PP-OCRv6 text-det pipeline (83 convolutions via `gobackend`, `GOEXPERIMENT=simd`, darwin/arm64), we hit an **intermittent panic** (~1 in 6 pages) that tracks this issue's regression window and gating exactly, but surfaces in the **matmul large kernel** rather than conv, and as a crash rather than wrong values:

```text
panic: runtime error: slice bounds out of range [:128] with capacity 0

goroutine 41 [running]:
.../dot/matmul/neon.neonLargeMatrixSliceFloat32(...)
    compute@v0.1.41/internal/gobackend/dot/matmul/neon/large.go:1722
.../dot/matmul/neon.neonLargeParallelWithParamsFloat32.func3()
    .../large.go:842
.../scheduler.(*Scheduler).fanOut.func5() / workerLoop
    .../scheduler/scheduler.go:621/198
```

Isolation (single page, looped):

- `GOMLX_GO_SIMD_SME=false` → **15/15 clean** (same gating as this issue)
- compute **v0.1.25** → **20/20 clean** (matches the bisect table above: regression starts at v0.1.26 / PR #63)
- compute v0.1.41 → panic at ~1/6 runs under concurrent load
- **linux/amd64** (AVX2 asm via `GOAMD64=v3`, `GOEXPERIMENT=simd`) → **20/20 clean**, same as this issue's x86 results

The faulting line is an `accumBuffer[:accumPanelStride]` / `packedOutput[:accumPanelStride]` tile slice with **capacity 0** — the per-worker tile buffer is unallocated (or already reset) when the scheduler worker reaches it. The same function calls `neonPackLHSSME(..., useSME)` a few lines above, so the SME path is in play here too.

So: same regression window, same gating, different symptom (crash vs wrong values) and different code path (matmul-large tile buffers vs conv SME streaming). Flagging it here since a fix for this issue should be validated against the crash as well; happy to split into a separate issue if you prefer.
