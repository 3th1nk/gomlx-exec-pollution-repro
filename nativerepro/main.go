// nativerepro: minimal native repro of gobackend's Conv-SME nondeterminism.
//
// No ONNX, no release/Finalize, no shared backends, no multiple Executables:
// a single Executable with ONE graph.Convolve (3x3, channels-last, constant
// weights) executed repeatedly with the same input on a fresh backend returns
// different outputs on almost every call when compiled with
// GOEXPERIMENT=simd on darwin/arm64 (Apple M4), compute v0.1.41.
//
// A graph.MatMul of comparable size, which runs on the same SME hardware but
// through dot/matmul's AcquireSMEWithSpin(SMEWorkersPerCluster=1) protocol,
// is bit-stable across all rounds. The Conv implementation instead allows two
// concurrent streaming-SME workers per L2 cluster
// (ops/neon/conv_arm64.go: simdarch.AcquireSMEWithLimit(2, 1)).
//
// Usage:
//
//	GOEXPERIMENT=simd go run ./nativerepro           # nondeterministic Conv
//	GOEXPERIMENT=simd GOMLX_GO_SIMD_SME=false go run ./nativerepro   # clean
//	GOEXPERIMENT=simd GOMAXPROCS=1 go run ./nativerepro              # clean (single worker)
//	go run ./nativerepro                             # clean (no goexperiment.simd -> no SME)
package main

import (
	"fmt"
	"hash/fnv"
	"math"
	"math/rand"

	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
)

func hashF32(f []float32) uint64 {
	h := fnv.New64a()
	b := make([]byte, 4)
	for _, v := range f {
		bits := math.Float32bits(v)
		b[0], b[1], b[2], b[3] = byte(bits), byte(bits>>8), byte(bits>>16), byte(bits>>24)
		h.Write(b)
	}
	return h.Sum64()
}

// repeatRuns builds one Executable, executes it `rounds` times with identical
// inputs, and counts bit-identical outputs. A deterministic backend must
// return 1 distinct output.
func repeatRuns(label string, build func(g *graph.Graph, x *graph.Node) *graph.Node,
	in *tensors.Tensor, rounds int, maxDeltaOut *float64) {
	backend, err := gobackend.New("")
	if err != nil {
		panic(err)
	}
	exec := model.MustNewExec(backend, model.NewStore(), func(_ *model.Scope, x *graph.Node) *graph.Node {
		return build(x.Graph(), x)
	})
	defer exec.Finalize()

	var first []float32
	distinct := map[uint64]int{}
	for r := 0; r < rounds; r++ {
		out := exec.MustCall1(in)
		var f []float32
		if err := out.ConstFlatData(func(v any) { f = v.([]float32) }); err != nil {
			panic(err)
		}
		f = append([]float32(nil), f...)
		distinct[hashF32(f)]++
		if r == 0 {
			first = f
		} else {
			for i, v := range f {
				if d := math.Abs(float64(v) - float64(first[i])); d > *maxDeltaOut {
					*maxDeltaOut = d
				}
			}
		}
	}
	status := "OK"
	if len(distinct) > 1 {
		status = "NONDETERMINISTIC"
	}
	fmt.Printf("%-44s %2d rounds -> %2d distinct outputs, maxDelta=%.4g [%s]\n",
		label, rounds, len(distinct), *maxDeltaOut, status)
}

func main() {
	const rounds = 20
	rng := rand.New(rand.NewSource(42))

	// Conv 3x3, channels-last: [1,H,W,Cin] x [KxK,Cin,Cout], same-conv, no bias.
	nh, nw, cin, cout := 256, 896, 32, 64
	inData := make([]float32, nh*nw*cin)
	for i := range inData {
		inData[i] = rng.Float32() - 0.5
	}
	wData := make([]float32, cout*cin*9)
	for i := range wData {
		wData[i] = rng.Float32() * 0.1
	}
	in := tensors.FromFlatDataAndDimensions(inData, 1, nh, nw, cin)
	w := tensors.FromFlatDataAndDimensions(wData, 3, 3, cin, cout)
	conv := func(g *graph.Graph, x *graph.Node) *graph.Node {
		return graph.Convolve(x, graph.ConstTensor(g, w)).PadSame().Done()
	}
	maxDelta := 0.0
	repeatRuns(fmt.Sprintf("Conv 3x3 (%dx%dx%d -> ch%d)", nh, nw, cin, cout), conv, in, rounds, &maxDelta)

	// MatMul control: same backend, same input scale, const weights.
	m, k, n := 256, 512, 512
	lhsData := make([]float32, m*k)
	for i := range lhsData {
		lhsData[i] = rng.Float32() - 0.5
	}
	rhsData := make([]float32, k*n)
	for i := range rhsData {
		rhsData[i] = rng.Float32() - 0.5
	}
	lhs := tensors.FromFlatDataAndDimensions(lhsData, m, k)
	rhs := tensors.FromFlatDataAndDimensions(rhsData, k, n)
	matmul := func(g *graph.Graph, x *graph.Node) *graph.Node {
		return graph.MatMul(x, graph.ConstTensor(g, rhs))
	}
	maxDelta = 0.0
	repeatRuns(fmt.Sprintf("MatMul (%dx%d)·(%dx%d) [control]", m, k, k, n), matmul, lhs, rounds, &maxDelta)

	fmt.Println("\nDeterministic backend expectation: 1 distinct output per row.")
	fmt.Println("Workarounds observed: GOMLX_GO_SIMD_SME=false, GOMAXPROCS=1, or build without GOEXPERIMENT=simd.")
}
