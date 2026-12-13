// selfcheck: self-consistency checker for gobackend determinism.
//
// No ground truth needed: a deterministic backend must return bit-identical
// output for the same (Executable, input) pair on every call. We hash the
// output of each round and count distinct hashes, and also track the maximum
// element-wise deviation from round 0.
//
// Scenarios:
//
//	A. fresh backend, single Executable (det model @896x256), no release anywhere
//	B. same, second input shape (224x4000)
//	C. armed: two reference Executables run once + Finalize on separate backends,
//	   then the shared-shape Executable alone on a fresh backend
//	D. armed, second input shape
//
// Usage:
//
//	GOEXPERIMENT=simd go run ./selfcheck models/PP-OCRv6_det_small.onnx
//	GOEXPERIMENT=simd GOMLX_GO_SIMD_SME=false go run ./selfcheck models/PP-OCRv6_det_small.onnx
package main

import (
	"fmt"
	"hash/fnv"
	"math"
	"os"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/gomlx/core/tensors"

	"github.com/3th1nk/gomlx-exec-pollution-repro/build"
	"github.com/3th1nk/gomlx-exec-pollution-repro/onnx"
	"github.com/3th1nk/gomlx-exec-pollution-repro/ppocr"
)

func hashOutput(f []float32) uint64 {
	h := fnv.New64a()
	b := make([]byte, 4)
	for _, v := range f {
		bits := math.Float32bits(v)
		b[0], b[1], b[2], b[3] = byte(bits), byte(bits>>8), byte(bits>>16), byte(bits>>24)
		h.Write(b)
	}
	return h.Sum64()
}

func compile(modelPath string, backend compute.Backend, h, w int) *build.Compiled {
	data, err := os.ReadFile(modelPath)
	if err != nil {
		panic(err)
	}
	m, err := onnx.Parse(data)
	if err != nil {
		panic(err)
	}
	c, err := build.Compile(backend, m, build.Options{BatchSize: 1, InputNCHW: []int{1, 3, h, w}})
	if err != nil {
		panic(err)
	}
	return c
}

func run(c *build.Compiled, data []float32, h, w int) []float32 {
	inT := tensors.FromFlatDataAndDimensions(data, 1, h, w, 3)
	out := c.MustRun(inT)
	var f []float32
	if err := out.ConstFlatData(func(v any) { f = v.([]float32) }); err != nil {
		panic(err)
	}
	return append([]float32(nil), f...)
}

// selfCheck builds one Executable on a fresh backend and executes it `rounds`
// times with the identical input. Optionally runs `pre` first (the arming
// sequence).
func selfCheck(label string, modelPath string, data []float32, h, w, rounds int, pre func()) {
	backend, err := gobackend.New("")
	if err != nil {
		panic(err)
	}
	if pre != nil {
		pre()
	}
	exec := compile(modelPath, backend, h, w)

	inHash := hashOutput(data)
	distinct := map[uint64]int{}
	var firstHash uint64
	var first []float32
	maxDelta := 0.0
	inputMutated := false
	for r := 0; r < rounds; r++ {
		out := run(exec, data, h, w)
		if hashOutput(data) != inHash {
			inputMutated = true
		}
		hh := hashOutput(out)
		distinct[hh]++
		if r == 0 {
			firstHash = hh
			first = out
		} else {
			for i, v := range out {
				if d := math.Abs(float64(v) - float64(first[i])); d > maxDelta {
					maxDelta = d
				}
			}
		}
	}
	status := "OK"
	if len(distinct) > 1 {
		status = "NONDETERMINISTIC"
	}
	if inputMutated {
		status += " +INPUT-MUTATED"
	}
	fmt.Printf("%-44s %2d rounds -> %2d distinct outputs (maj=%2d), maxDelta=%.4g [%s]\n",
		label, rounds, len(distinct), distinct[firstHash], maxDelta, status)
}

func main() {
	rounds := 10
	modelPath := "models/PP-OCRv6_det_small.onnx"
	if len(os.Args) > 1 {
		if n, err := fmt.Sscanf(os.Args[1], "rounds=%d", &rounds); n == 1 && err == nil {
			modelPath = "models/PP-OCRv6_det_small.onnx"
		} else {
			modelPath = os.Args[1]
		}
	}
	if len(os.Args) > 2 {
		if n, err := fmt.Sscanf(os.Args[2], "rounds=%d", &rounds); n == 1 && err == nil {
			_ = err
		}
	}

	ppocr.EnsureImage("img1.png", 900, 260, 1)
	ppocr.EnsureImage("img2.png", 822, 14196, 2)
	data1, w1, h1 := ppocr.DetPreprocess(ppocr.LoadImage("img1.png"))
	data2, w2, h2 := ppocr.DetPreprocess(ppocr.LoadImage("img2.png"))
	fmt.Printf("input1 %dx%d, input2 %dx%d, %d rounds per scenario\n", w1, h1, w2, h2, rounds)

	// A/B: 全新 backend、单个 Executable、任何 release 都不发生。
	selfCheck("A fresh backend, exec1, no releases", modelPath, data1, h1, w1, rounds, nil)
	selfCheck("B fresh backend, exec2, no releases", modelPath, data2, h2, w2, rounds, nil)

	// C/D: 复现原 arming 序列——参照 Executable 在独立 backend 上执行一次后
	// Finalize,然后共享形状的 Executable 在全新 backend 上单独执行。
	pre := func() {
		for _, d := range []struct {
			data []float32
			h, w int
		}{{data1, h1, w1}, {data2, h2, w2}} {
			b, err := gobackend.New("")
			if err != nil {
				panic(err)
			}
			e := compile(modelPath, b, d.h, d.w)
			run(e, d.data, d.h, d.w)
			e.Finalize()
		}
	}
	selfCheck("C armed (refs Finalize'd), exec1", modelPath, data1, h1, w1, rounds, pre)
	selfCheck("D armed (refs Finalize'd), exec2", modelPath, data2, h2, w2, rounds, pre)
}
