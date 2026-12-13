// Minimal reproduction: output pollution when multiple Executables compiled
// from the same ONNX model share one gomlx/compute Go backend.
//
// See README.md for the full description and known-good/bad matrix.
package main

import (
	"fmt"
	"math"
	"os"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/gomlx/core/tensors"

	"github.com/3th1nk/gomlx-exec-pollution-repro/build"
	"github.com/3th1nk/gomlx-exec-pollution-repro/onnx"
	"github.com/3th1nk/gomlx-exec-pollution-repro/ppocr"
)

func maxDiff(a, b []float32) float64 {
	var m float64
	for i := range a {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > m {
			m = d
		}
	}
	return m
}

func osArg(n int, def string) string {
	if len(os.Args) > n {
		return os.Args[n]
	}
	return def
}

func main() {
	modelPath := osArg(1, "models/PP-OCRv6_det_small.onnx")
	img1 := osArg(2, "img1.png")
	img2 := osArg(3, "img2.png")
	ppocr.EnsureImage(img1, 900, 260, 1)
	ppocr.EnsureImage(img2, 822, 14196, 2)

	shared, err := gobackend.New("")
	if err != nil {
		panic(err)
	}
	sep1, err := gobackend.New("")
	if err != nil {
		panic(err)
	}
	sep2, err := gobackend.New("")
	if err != nil {
		panic(err)
	}

	data1, w1, h1 := ppocr.DetPreprocess(ppocr.LoadImage(img1))
	data2, w2, h2 := ppocr.DetPreprocess(ppocr.LoadImage(img2))
	fmt.Printf("input1 %dx%d (%d values), input2 %dx%d (%d values)\n",
		w1, h1, len(data1), w2, h2, len(data2))

	// 参照:独立 backend 上的单次执行,执行后立即 Finalize(释放)——
	// 与生产管线中的时序一致
	ref1 := runOnceAndFinalize(sep1, modelPath, data1, h1, w1)
	ref2 := runOnceAndFinalize(sep2, modelPath, data2, h2, w2)

	// 共享 backend:同一模型的两个 Executable
	exec1, err := compile(modelPath, shared, h1, w1)
	if err != nil {
		panic(err)
	}
	exec2, err := compile(modelPath, shared, h2, w2)
	if err != nil {
		panic(err)
	}

	for round := 1; round <= 3; round++ {
		g1 := run(exec1, data1, h1, w1)
		g2 := run(exec2, data2, h2, w2)
		if round == 1 {
			fmt.Printf("output1 sum=%.4g absmax=%.4g, output2 sum=%.4g absmax=%.4g (non-trivial outputs required for detection)\n",
				sum(g1), absMax(g1), sum(g2), absMax(g2))
		}
		d1, d2 := maxDiff(g1, ref1), maxDiff(g2, ref2)
		status := "ok"
		if d1 > 1e-3 || d2 > 1e-3 {
			status = "POLLUTED"
		}
		fmt.Printf("round %d: input1 diff %.3g, input2 diff %.3g  [%s]\n", round, d1, d2, status)
	}
}

func sum(f []float32) (s float64) {
	for _, v := range f {
		s += float64(v)
	}
	return
}

func absMax(f []float32) (m float64) {
	for _, v := range f {
		if a := math.Abs(float64(v)); a > m {
			m = a
		}
	}
	return
}

func runOnceAndFinalize(backend compute.Backend, modelPath string, data []float32, h, w int) []float32 {
	exec, err := compile(modelPath, backend, h, w)
	if err != nil {
		panic(err)
	}
	f := run(exec, data, h, w)
	exec.Finalize()
	return f
}

func compile(modelPath string, backend compute.Backend, h, w int) (*build.Compiled, error) {
	data, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, err
	}
	m, err := onnx.Parse(data)
	if err != nil {
		return nil, err
	}
	return build.Compile(backend, m, build.Options{BatchSize: 1, InputNCHW: []int{1, 3, h, w}})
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
