package build

import (
	"fmt"

	"github.com/gomlx/compute"

	"github.com/3th1nk/gomlx-exec-pollution-repro/onnx"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	img "github.com/gomlx/gomlx/core/tensors/images"
)

// conv 构建 Conv：NHWC 快速路径。核直接从 initializer 构造 (kh,kw,cin/g,cout)，
// 不经 constNode——4D initializer 不一定是核（如 SE 块的 broadcast bias）。
func (b *builder) conv(n *onnx.Node) (*graph.Node, error) {
	if len(n.Inputs) < 2 {
		return nil, fmt.Errorf("Conv 输入不足")
	}
	x, ok := b.vals[n.Inputs[0]]
	if !ok {
		return nil, fmt.Errorf("输入 %s 未定义", n.Inputs[0])
	}
	kt := b.m.Graph.Initializer(n.Inputs[1])
	if kt == nil {
		return nil, fmt.Errorf("核 %s 非 initializer, 暂不支持", n.Inputs[1])
	}
	x = b.toNHWC(n.Inputs[0], x)
	kNode := graph.ConstTensor(b.g, kernelNHWC(kt))
	cb := graph.Convolve(x, kNode).ChannelsAxis(img.ChannelsLast)

	if ap := attrStr(n, "auto_pad"); ap == "SAME_UPPER" || ap == "SAME_LOWER" {
		cb = cb.PadSame()
	} else if pads := attrInts(n, "pads"); len(pads) == 4 {
		// ONNX 布局 [h_before, w_before, h_after, w_after]
		cb = cb.PaddingPerDim([][2]int{
			{int(pads[0]), int(pads[2])},
			{int(pads[1]), int(pads[3])},
		})
	}
	if strides := attrInts(n, "strides"); len(strides) == 2 {
		cb = cb.StridePerAxis(int(strides[0]), int(strides[1]))
	}
	if dil := attrInts(n, "dilations"); len(dil) == 2 && (dil[0] != 1 || dil[1] != 1) {
		cb = cb.DilationPerAxis(int(dil[0]), int(dil[1]))
	}
	if g := attrInt(n, "group", 1); g > 1 {
		if int64(g) == kt.Dims[0] { // 深度卷积：stride 1 时走逐元素展开
			if s := attrInts(n, "strides"); len(s) == 2 && s[0] == 1 && s[1] == 1 {
				return b.dwConv(n, x)
			}
		}
		cb = cb.ChannelGroupCount(int(g))
	}
	out := cb.Done()

	// bias（可选第三个输入）
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		bias, ok := b.vals[n.Inputs[2]]
		if !ok {
			return nil, fmt.Errorf("bias %s 未定义", n.Inputs[2])
		}
		out = graph.Add(out, b.broadcastScalarAxis(bias, out))
	}
	return out, nil
}

// kernelNHWC 把 ONNX 卷积核 (cout, cin/g, kh, kw) 重排为 NHWC 的 (kh, kw, cin/g, cout)。
func kernelNHWC(t *onnx.Tensor) *tensors.Tensor {
	cout, cink, kh, kw := int(t.Dims[0]), int(t.Dims[1]), int(t.Dims[2]), int(t.Dims[3])
	f := t.Floats()
	out := make([]float32, len(f))
	i := 0
	for y := 0; y < kh; y++ {
		for xx := 0; xx < kw; xx++ {
			for c := 0; c < cink; c++ {
				for o := 0; o < cout; o++ {
					out[i] = f[(o*cink+c)*kh*kw+y*kw+xx]
					i++
				}
			}
		}
	}
	return tensors.FromFlatDataAndDimensions(out, kh, kw, cink, cout)
}

// physTensorNHWC 把 4D Float initializer 从 NCHW 数据重排为 NHWC 物理张量。
func physTensorNHWC(t *onnx.Tensor) *tensors.Tensor {
	n, c, h, w := int(t.Dims[0]), int(t.Dims[1]), int(t.Dims[2]), int(t.Dims[3])
	f := t.Floats()
	out := make([]float32, len(f))
	i := 0
	for y := 0; y < n; y++ {
		for hh := 0; hh < h; hh++ {
			for ww := 0; ww < w; ww++ {
				for cc := 0; cc < c; cc++ {
					out[i] = f[((y*c+cc)*h+hh)*w+ww]
					i++
				}
			}
		}
	}
	return tensors.FromFlatDataAndDimensions(out, n, h, w, c)
}

// pool 构建池化：MaxPool 走 gomlx PoolBuilder；AveragePool 无现成 builder，
// 用全 1/(kh·kw) 核的深度卷积实现（均值池化 = 固定权卷积）。
func (b *builder) pool(n *onnx.Node, x *graph.Node) (*graph.Node, error) {
	ks := attrInts(n, "kernel_shape")
	if len(ks) != 2 {
		return nil, fmt.Errorf("池化 %s kernel_shape 缺失", n.OpType)
	}
	kh, kw := int(ks[0]), int(ks[1])

	same := attrStr(n, "auto_pad") == "SAME_UPPER" || attrStr(n, "auto_pad") == "SAME_LOWER"
	var pads [4]int
	if !same {
		if p := attrInts(n, "pads"); len(p) == 4 {
			pads = [4]int{int(p[0]), int(p[1]), int(p[2]), int(p[3])}
		}
	}
	var strides [2]int
	if st := attrInts(n, "strides"); len(st) == 2 {
		strides = [2]int{int(st[0]), int(st[1])}
	}

	if n.OpType == "MaxPool" {
		pb := graph.MaxPool(x).ChannelsAxis(img.ChannelsLast)
		if same {
			pb = pb.PadSame()
		} else if pads != [4]int{} {
			pb = pb.PaddingPerDim([][2]int{{pads[0], pads[2]}, {pads[1], pads[3]}})
		} else {
			pb = pb.NoPadding()
		}
		pb = pb.StridePerAxis(strides[0], strides[1]).WindowPerAxis(kh, kw)
		return pb.Done(), nil
	}
	if n.OpType != "AveragePool" {
		return nil, fmt.Errorf("不支持的池化 %s", n.OpType)
	}
	// 均值池化 = 深度卷积（核全 1/(kh·kw)，group = C）
	cin := x.Shape().Dimensions[x.Rank()-1]
	inv := float32(1) / float32(kh*kw)
	k := make([]float32, kh*kw*cin)
	for i := range k {
		k[i] = inv
	}
	kNode := graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(k, kh, kw, 1, cin))
	cb := graph.Convolve(x, kNode).ChannelsAxis(img.ChannelsLast)
	if same {
		cb = cb.PadSame()
	} else if pads != [4]int{} {
		cb = cb.PaddingPerDim([][2]int{{pads[0], pads[2]}, {pads[1], pads[3]}})
	}
	if strides != [2]int{} {
		cb = cb.StridePerAxis(strides[0], strides[1])
	}
	return cb.ChannelGroupCount(cin).Done(), nil
}

// convTranspose：无重叠转置卷积（stride == kernel、pads 0、dilation 1，det 的
// 2×2/×2 上采样）。等价实现：对核的每个空间相位 (a,b) 做 1×1 卷积，再按棋盘
// 拼接——out[2i+a][2j+b] = conv1x1(x, K[:, :, a, b])。
func (b *builder) convTranspose(n *onnx.Node) (*graph.Node, error) {
	x, ok := b.vals[n.Inputs[0]]
	if !ok {
		return nil, fmt.Errorf("输入 %s 未定义", n.Inputs[0])
	}
	x = b.toNHWC(n.Inputs[0], x)
	kt := b.m.Graph.Initializer(n.Inputs[1])
	if kt == nil || kt.DataType != onnx.Float || len(kt.Dims) != 4 {
		return nil, fmt.Errorf("ConvTranspose 核 %s 异常", n.Inputs[1])
	}
	kh, kw := int(kt.Dims[2]), int(kt.Dims[3])
	if s := attrInts(n, "strides"); len(s) == 2 && (s[0] != int64(kh) || s[1] != int64(kw)) {
		return nil, fmt.Errorf("ConvTranspose 仅支持 stride==kernel, got %v", s)
	}
	if p := attrInts(n, "pads"); len(p) == 4 && (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 0) {
		return nil, fmt.Errorf("ConvTranspose 仅支持 pads=0")
	}
	if d := attrInts(n, "dilations"); len(d) == 2 && (d[0] != 1 || d[1] != 1) {
		return nil, fmt.Errorf("ConvTranspose 仅支持 dilations=1")
	}
	// 转置卷积核的维度顺序与 Conv 相反：(C_in, C_out/g, kh, kw)
	cin, cout := int(kt.Dims[0]), int(kt.Dims[1])
	f := kt.Floats()
	phases := make([][]*graph.Node, kh)
	for pa := 0; pa < kh; pa++ {
		phases[pa] = make([]*graph.Node, kw)
		for pb := 0; pb < kw; pb++ {
			ph := make([]float32, cin*cout)
			for c := 0; c < cin; c++ {
				for o := 0; o < cout; o++ {
					ph[c*cout+o] = f[(c*cout+o)*kh*kw+pa*kw+pb]
				}
			}
			kNode := graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(ph, 1, 1, cin, cout))
			phases[pa][pb] = graph.Convolve(x, kNode).ChannelsAxis(img.ChannelsLast).Done()
		}
	}
	// 棋盘交错拼装：out[2i+a][2j+b] = 相位 (a,b) 的 conv 输出。
	// (N,H,W,kh*kw,C) → reshape 分离相位轴 → transpose 交错 → reshape (N,2H,2W,C)
	flat := make([]*graph.Node, 0, kh*kw)
	for a := 0; a < kh; a++ {
		for b := 0; b < kw; b++ {
			flat = append(flat, phases[a][b])
		}
	}
	dims := x.Shape().Dimensions
	outC := phases[0][0].Shape().Dimensions[3] // = cout（CT.2 的 C_out=1 与输入不同）
	q := graph.Stack(flat, 3)                  // (N,H,W,kh*kw,C)：axis 相对返回形状
	q = graph.Reshape(q, dims[0], dims[1], dims[2], kh, kw, outC)
	q = graph.TransposeAllDims(q, 0, 1, 3, 2, 4, 5) // (N,H,kh,W,kw,C)
	return graph.Reshape(q, dims[0], dims[1]*kh, dims[2]*kw, outC), nil
}

// broadcast 把双操作数逐元素运算前的形状对齐：ONNX 语义按逻辑 NCHW 对齐，
// 物理 NHWC 下把 rank 较小者广播到较大者的物理形状。
func (b *builder) broadcast(op string, nx string, x *graph.Node, ny string, y *graph.Node) (*graph.Node, error) {
	x, y = b.alignShapes(nx, x, ny, y)
	switch op {
	case "Add":
		return graph.Add(x, y), nil
	case "Mul":
		return graph.Mul(x, y), nil
	case "Sub":
		return graph.Sub(x, y), nil
	case "Div":
		return graph.Div(x, y), nil
	}
	return nil, fmt.Errorf("未知逐元素算子 %s", op)
}

// alignShapes 把两个节点广播到相同物理形状（NHWC）。ONNX 广播语义在逻辑
// NCHW 域描述（如 SE 块的 (N,C,1,1)），转换为物理形状后等价。
func (b *builder) alignShapes(nx string, x *graph.Node, ny string, y *graph.Node) (*graph.Node, *graph.Node) {
	dx, dy := x.Shape().Dimensions, y.Shape().Dimensions
	if sameDims(dx, dy) {
		return x, y
	}
	// 逻辑形状（按布局反映射）与右对齐广播
	lx := b.logicalDimsOf(nx, x)
	ly := b.logicalDimsOf(ny, y)
	if sameDims(lx, ly) {
		return x, y
	}
	rank := len(lx)
	if len(ly) > rank {
		rank = len(ly)
	}
	broad := make([]int, rank)
	for i := 0; i < rank; i++ {
		a, c := 1, 1
		if j := len(lx) - rank + i; j >= 0 {
			a = lx[j]
		}
		if j := len(ly) - rank + i; j >= 0 {
			c = ly[j]
		}
		if a > c {
			broad[i] = a
		} else {
			broad[i] = c
		}
	}
	// 广播只在 1 维上扩展，物理域逐轴独立等价。两个操作数的物理目标必须
	// 一致（逐元素按物理对位），统一按第一输入的布局。
	var target []int
	if b.layoutOf(nx, x) == "nhwc" || b.layoutOf(ny, y) == "nhwc" {
		target = physDims(broad)
	} else {
		target = broad
	}
	if !sameDims(dx, target) {
		x = b.broadcastToEnd(x, target)
	}
	if !sameDims(dy, target) {
		y = b.broadcastToEnd(y, target)
	}
	return x, y
}

// broadcastScalarAxis 把 1D 常量（长度 C）广播到目标的物理 NHWC 末轴。
func (b *builder) broadcastScalarAxis(v *graph.Node, ref *graph.Node) *graph.Node {
	if v.Rank() != 1 {
		return v
	}
	dims := ref.Shape().Dimensions
	if dims[len(dims)-1] != int(v.Shape().Dimensions[0]) {
		return v
	}
	phys := append(append([]int{}, dims[:len(dims)-1]...), v.Shape().Dimensions[0])
	return b.broadcastToEnd(v, phys)
}

func sameDims(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// physDims 把逻辑 NCHW 形状数组转物理 NHWC。
func physDims(nchw []int) []int {
	if len(nchw) != 4 {
		return append([]int{}, nchw...)
	}
	return []int{nchw[0], nchw[2], nchw[3], nchw[1]}
}

func attrStr(n *onnx.Node, name string) string {
	if a := n.Attr(name); a != nil {
		return a.S
	}
	return ""
}

// dwConv 深度卷积（group==C，stride 1）的"横向 1D 卷积 × 竖直相位累加"实现。
// gomlx compute v0.1.41 带深度卷积的 1D SIMD 核（kernel [K,1,C]、输入 [B,inS,C]，
// GOEXPERIMENT=simd 门控），但仅 rank3；2D 深度卷积走通用 grouped 路径（标量，慢
// 一个数量级，det 主干 93% 时间在此）。这里把 2D 分解为：
//
//	y = Σ_a shift_y( convW(x, K[:,a,:]), a )   （横向 kw taps 一次 SIMD 扫描，
//	                                            竖直 kh 次移位累加）
//
// convW 在 reshape 成 (N·H, W, C) 的"每行独立样本"上做 1D 深度卷积，触发 SIMD 核。
func (b *builder) dwConv(n *onnx.Node, x *graph.Node) (*graph.Node, error) {
	if d := attrInts(n, "dilations"); len(d) == 2 && (d[0] != 1 || d[1] != 1) {
		return nil, errUnsupportedDW
	}
	dims := x.Shape().Dimensions
	bn, h, w, c := dims[0], dims[1], dims[2], dims[3]
	stride := 1
	if s := attrInts(n, "strides"); len(s) == 2 {
		stride = int(s[0])
	}
	if stride != 1 {
		return nil, errUnsupportedDW
	}
	kt := b.m.Graph.Initializer(n.Inputs[1])
	if kt == nil || kt.DataType != onnx.Float || len(kt.Dims) != 4 {
		return nil, fmt.Errorf("dwConv 核 %s 异常", n.Inputs[1])
	}
	if int(kt.Dims[0]) != c || int(kt.Dims[1]) != 1 {
		return nil, fmt.Errorf("dwConv 核形状 %v 非 depthwise", kt.Dims)
	}
	kh, kw := int(kt.Dims[2]), int(kt.Dims[3])
	var phB, pwB, phA, pwA int
	if p := attrInts(n, "pads"); len(p) == 4 {
		phB, pwB, phA, pwA = int(p[0]), int(p[1]), int(p[2]), int(p[3])
	}
	outH := (h+phB+phA-kh)/stride + 1
	outW := (w+pwB+pwA-kw)/stride + 1
	if outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("dwConv 输出尺寸非法: %dx%d", outH, outW)
	}
	f := kt.Floats()
	zero := graph.Const(b.g, float32(0))

	// 每行独立样本：(N,H,W,C) → (N·H, W, C)
	xr := graph.Reshape(x, bn*h, w, c)
	var acc *graph.Node
	for pa := 0; pa < kh; pa++ {
		// 第 pa 相位的横向核：NHWC rank3 (kw,1,C)
		kw1 := make([]float32, kw*c)
		for b := 0; b < kw; b++ {
			for o := 0; o < c; o++ {
				kw1[b*c+o] = f[o*kh*kw+pa*kw+b]
			}
		}
		kNode := graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(kw1, kw, 1, c))
		yA := graph.Convolve(xr, kNode).ChannelsAxis(img.ChannelsLast).
			PaddingPerDim([][2]int{{pwB, pwA}}).ChannelGroupCount(c).Done()
		// (N·H, outW, C) → (N,H,outW,C)，竖直移位 pa-phB 行，裁到 outH
		yA = graph.Reshape(yA, bn, h, outW, c)
		srcH0 := pa - phB
		hi0, hi1 := max(0, srcH0), min(h, srcH0+outH)
		if hi0 < hi1 {
			yA = graph.Slice(yA,
				graph.AxisRange(0, bn),
				graph.AxisRange(hi0, hi1),
				graph.AxisRangeToEnd(0),
				graph.AxisRangeToEnd(0))
			padH0, padH1 := hi0-srcH0, srcH0+outH-hi1
			if padH0 != 0 || padH1 != 0 {
				yA = graph.Pad(yA, zero,
					compute.PadAxis{},
					compute.PadAxis{Start: padH0, End: padH1},
					compute.PadAxis{},
					compute.PadAxis{})
			}
			if acc == nil {
				acc = yA
			} else {
				acc = graph.Add(acc, yA)
			}
		}
	}
	if acc == nil {
		return nil, fmt.Errorf("dwConv 无有效相位")
	}
	// bias（可选第三输入）
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		bias, ok := b.vals[n.Inputs[2]]
		if !ok {
			return nil, fmt.Errorf("bias %s 未定义", n.Inputs[2])
		}
		acc = graph.Add(acc, b.broadcastScalarAxis(bias, acc))
	}
	return acc, nil
}

var errUnsupportedDW = fmt.Errorf("dwConv 仅支持 stride/dilation 1")
