// Package build 把 onnx.Model（PP-OCRv6 det 模型的 ONNX 图）编译为 gomlx 前向图。
//
// 布局：全图采用 channels-last（NHWC）物理布局，gomlx 的快速卷积只认它；
// ONNX 的轴语义（NCHW）经 build.go 的轴映射换算。动态算子（Shape/Reshape/
// Slice）按静态输入形状在编译期解析——det 模型的输入形状固定。
package build

import (
	"fmt"

	"github.com/3th1nk/gomlx-exec-pollution-repro/onnx"
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
)

// Options 为编译选项：输入的静态形状（逻辑 NCHW）。
// 批维允许动态行进（动态维由 -1 表示，形状字符串 "N3HW" 由调用方给出）。
type Options struct {
	// BatchSize 为批大小；大于 0 时替换输入形状中的动态批维。
	BatchSize int
	// InputNCHW 为输入的逻辑形状（NCHW 域），批维用 -1 表示动态。
	InputNCHW []int
	// DebugOutput 指定以某节点输出替代模型输出（分层对拍用，临时设施）。
	DebugOutput string
}

// Compiled 为编译好的可执行模型：单输入单输出（OCR 三模型均如此）。
type Compiled struct {
	exec *model.Exec
}

// Compile 把模型编译为可执行前向。输入张量按 opts.InputNCHW 的 NHWC 物理布局喂入。
func Compile(backend compute.Backend, m *onnx.Model, opts Options) (*Compiled, error) {
	if err := checkOps(m); err != nil {
		return nil, err
	}
	if len(m.Graph.Outputs) != 1 {
		return nil, fmt.Errorf("ocr: 目前仅支持单输出模型, 输出 %d 个", len(m.Graph.Outputs))
	}
	b := &builder{m: m, opts: opts}
	exec := model.MustNewExec(backend, model.NewStore(), func(scope *model.Scope, x *graph.Node) *graph.Node {
		b.g = x.Graph()
		out, err := b.run(x)
		if err != nil {
			panic(err) // MustNewExec 的回调以 panic 传播建图错误
		}
		return out
	})
	return &Compiled{exec: exec}, nil
}

// MustRun 执行前向。in 的物理布局为 NHWC（形状 InputNCHW 的轴重排）。
func (c *Compiled) MustRun(in *tensors.Tensor) *tensors.Tensor {
	return c.exec.MustCall1(in)
}

// Finalize 释放编译产物。
func (c *Compiled) Finalize() { c.exec.Finalize() }

// checkOps 校验模型算子清单在建图器支持范围内（白名单）。
func checkOps(m *onnx.Model) error {
	supported := map[string]bool{
		"Conv": true, "MaxPool": true, "AveragePool": true, "GlobalAveragePool": true,
		"BatchNormalization": true, "Relu": true, "Sigmoid": true, "HardSigmoid": true,
		"Add": true, "Mul": true, "Sub": true, "Div": true, "Erf": true, "Sqrt": true,
		"Pow": true, "Exp": true, "Identity": true, "Reshape": true, "Shape": true,
		"Slice": true, "Concat": true, "MatMul": true, "Softmax": true, "Transpose": true,
		"Squeeze": true, "Unsqueeze": true, "Gather": true, "ReduceMean": true,
		"Resize": true, "ConvTranspose": true,
	}
	for _, n := range m.Graph.Nodes {
		if !supported[n.OpType] {
			return fmt.Errorf("ocr: 模型含不支持的算子 %s（节点 %s）", n.OpType, n.Name)
		}
	}
	return nil
}

// builder 为单次建图的上下文。全部图节点以 NHWC 物理布局承载 NCHW 逻辑张量
// （rank ≠ 4 时物理即逻辑）。
type builder struct {
	m    *onnx.Model
	g    *graph.Graph
	opts Options
	vals map[string]*graph.Node
	// layouts 记录 4D 节点的物理布局："nhwc"（卷积流）或 "logical"（NCHW 语义，
	// 物理即逻辑）。rank ≠ 4 一律 logical。
	layouts map[string]string
	// constVals 记录形状域算子（Shape/Slice/Concat/Gather）的 int64 常量值，
	// 供 Reshape 目标等下游静态求值。
	constVals map[string][]int64
}

func (b *builder) run(input *graph.Node) (*graph.Node, error) {
	b.vals = map[string]*graph.Node{}
	b.layouts = map[string]string{}
	b.constVals = map[string][]int64{}

	// 输入按 NHWC 物理布局（Compile 约定），直接作为图入口。
	x := input
	outName := b.m.Graph.Outputs[0].Name

	// initializer 预载
	for _, init := range b.m.Graph.Initializers {
		n, err := b.constNode(init)
		if err != nil {
			return nil, err
		}
		b.vals[init.Name] = n
		if n.Rank() == 4 {
			b.layouts[init.Name] = "nhwc"
		} else {
			b.layouts[init.Name] = "logical"
		}
		if init.DataType == onnx.Int64 {
			b.constVals[init.Name] = init.Int64s()
		}
	}
	b.vals[b.m.Graph.Inputs[0].Name] = x
	b.layouts[b.m.Graph.Inputs[0].Name] = "nhwc"

	for _, n := range b.m.Graph.Nodes {
		out, err := b.node(n)
		if err != nil {
			return nil, fmt.Errorf("节点 %s(%s): %w", n.Name, n.OpType, err)
		}
		b.vals[n.Outputs[0]] = out
		b.layouts[n.Outputs[0]] = b.inferLayout(n)
	}
	if b.opts.DebugOutput != "" {
		outName = b.opts.DebugOutput
	}
	out, ok := b.vals[outName]
	if !ok {
		return nil, fmt.Errorf("ocr: 输出 %s 未产出", outName)
	}
	// 出口统一逻辑布局（物理 = 逻辑 NCHW）
	out = b.toLogical(outName, out)
	b.layouts[outName] = "logical"
	return out, nil
}

// inputDims 返回输入的逻辑 NCHW 形状（动态批维替换为 opts.BatchSize）。
func (b *builder) inputDims(rank int) []int {
	dims := make([]int, rank)
	copy(dims, b.opts.InputNCHW)
	if rank == 4 && dims[0] < 0 && b.opts.BatchSize > 0 {
		dims[0] = b.opts.BatchSize
	}
	return dims
}

// node 分发单个 ONNX 节点。
func (b *builder) node(n *onnx.Node) (out *graph.Node, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("建图 panic: %v（节点 %s %s 输入 %v）", r, n.Name, n.OpType, n.Inputs)
		}
	}()
	in := func(i int) (*graph.Node, error) {
		if i >= len(n.Inputs) {
			return nil, fmt.Errorf("缺输入 %d", i)
		}
		v, ok := b.vals[n.Inputs[i]]
		if !ok {
			return nil, fmt.Errorf("输入 %s 未定义", n.Inputs[i])
		}
		return v, nil
	}
	switch n.OpType {
	case "Identity":
		if cv, ok := b.constVals[n.Inputs[0]]; ok {
			for _, o := range n.Outputs {
				b.constVals[o] = cv
			}
		}
		return in(0)
	case "Conv":
		return b.conv(n)
	case "MaxPool", "AveragePool", "GlobalAveragePool", "BatchNormalization":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		x = b.toNHWC(n.Inputs[0], x)
		switch n.OpType {
		case "MaxPool", "AveragePool":
			return b.pool(n, x)
		case "BatchNormalization":
			return b.batchNorm(n, x)
		default: // GlobalAveragePool：NHWC 的 H、W 轴；输出保持 (N,1,1,C)
			return graph.ReduceAndKeep(x, graph.ReduceMean, 1, 2), nil
		}
	case "Relu":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Max(x, graph.Const(b.g, float32(0))), nil
	case "Sigmoid":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Logistic(x), nil
	case "HardSigmoid":
		return b.hardSigmoid(n)
	case "Add", "Mul", "Sub", "Div":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		y, err := in(1)
		if err != nil {
			return nil, err
		}
		x, y = b.matchLayout(n.Inputs[0], x, n.Inputs[1], y)
		return b.broadcast(n.OpType, n.Inputs[0], x, n.Inputs[1], y)
	case "Erf":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Erf(x), nil
	case "Sqrt":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Sqrt(x), nil
	case "Exp":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Exp(x), nil
	case "Pow":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		y, err := in(1)
		if err != nil {
			return nil, err
		}
		return graph.Pow(x, y), nil
	case "ReduceMean":
		return b.reduceMean(n)
	case "Reshape":
		return b.reshape(n)
	case "Shape":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		dims := b.logicalDims(x)
		dims64 := make([]int64, len(dims))
		for i, d := range dims {
			dims64[i] = int64(d)
		}
		for _, o := range n.Outputs {
			b.constVals[o] = dims64
		}
		return graph.Const(b.g, dims), nil
	case "Slice":
		return b.slice(n)
	case "Concat":
		return b.concat(n)
	case "MatMul":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		y, err := in(1)
		if err != nil {
			return nil, err
		}
		return b.matMul(x, y)
	case "Softmax":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		return graph.Softmax(x, b.mapAxis(n.Inputs[0], x, int(attrInt(n, "axis", -1)))), nil
	case "Transpose":
		return b.transpose(n)
	case "Squeeze":
		x, err := in(0)
		if err != nil {
			return nil, err
		}
		// 形状域：int64 常量去 1 维
		if cv, ok := b.constVals[n.Inputs[0]]; ok {
			// 值不变，仅输入形状去 1 维
			inDims := x.Shape().Dimensions
			ax := attrInts(n, "axes")
			drop := map[int]bool{}
			if len(ax) > 0 {
				for _, a := range ax {
					aa := int(a)
					if aa < 0 {
						aa += len(inDims)
					}
					drop[aa] = true
				}
			} else {
				for i, v := range inDims {
					if v == 1 {
						drop[i] = true
					}
				}
			}
			outDims := make([]int, 0, len(inDims))
			for i, v := range inDims {
				if !drop[i] {
					outDims = append(outDims, v)
				}
			}
			for _, o := range n.Outputs {
				b.constVals[o] = append([]int64{}, cv...)
			}
			return graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(cv, outDims...)), nil
		}
		// 逻辑域计算：4 维输入先转回 NCHW 物理（降秩后无布局，直接输出逻辑形状）
		if x.Rank() == 4 {
			x = graph.TransposeAllDims(x, 0, 3, 1, 2)
		}
		ax := attrInts(n, "axes")
		if len(ax) > 0 {
			return graph.Squeeze(x, asInts(ax)...), nil
		}
		return graph.Squeeze(x), nil
	case "Unsqueeze":
		return b.unsqueeze(n)
	case "Gather":
		return b.gather(n)
	case "Resize":
		return b.resize(n)
	case "ConvTranspose":
		return b.convTranspose(n)
	default:
		return nil, fmt.Errorf("不支持的算子 %s", n.OpType)
	}
}

// constNode 把 initializer 转为图常量。4D Float 重排为 NHWC 物理（逻辑 NCHW
// 语义不变）；卷积核不在此列——Conv 直接从 initializer 构造核，见 ops_conv.go。
func (b *builder) constNode(t *onnx.Tensor) (*graph.Node, error) {
	dims := make([]int, len(t.Dims))
	for i, d := range t.Dims {
		dims[i] = int(d)
	}
	switch t.DataType {
	case onnx.Float:
		if len(t.Dims) == 4 {
			return graph.ConstTensor(b.g, physTensorNHWC(t)), nil
		}
		return graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(t.Floats(), dims...)), nil
	case onnx.Int64:
		return graph.ConstTensor(b.g, tensors.FromFlatDataAndDimensions(t.Int64s(), dims...)), nil
	default:
		return nil, fmt.Errorf("常量 %s dtype=%d 不支持", t.Name, t.DataType)
	}
}

// logicalDims 返回节点值的逻辑形状（nhwc 4D 反映射；其余物理即逻辑）。
// 位置变体：调用处拿不到名字时用（保守按物理反查）。
func (b *builder) logicalDims(x *graph.Node) []int {
	p := x.Shape().Dimensions
	if x.Rank() != 4 {
		return append([]int(nil), p...)
	}
	for _, v := range b.vals {
		_ = v
		break
	}
	return []int{p[0], p[3], p[1], p[2]}
}

// logicalDimsOf 按登记布局返回逻辑形状。
func (b *builder) logicalDimsOf(name string, x *graph.Node) []int {
	p := x.Shape().Dimensions
	if x.Rank() != 4 || b.layoutOf(name, x) != "nhwc" {
		return append([]int(nil), p...)
	}
	return []int{p[0], p[3], p[1], p[2]}
}

// inferLayout 按算子类别推断输出布局：卷积系输出 NHWC；shape 类输出逻辑；
// 逐元素/激活继承主输入。
func (b *builder) inferLayout(n *onnx.Node) string {
	switch n.OpType {
	case "Conv", "MaxPool", "AveragePool", "GlobalAveragePool", "BatchNormalization",
		"Resize", "ConvTranspose":
		return "nhwc"
	case "Reshape", "Slice", "Concat", "Transpose", "Squeeze", "Unsqueeze",
		"Gather", "MatMul", "Softmax", "Shape":
		return "logical"
	default:
		// 逐元素、激活、ReduceMean 等：继承第一个输入
		if n.Inputs[0] != "" {
			if l, ok := b.layouts[n.Inputs[0]]; ok {
				return l
			}
		}
		return "logical"
	}
}

// layoutOf 查节点布局（缺省 logical）。
func (b *builder) layoutOf(name string, x *graph.Node) string {
	if l, ok := b.layouts[name]; ok {
		return l
	}
	return "logical"
}

// toLogical 把节点转到逻辑布局（4D nhwc 转 NCHW 物理，其余原样）。
func (b *builder) toLogical(name string, x *graph.Node) *graph.Node {
	if x.Rank() == 4 && b.layoutOf(name, x) == "nhwc" {
		return graph.TransposeAllDims(x, 0, 3, 1, 2)
	}
	return x
}

// toNHWC 把节点转到 NHWC 物理（4D logical 转置，其余原样）。
func (b *builder) toNHWC(name string, x *graph.Node) *graph.Node {
	if x.Rank() == 4 && b.layoutOf(name, x) == "logical" {
		return graph.TransposeAllDims(x, 0, 2, 3, 1)
	}
	return x
}

// matchLayout 把两个逐元素操作数统一到相同布局（不一致时 logical 4D 转 NHWC）。
func (b *builder) matchLayout(nx string, x *graph.Node, ny string, y *graph.Node) (*graph.Node, *graph.Node) {
	lx, ly := b.layoutOf(nx, x), b.layoutOf(ny, y)
	if lx == ly || x.Rank() != 4 || y.Rank() != 4 {
		return x, y
	}
	if ly == "logical" {
		y = b.toNHWC(ny, y)
	} else {
		x = b.toNHWC(nx, x)
	}
	return x, y
}

// mapAxis 把逻辑 NCHW 轴号（支持负数）映射为物理轴；逻辑布局下原样。
func (b *builder) mapAxis(name string, x *graph.Node, a int) int {
	rank := x.Rank()
	if a < 0 {
		a += rank
	}
	if rank != 4 || b.layoutOf(name, x) != "nhwc" {
		return a
	}
	switch a {
	case 0:
		return 0
	case 1:
		return 3
	case 2:
		return 1
	case 3:
		return 2
	default:
		return a
	}
}

// attrInt 取整型属性，缺省 def。
func attrInt(n *onnx.Node, name string, def int64) int64 {
	if a := n.Attr(name); a != nil {
		return a.I
	}
	return def
}

func attrInts(n *onnx.Node, name string) []int64 {
	if a := n.Attr(name); a != nil {
		return a.Ints
	}
	return nil
}

// f32x 把 float32 标量包装为常量节点。
func f32x(g *graph.Graph, v float32) *graph.Node {
	return graph.ConstAsDType(g, dtypes.Float32, v)
}

// asInts 把 []int64 转为 []int。
func asInts(v []int64) []int {
	out := make([]int, len(v))
	for i, x := range v {
		out[i] = int(x)
	}
	return out
}
