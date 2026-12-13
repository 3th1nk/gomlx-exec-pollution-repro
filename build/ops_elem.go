package build

import (
	"fmt"
	"math"

	"github.com/3th1nk/gomlx-exec-pollution-repro/onnx"
	"github.com/gomlx/gomlx/core/graph"
)

// batchNorm 推理期折叠：BN(x) = x·scale' + bias'，
// scale'[c] = scale[c]/sqrt(var[c]+eps)，bias'[c] = bias[c] − mean[c]·scale'[c]。
// 参数为 initializer 常量，折叠在 Go 侧完成；输入为 NHWC 物理。
func (b *builder) batchNorm(n *onnx.Node, x *graph.Node) (*graph.Node, error) {
	if len(n.Inputs) != 5 {
		return nil, fmt.Errorf("BatchNormalization 输入 %d != 5", len(n.Inputs))
	}
	g := b.m.Graph
	scale, bias, mean, varr := g.Initializer(n.Inputs[1]), g.Initializer(n.Inputs[2]), g.Initializer(n.Inputs[3]), g.Initializer(n.Inputs[4])
	if scale == nil || bias == nil || mean == nil || varr == nil {
		return nil, fmt.Errorf("BN 参数张量未定义")
	}
	eps := float64(attrFloat(n, "epsilon", 1e-5))
	c := int(scale.Dims[0])
	scaleN := make([]float32, c)
	biasN := make([]float32, c)
	sf, bf, mf, vf := scale.Floats(), bias.Floats(), mean.Floats(), varr.Floats()
	if len(sf) != c || len(bf) != c || len(mf) != c || len(vf) != c {
		return nil, fmt.Errorf("BN 参数长度不符")
	}
	for i := 0; i < c; i++ {
		s := sf[i] / float32(math.Sqrt(float64(vf[i])+eps))
		scaleN[i] = s
		biasN[i] = bf[i] - mf[i]*s
	}
	// 广播到物理 NHWC 末轴
	dims := x.Shape().Dimensions
	phys := append(append([]int{}, dims[:len(dims)-1]...), c)
	scNode := b.broadcastToEnd(graph.Const(b.g, scaleN), phys)
	biNode := b.broadcastToEnd(graph.Const(b.g, biasN), phys)
	return graph.Add(graph.Mul(x, scNode), biNode), nil
}

// broadcastToEnd 把低秩节点广播到目标形状（原轴保持在末位，前导轴插入扩展）。
func (b *builder) broadcastToEnd(v *graph.Node, phys []int) *graph.Node {
	if v.Rank() == len(phys) && sameDims(v.Shape().Dimensions, phys) {
		return v
	}
	expanded := make([]int, len(phys)-v.Rank())
	for i := range expanded {
		expanded[i] = i
	}
	return graph.ExpandAndBroadcast(v, phys, expanded)
}

// hardSigmoid：y = clamp(alpha·x + beta, 0, 1)。alpha/beta 取属性（opset ≤15）
// 或输入 initializer（opset 16+），ONNX 缺省 0.2/0.5。
func (b *builder) hardSigmoid(n *onnx.Node) (*graph.Node, error) {
	x, err := b.input(n, 0)
	if err != nil {
		return nil, err
	}
	alpha, beta := attrFloat(n, "alpha", 0.2), attrFloat(n, "beta", 0.5)
	if len(n.Inputs) >= 2 && n.Inputs[1] != "" {
		if t := b.m.Graph.Initializer(n.Inputs[1]); t != nil && len(t.Floats()) > 0 {
			alpha = t.Floats()[0]
		}
	}
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		if t := b.m.Graph.Initializer(n.Inputs[2]); t != nil && len(t.Floats()) > 0 {
			beta = t.Floats()[0]
		}
	}
	z := graph.Add(graph.Mul(x, f32x(b.g, alpha)), f32x(b.g, beta))
	return graph.Clamp(f32x(b.g, 0), z, f32x(b.g, 1)), nil
}

// reduceMean：逻辑域算子。opset 13 起 axes 为输入；此前为属性。
// keepdims=1 时保留 1 维；输入为 nhwc 时 4D 输出转回 NHWC 物理。
func (b *builder) reduceMean(n *onnx.Node) (*graph.Node, error) {
	x, err := b.input(n, 0)
	if err != nil {
		return nil, err
	}
	var axes []int64
	if len(n.Inputs) >= 2 && n.Inputs[1] != "" {
		if t := b.m.Graph.Initializer(n.Inputs[1]); t != nil {
			axes = t.Int64s()
		}
	} else {
		axes = attrInts(n, "axes")
	}
	x = b.toLogical(n.Inputs[0], x)
	mapped := asInts(axes) // 逻辑域，轴原样
	if attrInt(n, "keepdims", 1) != 0 {
		out := graph.ReduceAndKeep(x, graph.ReduceMean, mapped...)
		if out.Rank() == 4 && b.layoutOf(n.Inputs[0], x) == "nhwc" {
			out = graph.TransposeAllDims(out, 0, 2, 3, 1)
		}
		return out, nil
	}
	return graph.ReduceMean(x, mapped...), nil
}

func attrFloat(n *onnx.Node, name string, def float32) float32 {
	if a := n.Attr(name); a != nil {
		return a.F
	}
	return def
}
