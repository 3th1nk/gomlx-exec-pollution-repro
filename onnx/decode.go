package onnx

import (
	"fmt"
	"math"
)

// Parse 解析 ONNX 模型字节流。权重张量的 Raw 引用 data 的底层切片，
// 调用方须持有 data；否则改用 Copy()。
func Parse(data []byte) (*Model, error) {
	c := &cursor{b: data}
	m := &Model{}
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return nil, err
		}
		switch {
		case num == 1 && wire == wireVarint: // ir_version
			v, err := c.varint()
			if err != nil {
				return nil, err
			}
			m.IRVersion = int64(v)
		case num == 2 && wire == wireBytes: // producer_name
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			m.Producer = string(s)
		case num == 7 && wire == wireBytes: // graph
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			m.Graph, err = decodeGraph(sub)
			if err != nil {
				return nil, fmt.Errorf("onnx: graph: %w", err)
			}
		case num == 8 && wire == wireBytes: // opset_import
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			os, err := decodeOpset(sub)
			if err != nil {
				return nil, err
			}
			m.Opsets = append(m.Opsets, os)
		default:
			if err := c.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	if m.Graph == nil {
		return nil, fmt.Errorf("onnx: 模型无 graph")
	}
	return m, nil
}

func decodeOpset(c *cursor) (OperatorSet, error) {
	var os OperatorSet
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return os, err
		}
		switch {
		case num == 1 && wire == wireBytes:
			s, err := c.bytes()
			if err != nil {
				return os, err
			}
			os.Domain = string(s)
		case num == 2 && wire == wireVarint:
			v, err := c.varint()
			if err != nil {
				return os, err
			}
			os.Version = int64(v)
		default:
			if err := c.skip(wire); err != nil {
				return os, err
			}
		}
	}
	return os, nil
}

func decodeGraph(c *cursor) (*Graph, error) {
	g := &Graph{}
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return nil, err
		}
		switch {
		case num == 1 && wire == wireBytes: // node
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			n, err := decodeNode(sub)
			if err != nil {
				return nil, fmt.Errorf("node: %w", err)
			}
			g.Nodes = append(g.Nodes, n)
		case num == 2 && wire == wireBytes: // name
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			g.Name = string(s)
		case num == 5 && wire == wireBytes: // initializer
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			t, err := decodeTensor(sub)
			if err != nil {
				return nil, fmt.Errorf("initializer: %w", err)
			}
			g.Initializers = append(g.Initializers, t)
		case num == 11, num == 12, num == 13: // input/output/value_info
			if wire != wireBytes {
				return nil, errTruncated
			}
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			vi, err := decodeValueInfo(sub)
			if err != nil {
				return nil, err
			}
			switch num {
			case 11:
				g.Inputs = append(g.Inputs, vi)
			case 12:
				g.Outputs = append(g.Outputs, vi)
			default:
				g.ValueInfos = append(g.ValueInfos, vi)
			}
		default:
			if err := c.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return g, nil
}

func decodeNode(c *cursor) (*Node, error) {
	n := &Node{}
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return nil, err
		}
		switch {
		case num == 1 && wire == wireBytes: // input
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			n.Inputs = append(n.Inputs, string(s))
		case num == 2 && wire == wireBytes: // output
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			n.Outputs = append(n.Outputs, string(s))
		case num == 3 && wire == wireBytes: // name
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			n.Name = string(s)
		case num == 4 && wire == wireBytes: // op_type
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			n.OpType = string(s)
		case num == 5 && wire == wireBytes: // attribute
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			a, err := decodeAttribute(sub)
			if err != nil {
				return nil, fmt.Errorf("attr %q: %w", n.Name, err)
			}
			n.Attrs = append(n.Attrs, a)
		case num == 7 && wire == wireBytes: // domain
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			n.Domain = string(s)
		default:
			if err := c.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return n, nil
}

func decodeAttribute(c *cursor) (Attribute, error) {
	a := Attribute{Kind: KindInt}
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return a, err
		}
		switch {
		case num == 1 && wire == wireBytes: // name
			s, err := c.bytes()
			if err != nil {
				return a, err
			}
			a.Name = string(s)
		case num == 2 && wire == wireFixed32: // f
			v, err := c.fixed32()
			if err != nil {
				return a, err
			}
			a.F, a.Kind = math.Float32frombits(v), KindFloat
		case num == 3 && wire == wireVarint: // i
			v, err := c.varint()
			if err != nil {
				return a, err
			}
			a.I, a.Kind = int64(v), KindInt
		case num == 4 && wire == wireBytes: // s
			s, err := c.bytes()
			if err != nil {
				return a, err
			}
			a.S, a.Kind = string(s), KindString
		case num == 5 && wire == wireBytes: // t
			sub, err := c.sub()
			if err != nil {
				return a, err
			}
			t, err := decodeTensor(sub)
			if err != nil {
				return a, err
			}
			a.T, a.Kind = t, KindTensor
		case num == 7 && (wire == wireFixed32 || wire == wireBytes): // floats（packed 或逐个）
			if err := readPackedFloats(c, wire, &a.Floats); err != nil {
				return a, err
			}
			a.Kind = KindFloats
		case num == 8 && (wire == wireVarint || wire == wireBytes): // ints（packed 或逐个）
			if err := readPackedInt64s(c, wire, &a.Ints); err != nil {
				return a, err
			}
			a.Kind = KindInts
		case num == 9 && wire == wireBytes: // strings
			s, err := c.bytes()
			if err != nil {
				return a, err
			}
			a.Strings = append(a.Strings, string(s))
			a.Kind = KindStrings
		default:
			if err := c.skip(wire); err != nil {
				return a, err
			}
		}
	}
	return a, nil
}

func decodeTensor(c *cursor) (*Tensor, error) {
	t := &Tensor{}
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return nil, err
		}
		switch {
		case num == 1 && (wire == wireVarint || wire == wireBytes): // dims（packed 或逐个）
			if err := readPackedInt64s(c, wire, &t.Dims); err != nil {
				return nil, err
			}
		case num == 2 && wire == wireVarint: // data_type
			v, err := c.varint()
			if err != nil {
				return nil, err
			}
			t.DataType = int32(v)
		case num == 4 && (wire == wireFixed32 || wire == wireBytes): // float_data
			if err := readPackedFloats(c, wire, &t.FloatData); err != nil {
				return nil, err
			}
		case num == 5 && (wire == wireVarint || wire == wireBytes): // int32_data
			if wire == wireBytes {
				// packed varint
				sub, err := c.sub()
				if err != nil {
					return nil, err
				}
				for !sub.eof() {
					v, err := sub.varint()
					if err != nil {
						return nil, err
					}
					t.Int32Data = append(t.Int32Data, int32(v))
				}
			} else {
				v, err := c.varint()
				if err != nil {
					return nil, err
				}
				t.Int32Data = append(t.Int32Data, int32(v))
			}
		case num == 7 && (wire == wireVarint || wire == wireBytes): // int64_data
			if err := readPackedInt64s(c, wire, &t.Int64Data); err != nil {
				return nil, err
			}
		case num == 8 && wire == wireBytes: // name
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			t.Name = string(s)
		case num == 9 && wire == wireBytes: // raw_data
			s, err := c.bytes()
			if err != nil {
				return nil, err
			}
			t.Raw = s
		case num == 13 && wire == wireBytes: // external_data
			sub, err := c.sub()
			if err != nil {
				return nil, err
			}
			k, v, err := decodeStringEntry(sub)
			if err != nil {
				return nil, err
			}
			switch k {
			case "location":
				t.ExtPath = v
			case "offset":
				t.ExtOffset = parseInt(v)
			case "length":
				t.ExtLength = parseInt(v)
			case "checksum":
				// 不校验
			}
		case num == 14 && wire == wireVarint: // data_location
			v, err := c.varint()
			if err != nil {
				return nil, err
			}
			t.External = v == 1
		default:
			if err := c.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return t, nil
}

func decodeStringEntry(c *cursor) (key, value string, err error) {
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return "", "", err
		}
		switch {
		case num == 1 && wire == wireBytes:
			s, err := c.bytes()
			if err != nil {
				return "", "", err
			}
			key = string(s)
		case num == 2 && wire == wireBytes:
			s, err := c.bytes()
			if err != nil {
				return "", "", err
			}
			value = string(s)
		default:
			if err := c.skip(wire); err != nil {
				return "", "", err
			}
		}
	}
	return key, value, nil
}

func decodeValueInfo(c *cursor) (ValueInfo, error) {
	var vi ValueInfo
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return vi, err
		}
		switch {
		case num == 1 && wire == wireBytes: // name
			s, err := c.bytes()
			if err != nil {
				return vi, err
			}
			vi.Name = string(s)
		case num == 2 && wire == wireBytes: // type（TypeProto）
			sub, err := c.sub()
			if err != nil {
				return vi, err
			}
			vi.ElemType, vi.Shape, err = decodeTypeProto(sub)
			if err != nil {
				return vi, err
			}
		default:
			if err := c.skip(wire); err != nil {
				return vi, err
			}
		}
	}
	return vi, nil
}

func decodeTypeProto(c *cursor) (elemType int32, shape []Dim, err error) {
	for !c.eof() {
		num, wire, err := c.tag()
		if err != nil {
			return 0, nil, err
		}
		switch {
		case num == 1 && wire == wireBytes: // tensor_type
			sub, err := c.sub()
			if err != nil {
				return 0, nil, err
			}
			for !sub.eof() {
				n2, w2, err := sub.tag()
				if err != nil {
					return 0, nil, err
				}
				switch {
				case n2 == 1 && w2 == wireVarint: // elem_type
					v, err := sub.varint()
					if err != nil {
						return 0, nil, err
					}
					elemType = int32(v)
				case n2 == 2 && w2 == wireBytes: // shape
					sh, err := sub.sub()
					if err != nil {
						return 0, nil, err
					}
					for !sh.eof() {
						n3, w3, err := sh.tag()
						if err != nil {
							return 0, nil, err
						}
						if n3 == 1 && w3 == wireBytes { // dim
							dsub, err := sh.sub()
							if err != nil {
								return 0, nil, err
							}
							var d Dim
							for !dsub.eof() {
								n4, w4, err := dsub.tag()
								if err != nil {
									return 0, nil, err
								}
								switch {
								case n4 == 1 && w4 == wireVarint:
									v, err := dsub.varint()
									if err != nil {
										return 0, nil, err
									}
									d.Value = int64(v)
								case n4 == 2 && w4 == wireBytes:
									s, err := dsub.bytes()
									if err != nil {
										return 0, nil, err
									}
									d.Param = string(s)
								default:
									if err := dsub.skip(w4); err != nil {
										return 0, nil, err
									}
								}
							}
							shape = append(shape, d)
						} else if err := sh.skip(w3); err != nil {
							return 0, nil, err
						}
					}
				default:
					if err := sub.skip(w2); err != nil {
						return 0, nil, err
					}
				}
			}
		default:
			if err := c.skip(wire); err != nil {
				return 0, nil, err
			}
		}
	}
	return elemType, shape, nil
}

// readPackedInt64s 读 repeated int64：packed（wire 2）或逐个 varint。
func readPackedInt64s(c *cursor, wire int, out *[]int64) error {
	if wire == wireVarint {
		v, err := c.varint()
		if err != nil {
			return err
		}
		*out = append(*out, int64(v))
		return nil
	}
	sub, err := c.sub()
	if err != nil {
		return err
	}
	for !sub.eof() {
		v, err := sub.varint()
		if err != nil {
			return err
		}
		*out = append(*out, int64(v))
	}
	return nil
}

func readPackedFloats(c *cursor, wire int, out *[]float32) error {
	if wire == wireFixed32 {
		v, err := c.fixed32()
		if err != nil {
			return err
		}
		*out = append(*out, math.Float32frombits(v))
		return nil
	}
	sub, err := c.sub()
	if err != nil {
		return err
	}
	for !sub.eof() {
		v, err := sub.fixed32()
		if err != nil {
			return err
		}
		*out = append(*out, math.Float32frombits(v))
	}
	return nil
}

func parseInt(s string) int64 {
	var n int64
	neg := false
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if i == 0 && ch == '-' {
			neg = true
			continue
		}
		if ch < '0' || ch > '9' {
			break
		}
		n = n*10 + int64(ch-'0')
	}
	if neg {
		return -n
	}
	return n
}
