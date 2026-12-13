package onnx

import "errors"

// protobuf wire format 底层解码。只实现 ONNX 文件用到的形式：
// varint、fixed32/64、length-delimited；不处理 group（wire type 3/4）。

const (
	wireVarint  = 0
	wireFixed64 = 1
	wireBytes   = 2
	wireFixed32 = 5
)

var errTruncated = errors.New("onnx: 输入截断或字段越界")

// cursor 为只读字节游标，全部解码函数基于它推进。
type cursor struct {
	b   []byte
	pos int
}

func (c *cursor) eof() bool { return c.pos >= len(c.b) }

// tag 读一个字段头，返回字段号与 wire type。
func (c *cursor) tag() (num int, wire int, err error) {
	v, err := c.varint()
	if err != nil {
		return 0, 0, err
	}
	num = int(v >> 3)
	wire = int(v & 7)
	if num == 0 {
		return 0, 0, errors.New("onnx: 非法字段号 0")
	}
	return num, wire, nil
}

func (c *cursor) varint() (uint64, error) {
	var v uint64
	for shift := uint(0); ; shift += 7 {
		if c.pos >= len(c.b) {
			return 0, errTruncated
		}
		if shift >= 64 {
			return 0, errors.New("onnx: varint 超过 64 位")
		}
		ch := c.b[c.pos]
		c.pos++
		v |= uint64(ch&0x7f) << shift
		if ch < 0x80 {
			return v, nil
		}
	}
}

func (c *cursor) fixed32() (uint32, error) {
	if c.pos+4 > len(c.b) {
		return 0, errTruncated
	}
	b := c.b[c.pos : c.pos+4]
	c.pos += 4
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24, nil
}

func (c *cursor) fixed64() (uint64, error) {
	if c.pos+8 > len(c.b) {
		return 0, errTruncated
	}
	b := c.b[c.pos : c.pos+8]
	c.pos += 8
	var v uint64
	for i := 0; i < 8; i++ {
		v |= uint64(b[i]) << (8 * i)
	}
	return v, nil
}

// bytes 读 length-delimited 字段，返回对底层缓冲的切片（零拷贝）。
func (c *cursor) bytes() ([]byte, error) {
	n, err := c.varint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(c.b)-c.pos) {
		return nil, errTruncated
	}
	s := c.b[c.pos : c.pos+int(n)]
	c.pos += int(n)
	return s, nil
}

// skip 跳过一个未知字段。
func (c *cursor) skip(wire int) error {
	switch wire {
	case wireVarint:
		_, err := c.varint()
		return err
	case wireFixed64:
		_, err := c.fixed64()
		return err
	case wireBytes:
		_, err := c.bytes()
		return err
	case wireFixed32:
		_, err := c.fixed32()
		return err
	default:
		return errors.New("onnx: 不支持的 wire type（group 起止或保留值）")
	}
}

// sub 游标进入一段 length-delimited 子消息。
func (c *cursor) sub() (*cursor, error) {
	s, err := c.bytes()
	if err != nil {
		return nil, err
	}
	return &cursor{b: s}, nil
}
