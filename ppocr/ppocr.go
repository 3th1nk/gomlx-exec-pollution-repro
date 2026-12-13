// Package ppocr holds the PP-OCR detection pre-processing shared by the
// ONNX repro (../main.go) and the self-consistency checker (../selfcheck).
package ppocr

import (
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	"math"
	"math/rand"
	"os"
)

// ImageRGB 为 8 位 RGB 图。
type ImageRGB struct {
	W, H int
	RGB  []uint8
}

// LoadImage 读取任意标准库支持的图片并转为 8 位 RGB。
func LoadImage(path string) *ImageRGB {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		panic(err)
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	out := &ImageRGB{W: w, H: h, RGB: make([]uint8, w*h*3)}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			o := (y*w + x) * 3
			out.RGB[o] = uint8(r >> 8)
			out.RGB[o+1] = uint8(g >> 8)
			out.RGB[o+2] = uint8(bl >> 8)
		}
	}
	return out
}

// DetPreprocess 为 PP-OCR 检测前处理:RGB → 缩放(min 侧 ≥64、长边 ≤4000、
// 32 取整)→ 双线性 → ImageNet 归一化,返回 NHWC float32。
func DetPreprocess(im *ImageRGB) ([]float32, int, int) {
	h, w := im.H, im.W
	ratio := 1.0
	if float64(min(w, h)) < 64 {
		if h < w {
			ratio = 64 / float64(h)
		} else {
			ratio = 64 / float64(w)
		}
	}
	rh, rw := int(float64(h)*ratio), int(float64(w)*ratio)
	if max(rh, rw) > 4000 {
		r2 := 4000 / float64(max(rh, rw))
		rh, rw = int(float64(rh)*r2), int(float64(rw)*r2)
	}
	nh := max(int(roundHalfEven(float64(rh)/32)*32), 32)
	nw := max(int(roundHalfEven(float64(rw)/32)*32), 32)

	out := make([]float32, nh*nw*3)
	sx := float64(w) / float64(nw)
	sy := float64(h) / float64(nh)
	for y := 0; y < nh; y++ {
		fy := (float64(y)+0.5)*sy - 0.5
		fy = clamp(fy, 0, float64(h-1))
		y0 := int(fy)
		y1 := min(y0+1, h-1)
		wy := fy - float64(y0)
		for x := 0; x < nw; x++ {
			fx := (float64(x)+0.5)*sx - 0.5
			fx = clamp(fx, 0, float64(w-1))
			x0 := int(fx)
			x1 := min(x0+1, w-1)
			wx := fx - float64(x0)
			o := (y*nw + x) * 3
			for c := 0; c < 3; c++ {
				p00 := float64(im.RGB[(y0*w+x0)*3+c])
				p01 := float64(im.RGB[(y0*w+x1)*3+c])
				p10 := float64(im.RGB[(y1*w+x0)*3+c])
				p11 := float64(im.RGB[(y1*w+x1)*3+c])
				out[o+c] = float32(math.Round(p00*(1-wx)*(1-wy) + p01*wx*(1-wy) +
					p10*(1-wx)*wy + p11*wx*wy))
			}
		}
	}
	mean := [3]float64{0.485, 0.456, 0.406}
	std := [3]float64{0.229, 0.224, 0.225}
	for p := 0; p < len(out); p += 3 {
		out[p] = (out[p]/255 - float32(mean[0])) / float32(std[0])
		out[p+1] = (out[p+1]/255 - float32(mean[1])) / float32(std[1])
		out[p+2] = (out[p+2]/255 - float32(mean[2])) / float32(std[2])
	}
	return out, nw, nh
}

func roundHalfEven(v float64) float64 {
	f := float64(int64(v))
	d := v - f
	switch {
	case d > 0.5:
		return f + 1
	case d < 0.5:
		return f
	default:
		if int64(f)%2 == 0 {
			return f
		}
		return f + 1
	}
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// EnsureImage 在图片不存在时生成一张随机噪声图。任意真实扫描图也可。
func EnsureImage(path string, w, h int, seed int64) {
	if _, err := os.Stat(path); err == nil {
		return
	}
	rng := rand.New(rand.NewSource(seed))
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetGray(x, y, color.Gray{Y: uint8(rng.Intn(256))})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		panic(err)
	}
}
