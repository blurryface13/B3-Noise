# B³-Noise

**[AAAI2027🚀] Beyond Black-Box Noise: Modeling the Printing Pipeline for Robust Watermarking**

B³-Noise is a differentiable print-noise layer for training image watermarks to survive printing and recapture. It combines an ICC-conditioned color proxy, CMYK halftoning based on scanned patterns, and print-scale variation.

![Overview of the proposed printing pipeline](assets/framework.png)

## 📦 Code and data

- [Source code](code/)
- Scanned CMYK halftone patterns (41 tones per channel): [Cyan](data/patterns_c.zip) · [Magenta](data/patterns_m.zip) · [Yellow](data/patterns_y.zip) · [Black](data/patterns_k.zip).
