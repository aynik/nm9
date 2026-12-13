// Pointwise operations shared by the host, CUDA and the embedded Metal shader.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define SPACE device
#define FN inline
#elif defined(__CUDACC__)
#define SPACE
#define FN __device__ inline
#else
#include <cmath>
#define SPACE
#define FN inline
using std::fmax;
using std::fmin;
using std::sin;
#endif
struct OpArgs {
  int op, n, d, p, q, r, s;
};
enum OpCode {
  Patch,
  Overlap,
  Snake,
  Add,
  Bias,
  Residual,
  Subtract,
  ReadPair,
  Synthesis,
  FrontEdge,
  BackInput,
  BackEdge,
  Ends
};
FN float interp(SPACE const float *w, int size, int step, float x, float y) {
  x = fmin(fmax(x, 0.f), float(size - 1));
  y = fmin(fmax(y, 0.f), float(size - 1));
  int r = int(x), c = int(y);
  if (r == size - 1)
    --r;
  if (c == size - 1)
    --c;
  float a = x - r, b = y - c;
  int j = (r * size + c) * step, k = j + size * step;
  return (1 - a) * ((1 - b) * w[j] + b * w[j + step]) + a * ((1 - b) * w[k] + b * w[k + step]);
}
FN float element(int i, OpArgs t, SPACE const float *a, SPACE const float *b,
                 SPACE const float *c) {
  int j = i % t.d;
  switch (t.op) {
  case Patch: {
    // p = input channels, q = dilation, r = stride, s = first padded row.
    int x = ((i / t.d) * t.r + t.s + (j / t.p) * t.q) * t.p + j % t.p;
    return x < 0 || x >= t.n ? 0.f : a[x];
  }
  case Overlap: {
    int z = i + t.p * t.d / 2, w = t.p * t.d;
    int addr = 2 * w * (z / w) + z % w;
    return (addr >= t.n ? 0.f : a[addr]) + (addr < w ? 0.f : a[addr - w]) + b[j];
  }
  case Snake: {
    float v = sin(a[i] * b[j]);
    return a[i] + v * v * c[j];
  }
  case Add:
    return a[i] + b[i];
  case Bias:
    return a[i] + b[j];
  case Residual:
    return a[i] + b[j] + c[i];
  case Subtract:
    return a[i] - b[j];
  case ReadPair: {
    int off = i & ~1;
    return interp(b + (j / 2) * 97 * 97 * 2 + (j % 2), 97, 2, a[off] * 20.f + 48,
                  a[off + 1] * 20.f + 48);
  }
  case Synthesis: {
    float sum = c[i];
    for (int h = 0; h < 32; ++h) {
      int at = (i / 4) * 64 + 2 * h;
      sum += interp(b + h * 25 * 25 * 4 + j, 25, 4, a[at] * .5f + 12, a[at + 1] * .5f + 12);
    }
    return sum;
  }
  case FrontEdge: {
    // Two independent affine maps from the outermost 88 stereo sample pairs.
    int side = i / 2816;
    float sum = c[i];
    for (int k = 0; k < 176; k++)
      sum += a[side * (t.n - 176) + k] * b[(side * 176 + k) * 2816 + i % 2816];
    return sum;
  }
  case BackInput: {
    int side = i / 1280, k = i % 1280;
    if (k < 1024)
      return a[side ? t.n - 128 - (k / 128) * 128 + k % 128 : k];
    k -= 1024;
    return b[side ? t.p - 2 - (k / 2) * 2 + k % 2 : k];
  }
  case BackEdge: {
    int side = i / 192;
    float sum = c[i];
    for (int k = 0; k < 1280; ++k)
      sum += a[side * 1280 + k] * b[(side * 1280 + k) * 192 + i % 192];
    return sum;
  }
  case Ends: {
    if (i < t.p)
      return a[i] + b[i];
    if (i < t.n - t.p)
      return a[i];
    int idx = i - t.n + t.p;
    return a[i] + b[t.p + (t.q ? t.p - 2 - (idx / 2) * 2 + idx % 2 : idx)];
  }
  default:
    return 0.f;
  }
}
#undef FN
#undef SPACE
