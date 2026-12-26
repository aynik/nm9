/**
 * Specialized 2D and float4 Metal compute kernels for NM9 inference.
 *
 * Eliminates the monolithic per-element opcode switch and integer division /
 * modulo per scalar float in favor of dedicated pipelines and shared bilinear
 * coordinate evaluation across stereo pairs (encoder) and 4-channel ticks
 * (decoder).
 */
#include <metal_stdlib>
using namespace metal;

struct PatchParams {
  int inRows;
  int inCols4;
  int outRows;
  int outCols4;
  int dilation;
  int stride;
  int firstPaddedRow;
};

struct PatchScalarParams {
  int inRows;
  int inCols;
  int outRows;
  int outCols;
  int dilation;
  int stride;
  int firstPaddedRow;
};

struct OverlapParams {
  int inRows;
  int outRows;
  int cols4;
  int stride;
};

struct Elem2DParams {
  int rows;
  int cols4;
};

struct Elem1DParams {
  int count4;
};

struct EdgeParams {
  int total;
  int edgeElements;
  int reverseTailPairs;
};

struct FrontEdgeParams {
  int pcmCount;
};

struct BackInputParams {
  int featCount;
  int waveCount;
};

kernel void extract_patches_f4(device float4 *out [[buffer(0)]],
                               device const float4 *input [[buffer(1)]],
                               constant PatchParams &p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.outCols4 || int(gid.y) >= p.outRows) return;
  const int tap = int(gid.x) / p.inCols4;
  const int col4 = int(gid.x) - tap * p.inCols4;
  const int inRow = int(gid.y) * p.stride + p.firstPaddedRow + tap * p.dilation;
  out[gid.y * p.outCols4 + gid.x] =
      (inRow >= 0 && inRow < p.inRows) ? input[inRow * p.inCols4 + col4] : float4(0.f);
}

kernel void extract_patches_scalar(device float *out [[buffer(0)]],
                                   device const float *input [[buffer(1)]],
                                   constant PatchScalarParams &p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.outCols || int(gid.y) >= p.outRows) return;
  const int tap = int(gid.x) / p.inCols;
  const int col = int(gid.x) - tap * p.inCols;
  const int inRow = int(gid.y) * p.stride + p.firstPaddedRow + tap * p.dilation;
  out[gid.y * p.outCols + gid.x] =
      (inRow >= 0 && inRow < p.inRows) ? input[inRow * p.inCols + col] : 0.f;
}

kernel void overlap_add_bias_f4(device float4 *out [[buffer(0)]],
                                device const float4 *input [[buffer(1)]],
                                device const float4 *bias [[buffer(2)]],
                                constant OverlapParams &p [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.outRows) return;
  const int shifted = int(gid.y) + p.stride / 2;
  const int frame = shifted / p.stride;
  const int phase = shifted - frame * p.stride;
  const int inRow = 2 * frame * p.stride + phase;
  float4 sum = bias[gid.x];
  if (inRow < p.inRows) sum += input[inRow * p.cols4 + gid.x];
  if (inRow >= p.stride) sum += input[(inRow - p.stride) * p.cols4 + gid.x];
  out[gid.y * p.cols4 + gid.x] = sum;
}

kernel void snake_f4(device float4 *out [[buffer(0)]],
                     device const float4 *input [[buffer(1)]],
                     device const float4 *alpha [[buffer(2)]],
                     device const float4 *beta [[buffer(3)]],
                     constant Elem2DParams &p [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.rows) return;
  const int idx = int(gid.y) * p.cols4 + int(gid.x);
  const float4 x = input[idx];
  const float4 v = sin(x * alpha[gid.x]);
  out[idx] = x + v * v * beta[gid.x];
}

kernel void bias_snake_f4(device float4 *out [[buffer(0)]],
                          device const float4 *input [[buffer(1)]],
                          device const float4 *bias [[buffer(2)]],
                          device const float4 *alpha [[buffer(3)]],
                          device const float4 *beta [[buffer(4)]],
                          constant Elem2DParams &p [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.rows) return;
  const int idx = int(gid.y) * p.cols4 + int(gid.x);
  const float4 s = input[idx] + bias[gid.x];
  const float4 v = sin(s * alpha[gid.x]);
  out[idx] = s + v * v * beta[gid.x];
}

kernel void add_f4(device float4 *out [[buffer(0)]],
                   device const float4 *lhs [[buffer(1)]],
                   device const float4 *rhs [[buffer(2)]],
                   constant Elem1DParams &p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
  if (int(i) >= p.count4) return;
  out[i] = lhs[i] + rhs[i];
}

kernel void add_bias_f4(device float4 *out [[buffer(0)]],
                        device const float4 *input [[buffer(1)]],
                        device const float4 *bias [[buffer(2)]],
                        constant Elem2DParams &p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.rows) return;
  const int idx = int(gid.y) * p.cols4 + int(gid.x);
  out[idx] = input[idx] + bias[gid.x];
}

kernel void add_bias_residual_f4(device float4 *out [[buffer(0)]],
                                 device const float4 *input [[buffer(1)]],
                                 device const float4 *bias [[buffer(2)]],
                                 device const float4 *skip [[buffer(3)]],
                                 constant Elem2DParams &p [[buffer(4)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.rows) return;
  const int idx = int(gid.y) * p.cols4 + int(gid.x);
  out[idx] = input[idx] + bias[gid.x] + skip[idx];
}

kernel void subtract_bias_f4(device float4 *out [[buffer(0)]],
                             device const float4 *input [[buffer(1)]],
                             device const float4 *bias [[buffer(2)]],
                             constant Elem2DParams &p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.cols4 || int(gid.y) >= p.rows) return;
  const int idx = int(gid.y) * p.cols4 + int(gid.x);
  out[idx] = input[idx] - bias[gid.x];
}

// One thread computes one bilinear lookup pair (2 output floats) with shared coordinates.
kernel void lookup_encoder_pairs(device float2 *out [[buffer(0)]],
                                 device const float2 *coords [[buffer(1)]],
                                 device const float *table [[buffer(2)]],
                                 constant int &rows [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= 64 || int(gid.y) >= rows) return;
  const int idx = int(gid.y) * 64 + int(gid.x);
  const float2 c = coords[idx] * 20.f + 48.f;
  const float x = clamp(c.x, 0.f, 96.f);
  const float y = clamp(c.y, 0.f, 96.f);
  int r = int(x);
  int col = int(y);
  if (r == 96) --r;
  if (col == 96) --col;
  const float a = x - float(r);
  const float b = y - float(col);
  const float w00 = (1.f - a) * (1.f - b);
  const float w01 = (1.f - a) * b;
  const float w10 = a * (1.f - b);
  const float w11 = a * b;
  device const float2 *grid =
      reinterpret_cast<device const float2 *>(table + int(gid.x) * 97 * 97 * 2);
  const int j = r * 97 + col;
  const int k = j + 97;
  out[idx] = w00 * grid[j] + w01 * grid[j + 1] + w10 * grid[k] + w11 * grid[k + 1];
}

// One thread synthesizes all 4 stereo-pair output channels for one 24 kHz tick.
kernel void synthesize_waveform(device float4 *out [[buffer(0)]],
                                device const float2 *coords [[buffer(1)]],
                                device const float *table [[buffer(2)]],
                                device const float4 *base [[buffer(3)]],
                                constant int &rows [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
  if (int(i) >= rows) return;
  float4 sum = base[i];
  device const float2 *qRow = coords + int(i) * 32;
  for (int head = 0; head < 32; ++head) {
    const float2 c = qRow[head] * 0.5f + 12.f;
    const float x = clamp(c.x, 0.f, 24.f);
    const float y = clamp(c.y, 0.f, 24.f);
    int r = int(x);
    int col = int(y);
    if (r == 24) --r;
    if (col == 24) --col;
    const float a = x - float(r);
    const float b = y - float(col);
    const float w00 = (1.f - a) * (1.f - b);
    const float w01 = (1.f - a) * b;
    const float w10 = a * (1.f - b);
    const float w11 = a * b;
    device const float4 *grid =
        reinterpret_cast<device const float4 *>(table + head * 25 * 25 * 4);
    const int j = r * 25 + col;
    const int k = j + 25;
    sum += w00 * grid[j] + w01 * grid[j + 1] + w10 * grid[k] + w11 * grid[k + 1];
  }
  out[i] = sum;
}

kernel void compute_front_edges(device float *out [[buffer(0)]],
                                device const float *pcm [[buffer(1)]],
                                device const float *weight [[buffer(2)]],
                                device const float *bias [[buffer(3)]],
                                constant FrontEdgeParams &p [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= 2816 || int(gid.y) >= 2) return;
  const int side = int(gid.y);
  const int col = int(gid.x);
  const int idx = side * 2816 + col;
  float sum = bias[idx];
  device const float *src = pcm + side * (p.pcmCount - 176);
  device const float *wCol = weight + (side * 176) * 2816 + col;
  for (int k = 0; k < 176; ++k) {
    sum += src[k] * wCol[k * 2816];
  }
  out[idx] = sum;
}

kernel void gather_back_edge_input(device float *out [[buffer(0)]],
                                   device const float *features [[buffer(1)]],
                                   device const float *waveform [[buffer(2)]],
                                   constant BackInputParams &p [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= 1280 || int(gid.y) >= 2) return;
  const int side = int(gid.y);
  const int k = int(gid.x);
  const int idx = side * 1280 + k;
  if (k < 1024) {
    out[idx] = side ? features[p.featCount - 128 - (k / 128) * 128 + (k & 127)] : features[k];
  } else {
    const int wk = k - 1024;
    out[idx] = side ? waveform[p.waveCount - 2 - (wk / 2) * 2 + (wk & 1)] : waveform[wk];
  }
}

kernel void compute_back_edges(device float *out [[buffer(0)]],
                               device const float *edgeInput [[buffer(1)]],
                               device const float *weight [[buffer(2)]],
                               device const float *bias [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= 192 || int(gid.y) >= 2) return;
  const int side = int(gid.y);
  const int col = int(gid.x);
  const int idx = side * 192 + col;
  float sum = bias[idx];
  device const float *src = edgeInput + side * 1280;
  device const float *wCol = weight + (side * 1280) * 192 + col;
  for (int k = 0; k < 1280; ++k) {
    sum += src[k] * wCol[k * 192];
  }
  out[idx] = sum;
}

kernel void apply_edge_corrections(device float *out [[buffer(0)]],
                                   device const float *input [[buffer(1)]],
                                   device const float *edges [[buffer(2)]],
                                   constant EdgeParams &p [[buffer(3)]],
                                   uint i [[thread_position_in_grid]]) {
  if (int(i) >= p.total) return;
  const int ii = int(i);
  if (ii < p.edgeElements) {
    out[i] = input[i] + edges[i];
    return;
  }
  if (ii < p.total - p.edgeElements) {
    out[i] = input[i];
    return;
  }
  const int idx = ii - p.total + p.edgeElements;
  const int edgeIdx =
      p.edgeElements + (p.reverseTailPairs ? p.edgeElements - 2 - (idx / 2) * 2 + (idx & 1) : idx);
  out[i] = input[i] + edges[edgeIdx];
}
