#include <array>
#include "model.h"
#include "kernels.h"
#include <cmath>
namespace nm {
namespace {
Vec transposed(const Vec &x, int cols) {
  int n = int(x.size()) / cols;
  Vec y(x.size());
  for (int i = 0; i < n; i++)
    for (int j = 0; j < cols; j++)
      y[j * n + i] = x[i * cols + j];
  return y;
}
// Small projections evaluated once at load time.
Vec project(const Vec &a, const Vec &b, int k) {
  int m = int(a.size()) / k, n = int(b.size()) / k;
  Vec c(m * n);
  for (int i = 0; i < m; i++)
    for (int l = 0; l < k; l++)
      for (int j = 0; j < n; j++)
        c[i * n + j] += a[i * k + l] * b[l * n + j];
  return c;
}
void prepare(Weights &w, bool enc) {
  auto get = [&](std::string name) -> Vec & { return w.at(name); };
  if (enc) {
    auto &white = get("anchor/white");
    auto &scale = get("anchor/scale");
    auto base = project(white, get("lookup/skip"), 180);
    auto &out = get("lookup/out");
    auto &bias = get("lookup/bias");
    for (size_t i = 0; i < base.size(); i++)
      base[i] = get("anchor/base")[i] + base[i] * scale[i % 128];
    for (size_t i = 0; i < out.size(); i++)
      out[i] *= scale[i % 128];
    for (int i = 0; i < 128; i++)
      bias[i] = get("anchor/dc")[i] + bias[i] * scale[i];
    w["direct"] = transposed(base, 128);
    w["key"] = transposed(project(white, get("lookup/proj"), 180), 128);
    w["mix"] = transposed(get("lookup/mix"), 128);
    w["out"] = transposed(out, 128);
    get("model/conv2.weight").resize(64 * 3 * 2048);
    get("model/conv2.bias").resize(64);
  } else {
    auto &white = get("anchor/white");
    w["base"] = project(get("anchor/weight"), white, 128);
    w["proj"] = transposed(project(white, get("lookup/proj"), 128), 64);
    w["bank"] = project(get("lookup/bank"), get("anchor/out"), 4);
    for (int i = 0; i < 4; i++) {
      auto &a = get("model/blocks." + std::to_string(i) + ".conv_t1.weight");
      int channels = 1024 >> i, taps = 2 * std::array<int, 4>{10, 6, 4, 4}[i], width = 2 * channels;
      // Packed order is output, tap, input. GEMM expands time before channels.
      Vec y(a.size());
      for (int j = 0; j < channels; j++)
        for (int t = 0; t < taps; t++)
          std::copy_n(&a[(j * taps + t) * width], width, &y[(t * channels + j) * width]);
      a.swap(y);
    }
  }
  for (auto &[name, v] : w) {
    bool beta = name.find(".beta") != std::string::npos;
    if (beta || name.find(".alpha") != std::string::npos)
      for (float &a : v) {
        a = std::clamp(std::exp(a), 1e-3f, 1e3f);
        if (beta)
          a = 1.f / (a + 1e-9f);
      }
  }
}
} // namespace
Model::Model(Backend &device, const std::string &path, bool enc) : dev(device), encoder(enc) {
  auto host = read_weights(path, enc);
  prepare(host, enc);
  for (auto &[name, values] : host) {
    auto a = dev.alloc(1, int(values.size()));
    dev.put(a, values.data());
    weights[name] = a;
    Vec().swap(values);
  }
}
Tensor Model::at(const std::string &name, int cols) const {
  auto t = weights.at(name);
  if (t.cols % cols)
    throw std::runtime_error("Invalid tensor " + name);
  t.rows = t.cols / cols;
  t.cols = cols;
  return t;
}
Tensor Model::op(int kind, int n, int d, const Tensor &a, const Tensor &b, const Tensor &c, int p,
                 int q, int r, int s) {
  auto y = dev.alloc(n, d);
  dev.apply(kind, y, a, b, c, p, q, r, s);
  return y;
}
Tensor Model::linear(const Tensor &x, const std::string &key, int taps, int dilation, int stride,
                     int padding) {
  auto w = at(key, x.cols * taps);
  int rows = (x.rows + 2 * padding - dilation * (taps - 1) - 1) / stride + 1;
  auto y = dev.alloc(rows, w.rows);
  if (taps == 1) {
    dev.mm(x, w, y, 0);
    return y;
  }
  // Bound patch workspace even for the early 24 kHz activations.
  int chunk = std::max(256, (16 * 1024 * 1024 / w.cols / 256) * 256);
  for (int i = 0; i < rows; i += chunk) {
    auto a = op(Patch, std::min(rows - i, chunk), w.cols, x, {}, {}, x.cols, dilation, stride,
                i * stride - padding);
    dev.mm(a, w, y, i);
  }
  return y;
}
Tensor Model::snake(const Tensor &x, const std::string &k) {
  return op(Snake, x.rows, x.cols, x, at(k + ".alpha", x.cols), at(k + ".beta", x.cols));
}
Tensor Model::residual(Tensor x, const std::string &name) {
  int dilation = 1;
  for (int j = 1; j <= 3; j++, dilation *= 3) {
    auto k = name + ".res_unit" + std::to_string(j);
    auto a = linear(snake(x, k + ".snake1"), k + ".conv1.weight", 7, dilation, 1, 3 * dilation);
    auto b = op(Bias, x.rows, x.cols, a, at(k + ".conv1.bias", x.cols));
    auto y = linear(snake(b, k + ".snake2"), k + ".conv2.weight");
    x = op(Residual, x.rows, x.cols, y, at(k + ".conv2.bias", x.cols), x);
  }
  return x;
}
Tensor Model::analysis(const Tensor &pcm) {
  const int n = pcm.rows;
  Tensor x;
  {
    auto h = linear(pcm, "key", 45, 1, 1, 22);
    auto v = op(ReadPair, n, 128, h, at("lookup/bank", 2));
    auto q = op(Add, n, 128, h, linear(v, "mix"));
    v = op(Add, n, 128, v, op(ReadPair, n, 128, q, at("lookup/second", 2)));
    auto y = op(Residual, n, 128, linear(v, "out"), at("lookup/bias", 128),
                linear(pcm, "direct", 45, 1, 1, 22));
    auto d = op(FrontEdge, 2, 2816, pcm, at("edges/weight", 2816), at("edges/bias", 2816));
    x = op(Ends, n, 128, y, d, {}, 2816);
  }
  int i = 0;
  for (int s : {4, 4, 6, 10}) {
    auto k = "model/blocks." + std::to_string(++i);
    x = residual(x, k);
    auto h = linear(snake(x, k + ".snake1"), k + ".conv1.weight", 2 * s, 1, s, s / 2);
    x = op(Bias, h.rows, h.cols, h, at(k + ".conv1.bias", h.cols));
  }
  auto y = linear(snake(x, "model/snake1"), "model/conv2.weight", 3, 1, 1, 1);
  return op(Bias, y.rows, 64, y, at("model/conv2.bias", 64));
}
Tensor Model::synthesis(const Tensor &z) {
  auto x = op(Bias, z.rows, 2048, linear(z, "model/conv1.weight", 7, 1, 1, 3),
              at("model/conv1.bias", 2048));
  int i = 0;
  for (int s : {10, 6, 4, 4}) {
    auto k = "model/blocks." + std::to_string(i++);
    auto a = linear(snake(x, k + ".snake1"), k + ".conv_t1.weight");
    int d = x.cols / 2;
    x = op(Overlap, x.rows * s, d, a, at(k + ".conv_t1.bias", d), {}, s);
    x = residual(x, k);
  }
  auto h = snake(x, "model/blocks.4.snake1");
  auto centered = op(Subtract, h.rows, 128, h, at("anchor/mu", 128));
  auto base = op(Bias, h.rows, 4, linear(centered, "base", 7, 1, 1, 3), at("anchor/bias", 4));
  auto q = op(Bias, h.rows, 64, linear(linear(centered, "proj"), "lookup/time", 7, 1, 1, 3),
              at("lookup/offset", 64));
  auto y = op(Synthesis, h.rows, 4, q, at("bank", 4), base);
  auto ends = op(BackInput, 2, 1280, h, y, {}, y.count());
  auto delta = op(BackEdge, 2, 192, ends, at("edges/weight", 192), at("edges/bias", 192));
  return op(Ends, y.rows, 4, y, delta, {}, 192, 1);
}
Vec Model::run(const float *input, int frames) {
  if (frames < 1 || frames > 192)
    throw std::runtime_error("Invalid tile length");
  auto x = encoder ? dev.alloc(frames * 960, 4) : dev.alloc(frames, 64);
  dev.put(x, input);
  auto y = encoder ? analysis(x) : synthesis(x);
  if (y.count() != frames * (encoder ? 64 : 3840))
    throw std::runtime_error("Inconsistent network output");
  Vec result(y.count());
  dev.get(y, result.data());
  for (float v : result)
    if (!std::isfinite(v)) {
      if (dev.type() == Device::GPU)
        throw GpuError("Nonfinite GPU inference result");
      throw std::runtime_error("Nonfinite CPU inference result");
    }
  return result;
}
} // namespace nm
