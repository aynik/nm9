#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>
namespace nm {
using Vec = std::vector<float>;
using Weights = std::unordered_map<std::string, Vec>;
constexpr std::size_t PackedModelBytes = 101392800;
struct InvalidModel : std::runtime_error {
  using std::runtime_error::runtime_error;
};
Weights read_weights(const std::string &path, bool encoder);
struct Tensor {
  std::shared_ptr<void> storage;
  int rows = 0, cols = 0;
  int count() const { return rows * cols; }
  void *ptr() const { return storage.get(); }
};
enum class Device { Auto, CPU, GPU };
struct GpuError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Backend {
  virtual ~Backend() = default;
  virtual Device type() const = 0;
  virtual std::string name() const = 0;
  virtual Tensor alloc(int rows, int cols) = 0;
  virtual void put(const Tensor &, const float *) = 0;
  virtual void get(const Tensor &, float *) = 0;
  // Row-major C = X W^T. Offset counts C rows.
  virtual void mm(const Tensor &x, const Tensor &w, const Tensor &y, int offset) = 0;
  virtual void apply(int op, const Tensor &y, const Tensor &a, const Tensor &b, const Tensor &c,
                     int p, int q, int r, int s) = 0;
};
std::unique_ptr<Backend> backend(Device);
struct Model {
  Backend &dev;
  bool encoder;
  Model(Backend &, const std::string &, bool);
  Vec run(const float *input, int frames);

private:
  std::unordered_map<std::string, Tensor> weights;
  Tensor at(const std::string &name, int cols) const;
  Tensor op(int kind, int n, int d, const Tensor &a, const Tensor &b = {}, const Tensor &c = {},
            int p = 0, int q = 0, int r = 0, int s = 0);
  Tensor linear(const Tensor &, const std::string &, int taps = 1, int dilation = 1, int stride = 1,
                int padding = 0);
  Tensor snake(const Tensor &, const std::string &);
  Tensor residual(Tensor, const std::string &);
  Tensor analysis(const Tensor &);
  Tensor synthesis(const Tensor &);
};
} // namespace nm
