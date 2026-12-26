#include "backend/backend.h"
#include "core/types.h"
#include "model/model.h"
#include <random>
#include <iostream>

// Exercise the transition from the file's leading tile to interior tiles.
// On Metal this used to fail even though every tile worked in isolation.
int main(int argc, char **argv) {
  using namespace nm;
  try {
    if (argc != 2)
      throw std::runtime_error("Expected a model path");
    auto device = backend(Device::GPU);
    Model model(*device, argv[1], false);
    std::mt19937 random(43);
    std::normal_distribution<float> normal;
    Vec z((6 * Tile + Context) * 64);
    for (auto &v : z)
      v = normal(random);
    Vec reference;
    for (int step = 0; step < 6; ++step) {
      int first = std::max(0, step * Tile - Context);
      auto audio = model.run(z.data() + first * 64, (step + 1) * Tile + Context - first);
      if (step == 1)
        reference = std::move(audio);
    }
    auto again = model.run(z.data() + (Tile - Context) * 64, Tile + 2 * Context);
    for (size_t i = 0; i < again.size(); ++i)
      if (std::abs(again[i] - reference[i]) > 1e-4f)
        throw std::runtime_error("Playback changed across repeated tiles");
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
