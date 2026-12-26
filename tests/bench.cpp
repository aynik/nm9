#include "backend/backend.h"
#include "model/model.h"
#include <fstream>
#include <iostream>
#include <chrono>
int main(int argc, char **argv) {
  try {
    if (argc != 8)
      throw std::runtime_error("bench model cpu|gpu e|d frames repeats input.f32 output.f32");
    auto dev = nm::backend(std::string(argv[2]) == "cpu" ? nm::Device::CPU : nm::Device::GPU);
    bool enc = std::string(argv[3]) == "e";
    int n = std::stoi(argv[4]), r = std::stoi(argv[5]);
    auto now = []() {
      return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
          .count();
    };
    double start = now();
    nm::Model m(*dev, argv[1], enc);
    std::cerr << dev->name() << " " << argv[3] << " load " << now() - start << "s\n";
    nm::Vec x(n * (enc ? 3840 : 64));
    if (!std::ifstream(argv[6], std::ios::binary).read((char *)x.data(), x.size() * 4))
      throw std::runtime_error("Bad benchmark input");
    for (int i = 0; i < r; i++) {
      start = now();
      auto y = m.run(x.data(), n);
      auto sec = now() - start;
      std::cerr << n * .04 / sec << "x (" << sec << " s)\n";
      if (i == 0)
        std::ofstream(argv[7], std::ios::binary).write((char *)y.data(), y.size() * 4);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
