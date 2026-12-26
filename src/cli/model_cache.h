/**
 * Model checkpoint resolution, cache locking, and atomic HTTPS download.
 */
#pragma once

#include "cli/options.h"
#include "model/model.h"

namespace nm {

void resolveModelPath(Options &options);
Model loadModel(const Options &options, Backend &device);

} // namespace nm
