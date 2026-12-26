/**
 * SafeTensors checkpoint loading and load-time weight preparation for NM9.
 */
#pragma once

#include "core/types.h"

#include <string>

namespace nm {

// Verify checkpoint size and SHA-256, then unpack encoder or decoder tensors.
Weights readWeights(const std::string &path, bool encoder);

// Fold small linear/anchor/lookup projections, transform Snake parameters,
// reorder ConvTranspose1d taps for GEMM, and drop consumed source tensors.
void prepareWeights(Weights &weights, bool encoder);

} // namespace nm
