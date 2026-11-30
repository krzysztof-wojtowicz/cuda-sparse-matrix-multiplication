#pragma once

// In-place exclusive scan on the GPU (Blelloch): data[i] = data[0] + ... + data[i-1].
// Returns the total sum to the host (synchronous). The total must fit in int.

#include "cuda_utils.cuh"

int exclusiveScanGpu(DeviceBuffer<int> &data);
