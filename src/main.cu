#include "ide_support.cuh"
#include "cuda_utils.cuh"
#include "formats.h"

int main() {
    printDeviceInfo();

    std::vector<float> h(1 << 20, 1.0f);
    DeviceBuffer<float> d;

    GpuTimer t;
    t.start();
    d.copyFromHost(h);
    std::printf("H2D 4 MB: %.3f ms\n", t.stop());
    return 0;   // d frees itself here - no cudaFree needed
}