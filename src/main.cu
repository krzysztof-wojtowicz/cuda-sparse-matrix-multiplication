#include "ide_support.h"

#include <iostream>

__global__ void hello() {
    printf("Hello from thread %d\n", threadIdx.x);
}

int main() {
    hello<<<1, 3>>>();
    cudaDeviceSynchronize();

    return 0;
}