#include <cuda_runtime.h>
const int n = 16;
const int BLOCK_SIZE = 4;
/**
//     0   1   2    3
a[] = {1,  2,  3,   4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
b[] = {11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
cache[] = {0, 0, 0, 0};
c[]
*/

__global__ void product(float *a, float *b, float* c, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        c[tid] += a[tid] * b[tid];
    }
}


void product_host(float *a, float *b, float* c, int n) {
    const int num_elements = 200;
    product<<<num_elements/80, 80>>>(a, b, c, num_elements);
}

__global__ float dotProduct(float *a, float *b, int n) {
    int tid = threadIdx.x;
    __shared__ float cache[BLOCK_SIZE];
    float sum = 0;
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        sum += a[i] * b[i];
    }
    cache[tid] = sum;
    __syncthreads();
// each thread computes its partial sum
// sum for thread0 = a[0] * b[0] + a[256i] * b[256i]...

    if (tid == 0) {
        float sum = 0;
        for (int i = 0; i < THREAD_NUM; i++) {
            sum += cache[i];
        }
    return sum;
}

int main() {
    const int n = 16;
    float* d_a, *d_b, *d_c;
    cudaMalloc((void**)&d_a, sizeof(float) * 16);
    cudaMalloc((void**)&d_b, sizeof(float) * 16);
    cudaMalloc((void**)&d_c, sizeof(float) * 16);
    // set the numbers up.. not doing this now

    dotProduct<<<1, BLOCK_SIZE>>>(d_a, d_b, d_c, n);
    cudaMemcpy(c, d_c, sizeof(float) * 16, cudaMemcpyDeviceToHost);
}