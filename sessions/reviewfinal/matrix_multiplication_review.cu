// MATRIX MULTIPLICATION WITH CONSTANT SIZE ARRAY
const int N = 1024;

__global__ void matmul(const float a[N][N], const float b[N][N], float c[N][N], int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0;
        for (int k = 0; k < n; k++) {
            sum += a[row][k] * b[k][col];
        }
        c[row][col] = sum;
    }
}


//matrix multiplication with dynamic size array

__global__ void matmul_dynamic(const float *a, const float *b, float *c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0;
        for (int k = 0; k < n; k++) {
            sum += a[row * n + k] * b[k * n + col];

        }
    }
}

void matmul_host(const float a[], const float b[], float c[], int n) {
    // suppose we have three matrices on device
    float *a_dev, *b_dev, *c_dev;
    cudaMalloc((void**)&a_dev, n * n * sizeof(float));
    cudaMalloc((void**)&b_dev, n * n * sizeof(float));
    cudaMalloc((void**)&c_dev, n * n * sizeof(float));
    // suppose we filled them with data, focus on the call
    // call kernel
    const int blockSize = 16;
    dim3 block(blockSize, blockSize);
    dim3 grid(n/blockSize, n/blockSize);
    matmul_dynamic<<<grid, block>>>(a_dev, b_dev, c_dev, n);
    cudaMemcpy(c, c_dev, n * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(a_dev);
    cudaFree(b_dev);
    cudaFree(c_dev);
}

// matrix multiplication with dynamic size array and shared memory
__global__ void matmul_dynamic_shared(const float *a, const float *b, float *c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;