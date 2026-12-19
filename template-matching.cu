#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<cuda_runtime.h>
#include<cub/cub.cuh>

//画像読み込み
int read_raw(char *name, unsigned char *f, int size)
{
    FILE *fp = fopen(name, "rb");
    if(fp == NULL){
        printf("%sが開けません\n", name);
        return 1;
    }
    fread(f, 1, size, fp);
    fclose(fp);
    return 0;
}

//画像書き出し
int write_raw(char *name, unsigned char *f, int size)
{
    FILE *fp = fopen(name, "wb");
    if(fp == NULL){
        printf("%sが書き込めません\n", name);
        return 1;
    }
    fwrite(f, 1, size, fp);
    fclose(fp);
    return 0;
}

//SSD
__global__ void template_matching_ssd(unsigned char *f, unsigned char *t, int w, int h, int *s)
{
    int i, j, d, sum;
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;

    if(x > 256-w || y > 256-h){
        return;
    }

    sum = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            d = f[(y+j)*256 + (x+i)] - t[j*w + i];
            sum += d*d;
        }
    }
    s[y*(257-w) + x] = sum;
}

//SAD
__global__ void template_matching_sad(unsigned char *f, unsigned char *t, int w, int h, int *s)
{
    int i, j, d, sum;
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;

    if(x > 256-w || y > 256-h){
        return;
    }

    sum = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            d = f[(y+j)*256 + (x+i)] - t[j*w + i];
            sum += abs(d);
        }
    }
    s[y*(257-w) + x] = sum;
}

//NCC
__global__ void template_matching_ncc(unsigned char *f, unsigned char *t, int w, int h, double *c)
{
    int i, j;
    double sum_ft, sum_ff, sum_tt, ncc;
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;

    if(x > 256-w || y > 256-h){
        return;
    }

    sum_ft = 0;
    sum_ff = 0;
    sum_tt = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            sum_ft += f[(y+j)*256 + (x+i)] * t[j*w + i];
            sum_ff += f[(y+j)*256 + (x+i)] * f[(y+j)*256 + (x+i)];
            sum_tt += t[j*w + i] * t[j*w + i];
        }
    }
    if(sum_ff*sum_tt == 0){
        ncc = 0;
    }
    else{
        ncc = sum_ft / sqrt(sum_ff*sum_tt);
    }
    c[y*(257-w) + x] = ncc;
}

//ZNCC
__global__ void template_matching_zncc(unsigned char *f, unsigned char *t, int w, int h, double *c)
{
    int i, j;
    double mean_f, mean_t, df, dt, sum_ft, sum_ff, sum_tt, zncc;
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;

    if(x > 256-w || y > 256-h){
        return;
    }

    mean_t = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            mean_t += t[j*w + i];
        }
    }
    mean_t = mean_t / (w*h);

    mean_f = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            mean_f += f[(y+j)*256 + (x+i)];
        }
    }
    mean_f = mean_f / (w*h);

    sum_ft = 0;
    sum_ff = 0;
    sum_tt = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            df = f[(y+j)*256 + (x+i)] - mean_f;
            dt = t[j*w + i] - mean_t;
            sum_ft += df*dt;
            sum_ff += df*df;
            sum_tt += dt*dt;
        }
    }
    if(sum_ff*sum_tt == 0){
        zncc = 0;
    }
    else{
        zncc = sum_ft / sqrt(sum_ff*sum_tt);
    }
    c[y*(257-w) + x] = zncc;
}

//矩形描画
void draw_rectangle(unsigned char *f, int x, int y, int w, int h)
{
    int i, j;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            f[(y+j)*256 + (x+i)] = 255;
        }
    }
}

//CUBの一時メモリは4テンプレートで必要な最大量を計測前に確保
int alloc_temp(int *s_d, double *c_d, cub::KeyValuePair<int, int> *smin_d,
        cub::KeyValuePair<int, double> *cmax_d, int *w, int *h, void **temp_d, size_t *temp_bytes)
{
    int j, n;
    size_t bytes;
    cudaError_t err;

    *temp_bytes = 0;
    for(j = 0; j < 4; j++){
        n = (257-w[j])*(257-h[j]);
        err = cub::DeviceReduce::ArgMin(NULL, bytes, s_d, smin_d, n);
        if(err != cudaSuccess){
            printf("一時メモリの容量を取得できません: %s\n", cudaGetErrorString(err));
            return 1;
        }
        if(bytes > *temp_bytes){
            *temp_bytes = bytes;
        }
        err = cub::DeviceReduce::ArgMax(NULL, bytes, c_d, cmax_d, n);
        if(err != cudaSuccess){
            printf("一時メモリの容量を取得できません: %s\n", cudaGetErrorString(err));
            return 1;
        }
        if(bytes > *temp_bytes){
            *temp_bytes = bytes;
        }
    }
    if(cudaMalloc(temp_d, *temp_bytes) != cudaSuccess){
        printf("GPUメモリを確保できません\n");
        return 1;
    }
    return 0;
}

//テンプレートマッチングの実行と計測
int run_matching(unsigned char *f, unsigned char *t, unsigned char *r,
        unsigned char *f_d, unsigned char *t_d, int *s_d, double *c_d,
        cub::KeyValuePair<int, int> *smin_d, cub::KeyValuePair<int, double> *cmax_d,
        void *temp_d, size_t temp_bytes, int *w, int *h,
        cudaEvent_t start, cudaEvent_t stop, int block_size)
{
    cub::KeyValuePair<int, int> smin;
    cub::KeyValuePair<int, double> cmax;
    char in_name[2][32] = {"lenna_uchar_256-256.raw", "noisy.raw"};
    char t_name[4][32] = {"eye.raw", "nose.raw", "mouth.raw", "background.raw"};
    char out_name[2][4][32] = {
        {"gpu_ssd_result.raw", "gpu_sad_result.raw", "gpu_ncc_result.raw", "gpu_zncc_result.raw"},
        {"gpu_noisy_ssd_result.raw", "gpu_noisy_sad_result.raw", "gpu_noisy_ncc_result.raw", "gpu_noisy_zncc_result.raw"}
    };
    char k_name[2][16] = {"original", "noisy"};
    char m_name[4][8] = {"SSD", "SAD", "NCC", "ZNCC"};
    int i, j, k, m, n, x, y;
    cudaError_t err;
    float time_ms;
    double gpu_time;

    //k=0:雑音なし、k=1:雑音あり
    for(k = 0; k < 2; k++){
        if(read_raw(in_name[k], f, 256*256) != 0){
            return 1;
        }
        err = cudaMemcpy(f_d, f, 256*256, cudaMemcpyHostToDevice);
        if(err != cudaSuccess){
            printf("データを転送できません: %s\n", cudaGetErrorString(err));
            return 1;
        }

        //m=0:SSD、m=1:SAD、m=2:NCC、m=3:ZNCC
        for(m = 0; m < 4; m++){
            for(i = 0; i < 256*256; i++){
                r[i] = f[i];
            }

            gpu_time = 0;

            for(j = 0; j < 4; j++){
                if(read_raw(t_name[j], t, w[j]*h[j]) != 0){
                    return 1;
                }
                err = cudaMemcpy(t_d, t, w[j]*h[j], cudaMemcpyHostToDevice);
                if(err != cudaSuccess){
                    printf("データを転送できません: %s\n", cudaGetErrorString(err));
                    return 1;
                }

                //画像サイズ256×256をblock_sizeで割った数のブロックを用意(総スレッド数65,536)
                dim3 block(block_size, block_size);
                dim3 grid(
                    256/block_size,
                    256/block_size
                );
                n = (257-w[j])*(257-h[j]);

                cudaEventRecord(start, 0);

                if(m == 0){
                    template_matching_ssd<<<grid, block>>>(f_d, t_d, w[j], h[j], s_d);
                }
                else if(m == 1){
                    template_matching_sad<<<grid, block>>>(f_d, t_d, w[j], h[j], s_d);
                }
                else if(m == 2){
                    template_matching_ncc<<<grid, block>>>(f_d, t_d, w[j], h[j], c_d);
                }
                else{
                    template_matching_zncc<<<grid, block>>>(f_d, t_d, w[j], h[j], c_d);
                }
                err = cudaGetLastError();
                if(err != cudaSuccess){
                    printf("カーネルを実行できません: %s\n", cudaGetErrorString(err));
                    return 1;
                }

                //同じ値の場合はCUBが添字の小さい方(左上から最初の位置)を選ぶ
                if(m < 2){
                    err = cub::DeviceReduce::ArgMin(temp_d, temp_bytes, s_d, smin_d, n);
                }
                else{
                    err = cub::DeviceReduce::ArgMax(temp_d, temp_bytes, c_d, cmax_d, n);
                }
                if(err != cudaSuccess){
                    printf("最適座標を探索できません: %s\n", cudaGetErrorString(err));
                    return 1;
                }

                cudaEventRecord(stop, 0);
                err = cudaDeviceSynchronize();
                if(err != cudaSuccess){
                    printf("カーネルの実行に失敗しました: %s\n", cudaGetErrorString(err));
                    return 1;
                }
                cudaEventSynchronize(stop);
                cudaEventElapsedTime(&time_ms, start, stop);
                gpu_time += time_ms / 1000.0;

                if(m < 2){
                    err = cudaMemcpy(&smin, smin_d, sizeof(cub::KeyValuePair<int, int>), cudaMemcpyDeviceToHost);
                    i = smin.key;
                }
                else{
                    err = cudaMemcpy(&cmax, cmax_d, sizeof(cub::KeyValuePair<int, double>), cudaMemcpyDeviceToHost);
                    i = cmax.key;
                }
                if(err != cudaSuccess){
                    printf("データを転送できません: %s\n", cudaGetErrorString(err));
                    return 1;
                }
                x = i % (257-w[j]);
                y = i / (257-w[j]);
                draw_rectangle(r, x, y, w[j], h[j]);
            }

            if(k == 1 && m == 0){
                printf("\n");
            }
            printf("%s (%s): %f s\n", m_name[m], k_name[k], gpu_time);

            if(write_raw(out_name[k][m], r, 256*256) != 0){
                return 1;
            }
        }
    }

    return 0;
}

int main(int argc, char *argv[])
{
    unsigned char *f;
    unsigned char *t;
    unsigned char *r;
    unsigned char *f_d = 0;
    unsigned char *t_d = 0;
    int *s_d = 0;
    double *c_d = 0;
    cub::KeyValuePair<int, int> *smin_d = 0;
    cub::KeyValuePair<int, double> *cmax_d = 0;
    void *temp_d = 0;
    size_t temp_bytes;
    int w[4] = {27, 21, 35, 29};
    int h[4] = {24, 26, 18, 24};
    cudaEvent_t start = 0;
    cudaEvent_t stop = 0;
    int block_size = atoi(argv[1]);

    f =(unsigned char *)malloc(256*256);
    t = (unsigned char *)malloc(32*32);
    r = (unsigned char *)malloc(256*256);
    if(f == NULL || t == NULL || r == NULL){
        printf("メモリを確保できません\n");
        free(f);
        free(t);
        free(r);
        return 1;
    }

    if(cudaMalloc((void **)&f_d, 256*256) != cudaSuccess
        || cudaMalloc((void **)&t_d, 32*32) != cudaSuccess
        || cudaMalloc((void **)&s_d, 256*256*sizeof(int)) != cudaSuccess
        || cudaMalloc((void **)&c_d, 256*256*sizeof(double)) != cudaSuccess
        || cudaMalloc((void **)&smin_d, sizeof(cub::KeyValuePair<int, int>)) != cudaSuccess
        || cudaMalloc((void **)&cmax_d, sizeof(cub::KeyValuePair<int, double>)) != cudaSuccess){
        printf("GPUメモリを確保できません\n");
        free(f);
        free(t);
        free(r);
        cudaFree(f_d);
        cudaFree(t_d);
        cudaFree(s_d);
        cudaFree(c_d);
        cudaFree(smin_d);
        cudaFree(cmax_d);
        return 1;
    }

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    if(alloc_temp(s_d, c_d, smin_d, cmax_d, w, h, &temp_d, &temp_bytes) != 0
        || run_matching(f, t, r, f_d, t_d, s_d, c_d, smin_d, cmax_d, temp_d, temp_bytes,
            w, h, start, stop, block_size) != 0){
        free(f);
        free(t);
        free(r);
        cudaFree(f_d);
        cudaFree(t_d);
        cudaFree(s_d);
        cudaFree(c_d);
        cudaFree(smin_d);
        cudaFree(cmax_d);
        cudaFree(temp_d);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return 1;
    }

    free(f);
    free(t);
    free(r);
    cudaFree(f_d);
    cudaFree(t_d);
    cudaFree(s_d);
    cudaFree(c_d);
    cudaFree(smin_d);
    cudaFree(cmax_d);
    cudaFree(temp_d);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
