#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<cuda_runtime.h>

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
    s[y*256 + x] = sum;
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
    s[y*256 + x] = sum;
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
    c[y*256 + x] = ncc;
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
    c[y*256 + x] = zncc;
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

int main(void)
{
    unsigned char *f = (unsigned char *)malloc(256*256);
    unsigned char *t = (unsigned char *)malloc(32*32);
    unsigned char *r = (unsigned char *)malloc(256*256);
    int *s = (int *)malloc(256*256*sizeof(int));
    double *c = (double *)malloc(256*256*sizeof(double));
    unsigned char *f_d = 0;
    unsigned char *t_d = 0;
    int *s_d = 0;
    double *c_d = 0;
    char in_name[2][32] = {"lenna_uchar_256-256.raw", "noisy.raw"};
    char t_name[4][32] = {"eye.raw", "nose.raw", "mouth.raw", "background.raw"};
    int w[4] = {27, 21, 35, 29};
    int h[4] = {24, 26, 18, 24};
    char out_name[2][4][32] = {
        {"gpu_ssd_result.raw", "gpu_sad_result.raw", "gpu_ncc_result.raw", "gpu_zncc_result.raw"},
        {"gpu_noisy_ssd_result.raw", "gpu_noisy_sad_result.raw", "gpu_noisy_ncc_result.raw", "gpu_noisy_zncc_result.raw"}
    };
    char k_name[2][16] = {"original", "noisy"};
    char m_name[4][8] = {"SSD", "SAD", "NCC", "ZNCC"};
    int i, j, k, m, x, y, ret;
    int min, min_x, min_y;
    double max;
    int max_x, max_y;
    cudaError_t err;
    cudaEvent_t start = 0;
    cudaEvent_t stop = 0;
    float time_ms;
    double gpu_time;

    if(f == NULL || t == NULL || r == NULL || s == NULL || c == NULL){
        printf("メモリを確保できません\n");
        free(f);
        free(t);
        free(r);
        free(s);
        free(c);
        return 1;
    }

    if(cudaMalloc((void **)&f_d, 256*256) != cudaSuccess
        || cudaMalloc((void **)&t_d, 32*32) != cudaSuccess
        || cudaMalloc((void **)&s_d, 256*256*sizeof(int)) != cudaSuccess
        || cudaMalloc((void **)&c_d, 256*256*sizeof(double)) != cudaSuccess){
        printf("GPUメモリを確保できません\n");
        free(f);
        free(t);
        free(r);
        free(s);
        free(c);
        cudaFree(f_d);
        cudaFree(t_d);
        cudaFree(s_d);
        cudaFree(c_d);
        return 1;
    }

    if(cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess){
        printf("イベントを作成できません\n");
        free(f);
        free(t);
        free(r);
        free(s);
        free(c);
        cudaFree(f_d);
        cudaFree(t_d);
        cudaFree(s_d);
        cudaFree(c_d);
        if(start != 0){
            cudaEventDestroy(start);
        }
        if(stop != 0){
            cudaEventDestroy(stop);
        }
        return 1;
    }

    ret = 0;

    //k=0:雑音なし、k=1:雑音あり
    for(k = 0; k < 2; k++){
        if(read_raw(in_name[k], f, 256*256) != 0){
            ret = 1;
            break;
        }
        err = cudaMemcpy(f_d, f, 256*256, cudaMemcpyHostToDevice);
        if(err != cudaSuccess){
            printf("データを転送できません: %s\n", cudaGetErrorString(err));
            ret = 1;
            break;
        }

        //m=0:SSD、m=1:SAD、m=2:NCC、m=3:ZNCC
        for(m = 0; m < 4; m++){
            for(i = 0; i < 256*256; i++){
                r[i] = f[i];
            }

            gpu_time = 0;

            for(j = 0; j < 4; j++){
                if(read_raw(t_name[j], t, w[j]*h[j]) != 0){
                    ret = 1;
                    break;
                }
                err = cudaMemcpy(t_d, t, w[j]*h[j], cudaMemcpyHostToDevice);
                if(err != cudaSuccess){
                    printf("データを転送できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }

                //探索位置の数(257-w, 257-h)を16で切り上げた数のブロックを用意
                dim3 block(16, 16);
                dim3 grid((257-w[j]+15)/16, (257-h[j]+15)/16);

                err = cudaEventRecord(start, 0);
                if(err != cudaSuccess){
                    printf("イベントを記録できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }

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
                err = cudaEventRecord(stop, 0);
                if(err != cudaSuccess){
                    printf("イベントを記録できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }
                err = cudaGetLastError();
                if(err != cudaSuccess){
                    printf("カーネルを実行できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }
                err = cudaDeviceSynchronize();
                if(err != cudaSuccess){
                    printf("カーネルの実行に失敗しました: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }
                err = cudaEventSynchronize(stop);
                if(err != cudaSuccess){
                    printf("イベントを同期できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }
                err = cudaEventElapsedTime(&time_ms, start, stop);
                if(err != cudaSuccess){
                    printf("処理時間を取得できません: %s\n", cudaGetErrorString(err));
                    ret = 1;
                    break;
                }
                gpu_time += time_ms / 1000.0;

                if(m < 2){
                    err = cudaMemcpy(s, s_d, 256*256*sizeof(int), cudaMemcpyDeviceToHost);
                    if(err != cudaSuccess){
                        printf("データを転送できません: %s\n", cudaGetErrorString(err));
                        ret = 1;
                        break;
                    }
                    for(y = 0; y <= 256-h[j]; y++){
                        for(x = 0; x <= 256-w[j]; x++){
                            if((x == 0 && y == 0) || s[y*256 + x] < min){
                                min = s[y*256 + x];
                                min_x = x;
                                min_y = y;
                            }
                        }
                    }
                    draw_rectangle(r, min_x, min_y, w[j], h[j]);
                }
                else{
                    err = cudaMemcpy(c, c_d, 256*256*sizeof(double), cudaMemcpyDeviceToHost);
                    if(err != cudaSuccess){
                        printf("データを転送できません: %s\n", cudaGetErrorString(err));
                        ret = 1;
                        break;
                    }
                    for(y = 0; y <= 256-h[j]; y++){
                        for(x = 0; x <= 256-w[j]; x++){
                            if((x == 0 && y == 0) || c[y*256 + x] > max){
                                max = c[y*256 + x];
                                max_x = x;
                                max_y = y;
                            }
                        }
                    }
                    draw_rectangle(r, max_x, max_y, w[j], h[j]);
                }
            }
            if(ret != 0){
                break;
            }

            if(k == 1 && m == 0){
                printf("\n");
            }
            printf("%s (%s): %f s\n", m_name[m], k_name[k], gpu_time);

            if(write_raw(out_name[k][m], r, 256*256) != 0){
                ret = 1;
                break;
            }
        }
        if(ret != 0){
            break;
        }
    }

    free(f);
    free(t);
    free(r);
    free(s);
    free(c);
    cudaFree(f_d);
    cudaFree(t_d);
    cudaFree(s_d);
    cudaFree(c_d);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ret;
}
