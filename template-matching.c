#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<time.h>

//画像読み込み
int read_raw(char *name, unsigned char *f)
{
    FILE *fp = fopen(name, "rb");
    if(fp == NULL){
        printf("%sが開けません\n", name);
        return 1;
    }
    fread(f, 1, 256*256, fp);
    fclose(fp);
    return 0;
}

//テンプレート切り出し
void extract_template(unsigned char *f, unsigned char *t, int x, int y, int w, int h)
{
    int i, j;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            t[j*w + i] = f[(y+j)*256 + (x+i)];
        }
    }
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
void template_matching_ssd(unsigned char *f, unsigned char *t, int w, int h, int *min, int *min_x, int *min_y)
{
    int i, j, x, y, d, sum;
    for(y = 0; y <= 256-h; y++){
        for(x = 0; x <= 256-w; x++){
            sum = 0;
            for(j = 0; j < h; j++){
                for(i = 0; i < w; i++){
                    d = f[(y+j)*256 + (x+i)] - t[j*w + i];
                    sum += d*d;
                }
            }
            if((x == 0 && y == 0) || sum < *min){
                *min = sum;
                *min_x = x;
                *min_y = y;
            }
        }
    }
}

//SAD
void template_matching_sad(unsigned char *f, unsigned char *t, int w, int h, int *min, int *min_x, int *min_y)
{
    int i, j, x, y, d, sum;
    for(y = 0; y <= 256-h; y++){
        for(x = 0; x <= 256-w; x++){
            sum = 0;
            for(j = 0; j < h; j++){
                for(i = 0; i < w; i++){
                    d = f[(y+j)*256 + (x+i)] - t[j*w + i];
                    sum += abs(d);
                }
            }
            if((x == 0 && y == 0) || sum < *min){
                *min = sum;
                *min_x = x;
                *min_y = y;
            }
        }
    }
}

//NCC
void template_matching_ncc(unsigned char *f, unsigned char *t, int w, int h, double *max, int *max_x, int *max_y)
{
    int i, j, x, y;
    double sum_ft, sum_ff, sum_tt, ncc;
    for(y = 0; y <= 256-h; y++){
        for(x = 0; x <= 256-w; x++){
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
            if((x == 0 && y == 0) || ncc > *max){
                *max = ncc;
                *max_x = x;
                *max_y = y;
            }
        }
    }
}

//ZNCC
void template_matching_zncc(unsigned char *f, unsigned char *t, int w, int h, double *max, int *max_x, int *max_y)
{
    int i, j, x, y;
    double mean_f, mean_t, df, dt, sum_ft, sum_ff, sum_tt, zncc;

    mean_t = 0;
    for(j = 0; j < h; j++){
        for(i = 0; i < w; i++){
            mean_t += t[j*w + i];
        }
    }
    mean_t = mean_t / (w*h);

    for(y = 0; y <= 256-h; y++){
        for(x = 0; x <= 256-w; x++){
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
            if((x == 0 && y == 0) || zncc > *max){
                *max = zncc;
                *max_x = x;
                *max_y = y;
            }
        }
    }
}

//ガウス雑音
void add_gaussian_noise(unsigned char *f, unsigned char *n)
{
    int i, v;
    double r1, r2, r;

    for(i = 0; i < 256*256; i++){
        r1 = ((double)rand()+1) / ((double)RAND_MAX+1);
        r2 = ((double)rand()+1) / ((double)RAND_MAX+1);

        r = sqrt(-2*log(r1)) * cos(2*M_PI*r2);
        r = r*30 + 30;

        v = (int)round(f[i] + r);

        if(v < 0){
            v = 0;
        }
        if(v > 255){
            v = 255;
        }

        n[i] = v;
    }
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
    unsigned char *f = malloc(256*256);
    unsigned char *t = malloc(32*32);
    unsigned char *r = malloc(256*256);
    unsigned char *n = malloc(256*256);
    int i;
    int min, min_x, min_y;
    double max;
    int max_x, max_y;
    clock_t start, end;
    double cpu_time;

    if(f == NULL || t == NULL || r == NULL || n == NULL){
        printf("メモリを確保できません\n");
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    if(read_raw("lenna_uchar_256-256.raw", f) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = f[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    if(write_raw("eye.raw", t, 27*24) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }
    start = clock();
    template_matching_ssd(f, t, 27, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    if(write_raw("nose.raw", t, 21*26) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }
    start = clock();
    template_matching_ssd(f, t, 21, 26, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    if(write_raw("mouth.raw", t, 35*18) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }
    start = clock();
    template_matching_ssd(f, t, 35, 18, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    if(write_raw("background.raw", t, 29*24) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }
    start = clock();
    template_matching_ssd(f, t, 29, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 29, 24);

    printf("SSD (original): %f s\n", cpu_time);

    if(write_raw("ssd_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = f[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_sad(f, t, 27, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_sad(f, t, 21, 26, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_sad(f, t, 35, 18, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_sad(f, t, 29, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 29, 24);

    printf("SAD (original): %f s\n", cpu_time);

    if(write_raw("sad_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = f[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_ncc(f, t, 27, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_ncc(f, t, 21, 26, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_ncc(f, t, 35, 18, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_ncc(f, t, 29, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 29, 24);

    printf("NCC (original): %f s\n", cpu_time);

    if(write_raw("ncc_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = f[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_zncc(f, t, 27, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_zncc(f, t, 21, 26, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_zncc(f, t, 35, 18, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_zncc(f, t, 29, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 29, 24);

    printf("ZNCC (original): %f s\n", cpu_time);

    if(write_raw("zncc_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    srand(0);
    add_gaussian_noise(f, n);
    if(write_raw("noisy.raw", n, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = n[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_ssd(n, t, 27, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_ssd(n, t, 21, 26, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_ssd(n, t, 35, 18, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_ssd(n, t, 29, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 29, 24);

    printf("\nSSD (noisy): %f s\n", cpu_time);

    if(write_raw("noisy_ssd_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = n[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_sad(n, t, 27, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_sad(n, t, 21, 26, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_sad(n, t, 35, 18, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_sad(n, t, 29, 24, &min, &min_x, &min_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, min_x, min_y, 29, 24);

    printf("SAD (noisy): %f s\n", cpu_time);

    if(write_raw("noisy_sad_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = n[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_ncc(n, t, 27, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_ncc(n, t, 21, 26, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_ncc(n, t, 35, 18, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_ncc(n, t, 29, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 29, 24);

    printf("NCC (noisy): %f s\n", cpu_time);

    if(write_raw("noisy_ncc_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    for(i = 0; i < 256*256; i++){
        r[i] = n[i];
    }

    cpu_time = 0;

    //目
    extract_template(f, t, 121, 120, 27, 24);
    start = clock();
    template_matching_zncc(n, t, 27, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 27, 24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    start = clock();
    template_matching_zncc(n, t, 21, 26, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 21, 26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    start = clock();
    template_matching_zncc(n, t, 35, 18, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 35, 18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    start = clock();
    template_matching_zncc(n, t, 29, 24, &max, &max_x, &max_y);
    end = clock();
    cpu_time += (double)(end-start) / CLOCKS_PER_SEC;
    draw_rectangle(r, max_x, max_y, 29, 24);

    printf("ZNCC (noisy): %f s\n", cpu_time);

    if(write_raw("noisy_zncc_result.raw", r, 256*256) != 0){
        free(f);
        free(t);
        free(r);
        free(n);
        return 1;
    }

    free(f);
    free(t);
    free(r);
    free(n);

    return 0;
}
