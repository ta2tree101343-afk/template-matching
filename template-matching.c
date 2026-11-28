#include<stdio.h>
#include<stdlib.h>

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

int main(void)
{
    unsigned char *f = malloc(256*256);
    unsigned char *t = malloc(32*32);

    if(f == NULL || t == NULL){
        printf("メモリを確保できません\n");
        free(f);
        free(t);
        return 1;
    }

    if(read_raw("lenna_uchar_256-256.raw", f) != 0){
        free(f);
        free(t);
        return 1;
    }

    printf("読み込み成功: lenna_uchar_256-256.raw\n");
    printf("画像サイズ: 256 x 256\n");
    printf("読み込みバイト数: %d バイト\n", 256*256);
    printf("左上画素値: %d\n", f[0]);

    //目
    extract_template(f, t, 121, 120, 27, 24);
    if(write_raw("eye.raw", t, 27*24) != 0){
        free(f);
        free(t);
        return 1;
    }
    printf("テンプレート保存: eye.raw (%d バイト)\n", 27*24);

    //鼻
    extract_template(f, t, 141, 139, 21, 26);
    if(write_raw("nose.raw", t, 21*26) != 0){
        free(f);
        free(t);
        return 1;
    }
    printf("テンプレート保存: nose.raw (%d バイト)\n", 21*26);

    //口
    extract_template(f, t, 129, 169, 35, 18);
    if(write_raw("mouth.raw", t, 35*18) != 0){
        free(f);
        free(t);
        return 1;
    }
    printf("テンプレート保存: mouth.raw (%d バイト)\n", 35*18);

    //背景
    extract_template(f, t, 36, 0, 29, 24);
    if(write_raw("background.raw", t, 29*24) != 0){
        free(f);
        free(t);
        return 1;
    }
    printf("テンプレート保存: background.raw (%d バイト)\n", 29*24);

    free(f);
    free(t);

    return 0;
}
