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

int main(void)
{
    unsigned char *f = malloc(256*256);

    if(f == NULL){
        printf("メモリを確保できません\n");
        return 1;
    }

    if(read_raw("lenna_uchar_256-256.raw", f) != 0){
        free(f);
        return 1;
    }

    printf("読み込み成功: lenna_uchar_256-256.raw\n");
    printf("画像サイズ: 256 x 256\n");
    printf("読み込みバイト数: %d バイト\n", 256*256);
    printf("左上画素値: %d\n", f[0]);

    free(f);

    return 0;
}
