//template-matching.cuのカーネルを利用するため、mainの名前を変えてインクルード
#define main template_matching_main
#include "template-matching.cu"
#undef main

int main(void)
{
    void *func[4] = {
        (void *)template_matching_ssd,
        (void *)template_matching_sad,
        (void *)template_matching_ncc,
        (void *)template_matching_zncc
    };
    char m_name[4][8] = {"SSD", "SAD", "NCC", "ZNCC"};
    int size[6] = {1, 2, 4, 8, 16, 32};
    int device, m, i;
    int block_size, grid_size, blocks, threads_per_block;
    int warps_per_block, active_blocks_per_sm, active_warps_per_sm, max_warps_per_sm;
    cudaDeviceProp prop;
    cudaFuncAttributes attr;
    cudaError_t err;

    err = cudaGetDevice(&device);
    if(err != cudaSuccess){
        printf("デバイスを取得できません: %s\n", cudaGetErrorString(err));
        return 1;
    }
    err = cudaGetDeviceProperties(&prop, device);
    if(err != cudaSuccess){
        printf("デバイス情報を取得できません: %s\n", cudaGetErrorString(err));
        return 1;
    }
    max_warps_per_sm = prop.maxThreadsPerMultiProcessor/prop.warpSize;

    printf("GPU名: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("SM数: %d\n", prop.multiProcessorCount);
    printf("Warpサイズ: %d\n", prop.warpSize);
    printf("SM当たりの最大スレッド数: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("SM当たりのレジスタ数: %d\n", prop.regsPerMultiprocessor);
    printf("SM当たりの共有メモリ容量: %zu bytes\n", prop.sharedMemPerMultiprocessor);
    printf("\n");

    printf("%-6s %7s %9s %7s %8s %5s %10s %6s %11s %10s %10s\n",
        "method", "block", "grid", "blocks", "threads", "regs", "smem(byte)",
        "warps", "act_blk/SM", "act_wrp/SM", "occupancy");
    for(m = 0; m < 4; m++){
        err = cudaFuncGetAttributes(&attr, func[m]);
        if(err != cudaSuccess){
            printf("カーネル情報を取得できません: %s\n", cudaGetErrorString(err));
            return 1;
        }
        for(i = 0; i < 6; i++){
            block_size = size[i];
            grid_size = 256/block_size;
            blocks = grid_size*grid_size;
            threads_per_block = block_size*block_size;
            warps_per_block = (threads_per_block + prop.warpSize - 1)/prop.warpSize;

            err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm, func[m], threads_per_block, 0);
            if(err != cudaSuccess){
                printf("最大常駐ブロック数を取得できません: %s\n", cudaGetErrorString(err));
                return 1;
            }
            active_warps_per_sm = active_blocks_per_sm*warps_per_block;

            printf("%-6s %3dx%-3d %4dx%-4d %7d %8d %5d %10zu %6d %11d %10d %9.2f%%\n",
                m_name[m], block_size, block_size, grid_size, grid_size, blocks,
                threads_per_block, attr.numRegs, attr.sharedSizeBytes, warps_per_block,
                active_blocks_per_sm, active_warps_per_sm,
                100.0*active_warps_per_sm/max_warps_per_sm);
        }
        printf("\n");
    }

    return 0;
}
