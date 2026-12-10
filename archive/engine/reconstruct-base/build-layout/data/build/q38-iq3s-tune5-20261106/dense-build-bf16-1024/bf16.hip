// Standalone RDNA FP16 operand / FP32 result tiles. No engine integration yet.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <climits>
#include <random>
#include <stdexcept>
#include <vector>

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
static void ck(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void rb(rocblas_status e) {if(e!=rocblas_status_success)throw std::runtime_error("rocBLAS failed");}

template<int BM,int BN,int BK,bool Dot,bool Bf16=false>
__global__ __launch_bounds__((BM/4)*(BN/4)) void dense_bf16_tile(const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w, float* __restrict__ y, int T,int N,int K,int ldy) {
    constexpr int TM=BM/4,TN=BN/4;
    constexpr int Threads=TM*TN;
    static_assert(Threads<=256);
    const int tid=threadIdx.x, mt=tid/TN*4, nt=tid%TN*4;
    const int t0=blockIdx.y*BM, n0=blockIdx.x*BN;
    float acc[4][4]={};
    if constexpr (Dot) {
        __shared__ uint32_t sx[BK/2][BM+1],sw[BK/2][BN+1];
        for(int k0=0;k0<K;k0+=BK) {
            for(int p=tid;p<BM*(BK/2);p+=Threads) {
                const int t=p/(BK/2),kp=p%(BK/2);
                sx[kp][t]=t0+t<T?reinterpret_cast<const uint32_t*>(x+(t0+t)*K+k0)[kp]:0;
            }
            for(int p=tid;p<BN*(BK/2);p+=Threads) {
                const int n=p/(BK/2),kp=p%(BK/2);
                sw[kp][n]=n0+n<N?reinterpret_cast<const uint32_t*>(w+(n0+n)*K+k0)[kp]:0;
            }
            __syncthreads();
            #pragma unroll
            for(int p=0;p<BK/2;++p) {
                float al[4],ah[4],bl[4],bh[4];
                #pragma unroll
                for(int i=0;i<4;++i) {
                    uint32_t a=sx[p][mt+i],b=sw[p][nt+i];
                    if constexpr(Bf16) {
                        al[i]=__uint_as_float(a<<16); ah[i]=__uint_as_float(a&0xffff0000u);
                        bl[i]=__uint_as_float(b<<16); bh[i]=__uint_as_float(b&0xffff0000u);
                    } else {
                        HalfPair av=__builtin_bit_cast(HalfPair,a),bv=__builtin_bit_cast(HalfPair,b);
                        al[i]=float(av[0]);ah[i]=float(av[1]);bl[i]=float(bv[0]);bh[i]=float(bv[1]);
                    }
                }
                #pragma unroll
                for(int i=0;i<4;++i) {
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        #if defined(__HIP_DEVICE_COMPILE__)
                        // gfx1013 does not advertise dot10-insts to this compiler.
                        // Use supported FP32 FMAs on widened halves; never force ISA.
                        acc[i][j]=fmaf(al[i],bl[j],acc[i][j]);
                        acc[i][j]=fmaf(ah[i],bh[j],acc[i][j]);
                        #endif
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ float sx[BK][BM+1],sw[BK][BN+1];
        for(int k0=0;k0<K;k0+=BK) {
            for(int p=tid;p<BM*BK;p+=256) {
                const int t=p/BK,k=p%BK;
                sx[k][t]=t0+t<T?__half2float(reinterpret_cast<const __half*>(x)[(t0+t)*K+k0+k]):0;
            }
            for(int p=tid;p<BN*BK;p+=256) {
                const int n=p/BK,k=p%BK;
                sw[k][n]=n0+n<N?__half2float(reinterpret_cast<const __half*>(w)[(n0+n)*K+k0+k]):0;
            }
            __syncthreads();
            #pragma unroll
            for(int p=0;p<BK;++p) {
                float a[4],b[4];
                #pragma unroll
                for(int i=0;i<4;++i) {a[i]=sx[p][mt+i];b[i]=sw[p][nt+i];}
                #pragma unroll
                for(int i=0;i<4;++i) {
                    #pragma unroll
                    for(int j=0;j<4;++j) acc[i][j]=fmaf(a[i],b[j],acc[i][j]);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
        #pragma unroll
        for(int j=0;j<4;++j) if(t0+mt+i<T&&n0+nt+j<N) y[(t0+mt+i)*ldy+n0+nt+j]=acc[i][j];
    }
}

extern "C" bool strata_ps5_dense_bf16(const uint16_t*x,const uint16_t*w,float*y,
    int64_t T,int64_t N,int64_t K,int64_t ldy,float beta,void*stream) {
    if(beta!=0.0f||(T!=512&&T!=1024)||ldy<N||ldy>INT_MAX)return false;
    if(N==320&&K==10240) {
        if(T==1024) dense_bf16_tile<64,64,32,true,true><<<dim3((N+63)/64,(T+63)/64),256,0,(hipStream_t)stream>>>(x,w,y,T,N,K,ldy);
        else dense_bf16_tile<64,64,64,true,true><<<dim3((N+63)/64,(T+63)/64),256,0,(hipStream_t)stream>>>(x,w,y,T,N,K,ldy);
    } else if(N==10240&&K==320) {
        dense_bf16_tile<64,64,32,true,true><<<dim3((N+63)/64,(T+63)/64),256,0,(hipStream_t)stream>>>(x,w,y,T,N,K,ldy);
    } else return false;
    ck(hipGetLastError());return true;
}
