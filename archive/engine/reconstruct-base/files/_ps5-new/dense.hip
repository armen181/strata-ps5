// Standalone RDNA FP16 operand / FP32 result tiles. No engine integration yet.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <climits>
#include <random>
#include <stdexcept>
#include <vector>

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
static void ck(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void rb(rocblas_status e) {if(e!=rocblas_status_success)throw std::runtime_error("rocBLAS failed");}

template<bool Swizzle> __device__ __forceinline__ int bindex(int n) {return Swizzle?(n^(n>>5)):n;}
template<int BM,int BN,int BK,bool Dot,int RM=4,int RN=4,bool Swizzle=false>
__global__ __launch_bounds__(256) void dense_tile(const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w, float* __restrict__ y, int T,int N,int K,int ldy) {
    constexpr int TM=BM/RM,TN=BN/RN;
    static_assert(TM*TN==256);
    const int tid=threadIdx.x, mt=tid/TN*RM, nt=tid%TN*RN;
    const int t0=blockIdx.y*BM, n0=blockIdx.x*BN;
    float acc[RM][RN]={};
    if constexpr (Dot) {
        __shared__ uint32_t sx[BK/2][BM+1],sw[BK/2][BN+1];
        for(int k0=0;k0<K;k0+=BK) {
            for(int p=tid;p<BM*(BK/2);p+=256) {
                const int t=p/(BK/2),kp=p%(BK/2);
                sx[kp][t]=t0+t<T?reinterpret_cast<const uint32_t*>(x+(t0+t)*K+k0)[kp]:0;
            }
            for(int p=tid;p<BN*(BK/2);p+=256) {
                const int n=p/(BK/2),kp=p%(BK/2);
                sw[kp][bindex<Swizzle>(n)]=n0+n<N?reinterpret_cast<const uint32_t*>(w+(n0+n)*K+k0)[kp]:0;
            }
            __syncthreads();
            #pragma unroll
            for(int p=0;p<BK/2;++p) {
                HalfPair a[RM],b[RN];
                #pragma unroll
                for(int i=0;i<RM;++i) a[i]=__builtin_bit_cast(HalfPair,sx[p][mt+i]);
                #pragma unroll
                for(int j=0;j<RN;++j) b[j]=__builtin_bit_cast(HalfPair,sw[p][bindex<Swizzle>(nt+j)]);
                #pragma unroll
                for(int i=0;i<RM;++i) {
                    #pragma unroll
                    for(int j=0;j<RN;++j) {
                        #if defined(__HIP_DEVICE_COMPILE__)
                        // gfx1013 does not advertise dot10-insts to this compiler.
                        // Use supported FP32 FMAs on widened halves; never force ISA.
                        acc[i][j]=fmaf(float(a[i][0]),float(b[j][0]),acc[i][j]);
                        acc[i][j]=fmaf(float(a[i][1]),float(b[j][1]),acc[i][j]);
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
                float a[RM],b[RN];
                #pragma unroll
                for(int i=0;i<RM;++i) a[i]=sx[p][mt+i];
                #pragma unroll
                for(int j=0;j<RN;++j) b[j]=sw[p][nt+j];
                #pragma unroll
                for(int i=0;i<RM;++i) {
                    #pragma unroll
                    for(int j=0;j<RN;++j) acc[i][j]=fmaf(a[i],b[j],acc[i][j]);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int i=0;i<RM;++i) {
        #pragma unroll
        for(int j=0;j<RN;++j) if(t0+mt+i<T&&n0+nt+j<N) y[(t0+mt+i)*ldy+n0+nt+j]=acc[i][j];
    }
}

static void launch(int variant,const uint16_t*x,const uint16_t*w,float*y,int T,int N,int K,int ldy) {
    if(variant==0) dense_tile<64,64,32,true><<<dim3((N+63)/64,(T+63)/64),256>>>(x,w,y,T,N,K,ldy);
    if(variant==1) dense_tile<128,64,32,true,8,4><<<dim3((N+63)/64,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    if(variant==2) dense_tile<64,128,32,true,4,8><<<dim3((N+127)/128,(T+63)/64),256>>>(x,w,y,T,N,K,ldy);
    if(variant==3) dense_tile<128,128,32,true,8,8><<<dim3((N+127)/128,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    if(variant==4) dense_tile<128,64,64,true,8,4><<<dim3((N+63)/64,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    if(variant==5) dense_tile<64,128,64,true,4,8><<<dim3((N+127)/128,(T+63)/64),256>>>(x,w,y,T,N,K,ldy);
    if(variant==6) dense_tile<128,128,64,true,8,8><<<dim3((N+127)/128,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    if(variant==7) dense_tile<64,64,32,true,4,4,true><<<dim3((N+63)/64,(T+63)/64),256>>>(x,w,y,T,N,K,ldy);
    if(variant==8) dense_tile<64,128,32,true,4,8,true><<<dim3((N+127)/128,(T+63)/64),256>>>(x,w,y,T,N,K,ldy);
    if(variant==9) dense_tile<128,128,32,true,8,8,true><<<dim3((N+127)/128,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    if(variant==10) dense_tile<128,64,32,true,8,4,true><<<dim3((N+63)/64,(T+127)/128),256>>>(x,w,y,T,N,K,ldy);
    ck(hipGetLastError());
}

extern "C" bool strata_ps5_dense_f16(const uint16_t*x,const uint16_t*w,float*y,
    int64_t T,int64_t N,int64_t K,int64_t ldy,float beta,void*stream) {
    // First model experiment: only the measured large contiguous FP16 shapes.
    if(beta!=0.0f || T<256 || N<2048 || K<2048 || K%32 || ldy<N ||
       T>INT_MAX || N>INT_MAX || K>INT_MAX || ldy>INT_MAX) return false;
    dense_tile<128,64,32,true,8,4><<<dim3((N+63)/64,(T+127)/128),256,0,(hipStream_t)stream>>>(
        x,w,y,(int)T,(int)N,(int)K,(int)ldy);
    ck(hipGetLastError());return true;
}

#ifdef STRATA_PS5_DENSE_PROBE
int main() {
    setvbuf(stdout,nullptr,_IONBF,0);
    hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,0));
    std::printf("dense probe arch=%s; FP16 operands, FP32 result; synthetic only\n",prop.gcnArchName);
    rocblas_handle h;rb(rocblas_create_handle(&h));
    hipEvent_t start,end;ck(hipEventCreate(&start));ck(hipEventCreate(&end));
    std::mt19937 rng(1013256);int failures=0;
    for(auto s:std::vector<std::vector<int>>{{67,65,128,72},{512,10240,2560,10240},
         {512,6144,2560,6144},{512,2560,6144,2560},{2048,10240,2560,10240},
         {256,10240,2560,10240}}) {
        int T=s[0],N=s[1],K=s[2],ldy=s[3];
        std::vector<__half> x(T*K),w(N*K);
        for(auto&v:x)v=__float2half(float(int(rng()%2001)-1000)/4096.0f);
        for(auto&v:w)v=__float2half(float(int(rng()%2001)-1000)/4096.0f);
        std::vector<float> ref(T*ldy,1234.25f),got=ref;
        uint16_t *dx,*dw;float*dy;
        ck(hipMalloc(&dx,x.size()*2));ck(hipMalloc(&dw,w.size()*2));ck(hipMalloc(&dy,ref.size()*4));
        ck(hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice));
        ck(hipMemcpy(dw,w.data(),w.size()*2,hipMemcpyHostToDevice));
        ck(hipMemcpy(dy,ref.data(),ref.size()*4,hipMemcpyHostToDevice));
        float one=1.0f,zero=0.0f;
        auto base=[&]{rb(rocblas_gemm_ex(h,rocblas_operation_transpose,rocblas_operation_none,N,T,K,
            &one,dw,rocblas_datatype_f16_r,K,dx,rocblas_datatype_f16_r,K,&zero,
            dy,rocblas_datatype_f32_r,ldy,dy,rocblas_datatype_f32_r,ldy,rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard,0,0));};
        base();ck(hipDeviceSynchronize());ck(hipMemcpy(ref.data(),dy,ref.size()*4,hipMemcpyDeviceToHost));
        const int repeats=5;
        auto measure=[&](auto f){f();ck(hipEventRecord(start));for(int i=0;i<repeats;++i)f();
            ck(hipEventRecord(end));ck(hipEventSynchronize(end));float ms;ck(hipEventElapsedTime(&ms,start,end));return ms/repeats;};
        float baseline=measure(base);
        std::printf("shape T=%d N=%d K=%d ldy=%d rocblas=%.4fms\n",T,N,K,ldy,baseline);
        for(int v=0;v<11;++v) {
            auto f=[&]{launch(v,dx,dw,dy,T,N,K,ldy);};
            f();ck(hipDeviceSynchronize());ck(hipMemcpy(got.data(),dy,got.size()*4,hipMemcpyDeviceToHost));
            double ss=0,err=0,maxabs=0;bool okay=true;
            for(int t=0;t<T;++t)for(int n=0;n<ldy;++n) {
                const int p=t*ldy+n;
                if(n>=N) {if(got[p]!=1234.25f)okay=false;continue;}
                const double d=double(got[p])-ref[p];ss+=double(ref[p])*ref[p];err+=d*d;maxabs=std::max(maxabs,std::abs(d));
                if(!std::isfinite(got[p]))okay=false;
            }
            const double rel=std::sqrt(err/std::max(ss,1e-30));
            okay=okay&&rel<2e-5&&maxabs<0.001;
            // Independent sampled double reference, outside timing.
            for(int sample=0;sample<31;++sample) {
                int t=rng()%T,n=rng()%N;double expected=0;
                for(int k=0;k<K;++k)expected+=double(__half2float(x[t*K+k]))*__half2float(w[n*K+k]);
                if(std::abs(double(got[t*ldy+n])-expected)>0.001)okay=false;
            }
            float ms=measure(f);
            std::printf(" variant=%d ms=%.4f speedup=%.3f relL2=%.3g maxabs=%.3g %s\n",
                v,ms,baseline/ms,rel,maxabs,okay?"PASS":"FAIL");
            if(!okay)++failures;
        }
        ck(hipFree(dx));ck(hipFree(dw));ck(hipFree(dy));
    }
    ck(hipEventDestroy(start));ck(hipEventDestroy(end));rb(rocblas_destroy_handle(h));
    std::printf("dense probe failures=%d\n",failures);return failures?1:0;
}
#endif
