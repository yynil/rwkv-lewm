// Stateful x070, value rows by key columns. Input order r,w,k,v,a,b.
// One CTA per batch/head. No global scratch shared across calls.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
constexpr int N=64, K=4, NN=N*N;
constexpr float scale=-0.6065306597f;
struct Input {const bf *r,*w,*k,*v,*a,*b;};
struct Grad {bf *r,*w,*k,*v,*a,*b;};
__device__ __forceinline__ float sig(float x) {return 1.f/(1.f+expf(-x));}
__device__ __forceinline__ float update(float x,float d,float p,float b,float v,float k) {
    return fmaf(v,k,fmaf(p,b,x*d));
}
__device__ __forceinline__ int valid(const int *lens,int T) {
    return lens ? min(T,max(0,lens[blockIdx.y])) : T;
}
__global__ void forward(int T,Input u,const float *s0,const int *lens,
                         float *y,float *st,float *cp,float *aux) {
    const int i=threadIdx.x,h=blockIdx.x, H=gridDim.x, n=blockIdx.y;
    const int base=(n*H+h)*NN, L=valid(lens,T);
    __shared__ float r[N],d[N],k[N],a[N],b[N];
    float row[N];
    #pragma unroll
    for(int j=0;j<N;j++) row[j]=s0?s0[base+i*N+j]:0.f;
    for(int t=0;t<L;t++) {
        const int q=((n*T+t)*H+h)*N+i;
        __syncthreads();
        r[i]=float(u.r[q]); k[i]=float(u.k[q]); d[i]=expf(scale*sig(float(u.w[q])));
        a[i]=float(u.a[q]); b[i]=float(u.b[q]);
        const float v=float(u.v[q]);
        __syncthreads();
        float p=0.f;
        #pragma unroll
        for(int j=0;j<N;j++) p=fmaf(row[j],a[j],p);
        if(aux) aux[q]=p;
        float z=0.f;
        #pragma unroll
        for(int j=0;j<N;j++) {
            row[j]=update(row[j],d[j],p,b[j],v,k[j]);
            z=fmaf(row[j],r[j],z);
        }
        y[q]=z;
        if(cp && (t+1)%K==0 && t+1<L) {
            float *dst=cp+((t/K)*(int(gridDim.y)*H)+n*H+h)*NN;
            #pragma unroll
            for(int j=0;j<N;j++) dst[i*N+j]=row[j];
        }
    }
    for(int t=L;t<T;t++) y[((n*T+t)*H+h)*N+i]=0.f;
    #pragma unroll
    for(int j=0;j<N;j++) st[base+i*N+j]=row[j];
}

// Recompute up to K-1 prefix transitions from an exact FP32 checkpoint.
// No division by decays or inversion of a potentially singular rank-one update.
// Thread j owns a key column. Transpose through padded shared memory for dv and dp.
__global__ void backward(int T,Input u,const float *s0,const int *lens,
    const float *dy,const float *dst,const float *cp,const float *aux,Grad out,float *ds0) {
    const int j=threadIdx.x,h=blockIdx.x,H=gridDim.x,n=blockIdx.y;
    const int base=(n*H+h)*NN,L=valid(lens,T);
    __shared__ float GT[N][N+1],v[K][N],p[K][N],gy[N],dp[N],b[N],k[N];
    float g[N];
    #pragma unroll
    for(int i=0;i<N;i++) g[i]=dst?dst[base+i*N+j]:0.f;
    for(int t=L;t<T;t++) {
        int q=((n*T+t)*H+h)*N+j;
        out.r[q]=out.w[q]=out.k[q]=out.v[q]=out.a[q]=out.b[q]=__float2bfloat16(0.f);
    }
    for(int start=((L-1)/K)*K;L>0 && start>=0;start-=K) {
        const int Q=((n*T+start)*H+h)*N+j;
        const int size=min(K,L-start);
        // The load below already adds base for this sample and head.
        const float *initial=start?cp+(start/K-1)*int(gridDim.y)*H*NN:s0;
        __syncthreads();
        for(int l=0;l<size;l++){
            int q=Q+l*H*N;
            v[l][j]=float(u.v[q]);p[l][j]=aux[q];
        }
        for(int t=size-1;t>=0;t--) {
            const int q=Q+t*H*N;
            __syncthreads();
            const float rr=float(u.r[q]),ss=sig(float(u.w[q])),d=expf(scale*ss);
            const float aa=float(u.a[q]),bb=float(u.b[q]),kk=float(u.k[q]);
            k[j]=kk; b[j]=bb; gy[j]=dy?dy[q]:0.f;
            __syncthreads();
            float col[N];
            #pragma unroll
            for(int i=0;i<N;i++) col[i]=initial?initial[base+i*N+j]:0.f;
            for(int l=0;l<t;l++) {
                const int w=Q+l*H*N;
                float dl=expf(scale*sig(float(u.w[w]))),bl=float(u.b[w]),kl=float(u.k[w]);
                #pragma unroll
                for(int i=0;i<N;i++) col[i]=update(col[i],dl,p[l][i],bl,v[l][i],kl);
            }
            float dr=0.f,dd=0.f,dk=0.f,db=0.f;
            #pragma unroll
            for(int i=0;i<N;i++) {
                float cur=update(col[i],d,p[t][i],bb,v[t][i],kk);
                dr=fmaf(cur,gy[i],dr);
                g[i]=fmaf(gy[i],rr,g[i]);
                GT[i][j]=g[i];
                dd=fmaf(g[i],col[i],dd);
                dk=fmaf(g[i],v[t][i],dk);
                db=fmaf(g[i],p[t][i],db);
            }
            out.r[q]=__float2bfloat16(dr);
            out.w[q]=__float2bfloat16(dd*d*scale*ss*(1.f-ss));
            out.k[q]=__float2bfloat16(dk);
            out.b[q]=__float2bfloat16(db);
            __syncthreads();
            float dv=0.f,dproj=0.f;
            #pragma unroll
            for(int i=0;i<N;i++) {
                dv=fmaf(GT[j][i],k[i],dv);
                dproj=fmaf(GT[j][i],b[i],dproj);
            }
            dp[j]=dproj;
            out.v[q]=__float2bfloat16(dv);
            __syncthreads();
            float da=0.f;
            #pragma unroll
            for(int i=0;i<N;i++) {
                da=fmaf(col[i],dp[i],da);
                g[i]=fmaf(dp[i],aa,g[i]*d);
            }
            out.a[q]=__float2bfloat16(da);
        }
    }
    if(ds0) {
        #pragma unroll
        for(int i=0;i<N;i++) ds0[base+i*N+j]=g[i];
    }
}
extern "C" int x070_fwd(int B,int T,int H,cudaStream_t stream,Input x,const float *s,
                       const int* lens,float *y,float *st,float *cp,float *aux) {
    forward<<<dim3(H,B),N,0,stream>>>(T,x,s,lens,y,st,cp,aux);
    return cudaGetLastError();
}
extern "C" int x070_bwd(int B,int T,int H,cudaStream_t stream,Input x,const float* s,
                       const int* lens,const float *dy,const float *dst,const float* cp,
                       const float *aux,Grad out,float *ds0) {
    backward<<<dim3(H,B),N,0,stream>>>(T,x,s,lens,dy,dst,cp,aux,out,ds0);
    return cudaGetLastError();
}
