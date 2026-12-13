// Parallel validation oracle. Each thread handles a disjoint set of complete
// windows, using a single-threaded BLAS. No vocabulary truncation.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>
typedef void (*gemm)(int,int,int,int64_t,int64_t,int64_t,float,const float*,int64_t,
                     const float*,int64_t,float,float*,int64_t);
static gemm mm;
enum {D=576, V=49152,T=128,B=4,M=B*T,F=1536,K=192};
typedef struct {
    float u[M*D], q[M*D], k[M*K], v[M*K], z[T*T], g[M*F], a[M*F];
} scratch;
static scratch *pool;
static _Thread_local int worker;
void bind_worker(int i) {worker=i;}

int setup(gemm mul,int workers){
    if(workers<1 || workers>8 || pool) return 0;
    omp_set_num_threads(workers);
    mm=mul;
    pool=calloc((size_t)workers,sizeof(*pool));
    return pool!=NULL;
}

static void rms(int n,const float *x,const float *w,float *u) {
    for(int i=0;i<n;i++,x+=D,u+=D){
        double s=0;
        #pragma omp simd reduction(+:s)
        for(int j=0;j<D;j++) s+=x[j]*x[j];
        float r=1.f/sqrtf((float)(s/D)+1.e-5f);
        for(int j=0;j<D;j++) u[j]=x[j]*r*w[j];
    }
}
static void rope(float *x,int h,const float *cs) {
    for(int i=0;i<M;i++){
        const float *p=cs+(i%T)*64;
        for(int a=0;a<h;a++,x+=64){
            for(int j=0;j<32;j++){
                float u=x[j],v=x[j+32];
                x[j]=u*p[j]-v*p[j+32];
                x[j+32]=v*p[j]+u*p[j+32];
            }
        }
    }
}
static void attention(scratch *s,const float *cs) {
    rope(s->q,9,cs);
    rope(s->k,3,cs);
    for(int b=0;b<B;b++) for(int h=0;h<9;h++){
        int a=b*T*D+h*64, r=b*T*K+(h/3)*64;
        mm(101,111,112,T,T,64,0.125f,s->q+a,D,s->k+r,K,0,s->z,T);
        for(int i=0;i<T;i++){
            float *p=s->z+i*T;
            float top=-INFINITY;
            #pragma omp simd reduction(max:top)
            for(int j=0;j<=i;j++) top=fmaxf(p[j],top);
            float den=0;
            #pragma omp simd reduction(+:den)
            for(int j=0;j<=i;j++){
                p[j]=expf(p[j]-top);
                den+=p[j];
            }
            for(int j=0;j<=i;j++) p[j]/=den;
            for(int j=i+1;j<T;j++) p[j]=0;
        }
        mm(101,111,111,T,64,T,1,s->z,T,s->v+r,K,0,s->u+a,D);
    }
}

void block(float *states,const float *cs,const float *n1,const float *n2,
           const float *q,const float *k,const float *v,const float *o,
           const float *g,const float *a,const float *d){
    for(int b=0;b<32/B;b++) {
        scratch *s=pool+worker;
        float *x=states+b*M*D;
        rms(M,x,n1,s->u);
        mm(101,111,112,M,D,D,1,s->u,D,q,D,0,s->q,D);
        mm(101,111,112,M,K,D,1,s->u,D,k,D,0,s->k,K);
        mm(101,111,112,M,K,D,1,s->u,D,v,D,0,s->v,K);
        attention(s,cs);
        mm(101,111,112,M,D,D,1,s->u,D,o,D,1,x,D);
        rms(M,x,n2,s->u);
        mm(101,111,112,M,F,D,1,s->u,D,g,D,0,s->g,F);
        mm(101,111,112,M,F,D,1,s->u,D,a,D,0,s->a,F);
        #pragma omp simd
        for(int i=0;i<M*F;i++) s->g[i]=(s->g[i]/(1.f+expf(-s->g[i])))*s->a[i];
        mm(101,111,112,M,D,F,1,s->g,F,d,F,1,x,D);
    }
}

void losses(const float *states,const float *emb,const float *wg,const uint32_t *ids,double *loss) {
    for(int b=0;b<32/B;b++) {
        scratch *s=pool+worker;
        rms(M,states+b*M*D,wg,s->u);
        double den[M]={0},target[M]={0};
        for(int off=0;off<V;off+=1536){
            mm(101,111,112,M,1536,D,1,s->u,D,emb+off*D,D,0,s->g,1536);
            for(int i=0;i<M;i++) if(i%T<T-1) {
                int j=(int)ids[b*M+i+1]-off;
                float *p=s->g+i*1536;
                if(j>=0 && j<1536) target[i]=p[j];
                double total=0;
                #pragma omp simd reduction(+:total)
                for(int t=0;t<1536;t++) total+=expf(p[t]);
                den[i]+=total;
            }
        }
        for(int i=0;i<M;i++) if(i%T<T-1)
            loss[(b*M+i)/T*(T-1)+i%T]=log(den[i])-target[i];
    }
}
