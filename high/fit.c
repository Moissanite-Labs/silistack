// SPDX-License-Identifier: Apache-2.0
// Adapted block feedback and scale normal equations. New finite coset search.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline int clip(double x) {
    return (int)fmin(7., fmax(0., nearbyint(x)));
}

// Within one coset, repair odd parity with the cheapest admissible unit move.
// A larger odd move or additional even moves cannot improve the distance.
void quant8(const float *x, float scale, int scalar, int8_t *out) {
    if (scalar) {
        for (int i=0; i<8; ++i) out[i]=2*clip(.5*(x[i]/(double)scale + 7))-7;
        return;
    }
    double best=INFINITY;
    for (int c=0; c<2; ++c) {
        int8_t v[8];
        double loss=0, extra=INFINITY;
        int parity=0, flip=0, delta=0;
        for (int i=0; i<8; ++i) {
            double target=x[i]/(double)scale;
            int n=clip(.25*(target+15-2*c));
            parity ^= n&1;
            v[i]=4*n+2*c-15;
            double err=target-v[i];
            loss+=err*err;
            int step=(n==0 || (n!=7 && err>0))? 4:-4;
            double cost=16-2*step*err;
            if (cost<extra) {extra=cost; flip=i; delta=step;}
        }
        if (parity) {v[flip]+=delta; loss+=extra;}
        if (loss<best) {memcpy(out,v,8); best=loss;}
    }
}
// Strict block triangular feedback, optionally followed by a conditional
// coordinate sweep at fixed scales. Matrices are 16-row aligned by shape.
int encode(int m,int k,int g,int type,const float *w,const float *scales,
           const float *f,int8_t *y,const float *h) {
    if(m<=0 || k<=0 || g<=0 || m%16 || k%8 || k>1536 || g%8 || k%g || g!=64) return 0;
    int ok=1;
    #pragma omp parallel for schedule(static) reduction(&:ok)
    for(int r=0;r<m;r+=16) {
        _Alignas(64) float error[1536][16];
        if(h) for(int j=0;j<k;j++) for(int u=0;u<16;u++) {
            int p=(r+u)*k+j;
            error[j][u]=w[p]-scales[p/g]*y[p];
        }
        for(int j=k-8;j>=0;j-=8) {
            _Alignas(64) float shift[8][16]={0};
            if(f) {
                __m512 acc[8];
                for(int a=0;a<8;a++) acc[a]=_mm512_setzero_ps();
                for(int i=h?0:j+8;i<k;i++) {
                    __m512 residual=_mm512_load_ps(error[i]);
                    for(int a=0;a<8;a++) acc[a]=_mm512_fmadd_ps(residual,
                            _mm512_set1_ps(f[(j/8*k+i)*8+a]),acc[a]);
                }
                for(int a=0;a<8;a++) _mm512_store_ps(shift[a],acc[a]);
            }
            for(int u=0;u<16;u++) {
                int p=(r+u)*k+j;
                float x[8],scale=scales[p/g];
                for(int a=0;a<8;a++) x[a]=w[p+a]+shift[a][u];
                int8_t cand[8];
                quant8(x,scale,type,cand);
                if(h) {
                    if(!memcmp(y+p,cand,8)) continue;
                    double delta=0;
                    for(int a=0;a<8;a++) for(int b=0;b<8;b++) {
                        double d=scale*(y[p+a]-cand[a]);
                        delta+=d*h[(j+a)*k+j+b]*(2*x[b]-scale*(y[p+b]+cand[b]));
                    }
                    if(delta>=0) continue;
                }
                memcpy(y+p,cand,8);
                for(int a=0;a<8;a++) error[j+a][u]=w[p+a]-scale*cand[a];
            }
        }
    }
    return ok;
}

// Per-row Gram of the disjointly supported scale directions. Accumulate
// across sixteen rows in parallel. H is symmetric, one triangle suffices.
void normal(int m,int k,int g,const float *h,const float *yt,float *gram) {
    int n=k/g;
    #pragma omp parallel for schedule(static)
    for(int r=0;r<m;r+=16) {
        _Alignas(64) float y[1536][16];
        for(int i=0;i<k;i++) _mm512_store_ps(y[i],_mm512_loadu_ps(yt+i*m+r));
        for(int a=0;a<n;a++) for(int b=0;b<=a;b++) {
            __m512 total=_mm512_setzero_ps();
            for(int j=b*g;j<(b+1)*g;j+=8) {
                __m512 v[8];
                for(int z=0;z<8;z++) v[z]=_mm512_setzero_ps();
                for(int i=a*g;i<(a+1)*g;i++) {
                    __m512 u=_mm512_load_ps(y[i]);
                    for(int z=0;z<8;z++) v[z]=_mm512_fmadd_ps(u,_mm512_set1_ps(h[i*k+j+z]),v[z]);
                }
                for(int z=0;z<8;z++) total=_mm512_fmadd_ps(v[z],_mm512_load_ps(y[j+z]),total);
            }
            _mm512_storeu_ps(gram+(a*n+b)*m+r,total);
            _mm512_storeu_ps(gram+(b*n+a)*m+r,total);
        }
    }
}
