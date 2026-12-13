/* Independent parity-state dynamic program and sanitizer smoke test. */
#include <stdio.h>
#include "fit.c"

static double minimum(const float x[8], int scalar) {
    double best=INFINITY;
    for(int c=0;c<2;c++) {
        double d[2]={0,INFINITY};
        for(int i=0;i<8;i++) {
            double next[2]={INFINITY,INFINITY};
            for(int j=0;j<8;j++) {
                double err=x[i]-(scalar?2*j-7:4*j+2*c-15);
                for(int p=0;p<2;p++) {
                    double cost=d[p]+err*err;
                    int t=p^(j&1);
                    if(cost<next[t]) next[t]=cost;
                }
            }
            memcpy(d,next,sizeof d);
        }
        if(d[0]<best) best=d[0];
        if(scalar && d[1]<best) best=d[1];
    }
    return best;
}

static uint32_t state=97;
static float draw(void) {
    state=1664525*state+1013904223;
    return (int)(state>>24)*.25f-32;
}

int main(void) {
    static float w[16*1536], h[1536*1536], yt[16*1536], f[1536*1536],
                 scales[16*24], gram[16*24*24];
    static int8_t out[16*1536];
    for(int scalar=0;scalar<2;scalar++) {
        for(int t=0;t<16384;t++) {
            float x[8];
            int8_t y[8];
            int parity=0;
            double loss=0;
            for(int j=0;j<8;j++) x[j]=draw();
            quant8(x,1,scalar,y);
            for(int j=0;j<8;j++) {
                if(!(y[j]&1) || abs(y[j])>(scalar?7:15)) return 1;
                if(!scalar && (y[j]-y[0])%4) return 2;
                parity^=(y[j]+15)/4;
                loss+=(x[j]-y[j])*(x[j]-y[j]);
            }
            if(!scalar && (parity&1)) return 3;
            if(loss!=minimum(x,scalar)) return 4;
        }
        for(int j=0;j<16*1536;j++) w[j]=draw();
        for(int j=0;j<16*24;j++) scales[j]=1;
        for(int j=0;j<1536;j++) h[j*1537]=1;
        if(!encode(16,1536,64,scalar,w,scales,f,out,NULL)) return 5;
        if(!encode(16,1536,64,scalar,w,scales,f,out,h)) return 6;
        for(int j=0;j<1536;j++) for(int i=0;i<16;i++) yt[j*16+i]=out[i*1536+j];
        normal(16,1536,64,h,yt,gram);
        for(int i=0;i<16;i++) for(int a=0;a<24;a++) for(int b=0;b<24;b++) {
            float expected=0;
            if(a==b) for(int j=64*a;j<64*a+64;j++) expected+=yt[j*16+i]*yt[j*16+i];
            if(gram[(a*24+b)*16+i]!=expected) return 7;
        }
    }
    puts("32768 exact nearest distances, two feedback paths and normal matrices passed");
    return 0;
}
