// SPDX-License-Identifier: Apache-2.0
// Modified standalone ASan/UBSan harness. All shifted rank/sign pairs
// and a deterministic subset of direct words, compared to scalar dots.
#include "decode.c"
#include <stdio.h>

static int8_t base[256][8];
static uint8_t ranks[256];
static uint8_t codes[D*M*3/8],scales[D*M/16];
static double actual[D];
static int8_t ticks[M];

static unsigned direct(unsigned id) {
    return (id * 0x301ce5u) & 0xffffffu;
}

static int exercise(int k,int tag) {
    Matrix w={.rows=D,.cols=k,.bits=tag,.data=codes,.scale=scales};
    Bound bound;
    if (!bind_kernel(&bound,&w)) return 0;
    int group=tag==HALF_ROW ? k/2 : 64;
    int groups=k/group;
    for (int r=0;r<D;++r) {
        for (int j=0;j<k;j+=8) {
            unsigned id=(r*k+j)/8;
            int stride=tag==E8_DIRECT ? 192 : 128;
            int offset=((r/16)*(k/32)+j/32)*stride+(r%16)*4+j/8%4;
            if (tag==E8_DIRECT) {
                unsigned word=direct(id);
                for (int d=0;d<3;++d) {
                    unsigned bits=0;
                    for (int i=0;i<8;++i) bits|=((word>>(3*i+d))&1u)<<i;
                    codes[offset+64*d]=(uint8_t)(d==2 ? ~bits : bits);
                }
            } else {
                uint8_t signs=id>>8;
                codes[offset]=(uint8_t)((signs&127)|(__builtin_parity(signs)<<7));
                codes[offset+64]=ranks[id&255];
            }
        }
        for (int j=0;j<groups;++j) {
            uint16_t scale=_cvtss_sh((1+((r+j)%32))*0x1p-3f,0);
            memcpy(scales+2*(((r/16)*groups+j)*16+r%16),&scale,2);
        }
    }
    for (int test=0;test<10;++test) {
        for (int j=0;j<k;++j)
            ticks[j]=(int8_t)(test<8 ? (j%8==test ? (j&8 ? -128 : 127) : 0)
                                     : test==8 ? (j*247)%256-128 : 0);
        int tile=k==D ? SHORT_TILE : LONG_TILE;
        for (int r=0;r<D;r+=tile) bound.apply(&w,ticks,actual+r,r,tile);
        for (int r=0;r<D;++r) {
            double sum=0;
            for (int j=0;j<k;++j) {
                unsigned id=(r*k+j)/8;
                int val;
                if (tag==E8_DIRECT) {
                    unsigned word=direct(id);
                    int c=(word>>21)&1;
                    int n=(word>>(3*(j%8)))&7;
                    if (j%8==7) n^=__builtin_parity(word&0x249249u);
                    val=4*n+2*c-15;
                } else {
                    uint8_t flags=id>>8;
                    int step=__builtin_parity(flags);
                    flags^=step<<7;
                    int v=base[id&255][j%8];
                    val=((flags&(1u<<(j%8))) ? -v : v)+2*step-1;
                }
                double scale=(1+((r+j/group)%32))*0x1p-8;
                sum+=(val*ticks[j])*scale;
            }
            if (memcmp(&sum,&actual[r],sizeof sum)) {
                fprintf(stderr,"width %d tag %d test %d row %d expected %g got %g\n",
                        k,tag,test,r,sum,actual[r]);
                return 0;
            }
        }
    }
    return 1;
}

int main(void) {
    if (fread(base,1,sizeof base,stdin)!=sizeof base ||
        fread(ranks,1,sizeof ranks,stdin)!=sizeof ranks || fgetc(stdin)!=EOF) return 1;
    for (int tag=HALF_ROW;tag<=E8_DIRECT;++tag)
        if (!exercise(D,tag) || !exercise(M,tag)) return 1;
    puts("Shifted 65536, direct 110592, widths 576/1536, 3 tiers, 34560 dots, 0 mismatches");
    return 0;
}
