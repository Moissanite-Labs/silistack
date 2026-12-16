#include "online.h"
#include "rat.h"

enum { N = 64, D = 8, RULES = 11 };
typedef struct {
    int n, d;
    Rat s[N], w[N], v[N][D];
} Row;

typedef struct {
    Rat m, gauge, mass, u[D];
} State;

static Rat maxq(Rat a, Rat b) { return cmp(a,b) > 0 ? a : b; }

static bool claim(const int64_t *f, Rat x) {
    return f[0] == x.n && f[1] == x.d;
}

static bool input(const int64_t *p, Rat *x) {
    if (p[0] < -10000 || p[0] > 10000 || p[1] <= 0 || 60 % p[1]) return false;
    *x = rat(p[0],p[1]);
    return claim(p,*x);
}

static int cuts(int n, int rule, int *start) {
    const int sizes[] = {1,2,3,4,7,8,16,32,n};
    const int first[] = {1,5,2,9}, second[] = {7,3,1};
    int k = 0;
    for (int i=0; i<n; ++k) {
        start[k] = i;
        i += rule == 10 ? second[k%3] : rule == 9 ? first[k%4] : sizes[rule];
    }
    start[k] = n;
    return k;
}

/* Independent block construction: two passes, followed by online merging. */
static State block(const Row *a, int l, int r) {
    State x = {.m = a->s[l], .gauge = a->w[l], .mass = rat(0,1)};
    for (int i=l+1; i<r; ++i) {
        if (cmp(a->s[i], x.m) > 0) {
            x.m = a->s[i];
            x.gauge = a->w[i];
        }
    }
    for (int j=0; j<a->d; ++j) x.u[j] = rat(0,1);
    for (int i=l; i<r; ++i) {
        Rat p = divq(a->w[i],x.gauge);
        x.mass = add(x.mass,p);
        for (int j=0; j<a->d; ++j)
            x.u[j] = add(x.u[j],mul(p,a->v[i][j]));
    }
    return x;
}

static bool merge(State *x, const State *y, int d) {
    Rat w = maxq(x->gauge,y->gauge);
    Rat left = divq(x->gauge,w), right = divq(y->gauge,w);
    if (left.n <= 0 || left.n > left.d || right.n <= 0 || right.n > right.d)
        return false;
    x->m = maxq(x->m,y->m);
    x->gauge = w;
    x->mass = add(mul(left,x->mass),mul(right,y->mass));
    for (int j=0; j<d; ++j)
        x->u[j] = add(mul(left,x->u[j]),mul(right,y->u[j]));
    return true;
}

static bool check_row(const Row *a, Rat shift, Rat *out) {
    Rat mass = rat(0,1), sums[D], top = a->s[0], wmax = a->w[0];
    for (int j=0; j<a->d; ++j) sums[j] = rat(0,1);
    Row translated = *a;
    for (int i=0; i<a->n; ++i) {
        for (int h=0; h<i; ++h) {
            int u = cmp(a->s[i],a->s[h]), v = cmp(a->w[i],a->w[h]);
            if (v && u != v) return false;
        }
        top = maxq(top,a->s[i]);
        wmax = maxq(wmax,a->w[i]);
        mass = add(mass,a->w[i]);
        for (int j=0; j<a->d; ++j)
            sums[j] = add(sums[j],mul(a->w[i],a->v[i][j]));
        translated.s[i] = add(a->s[i],shift);
        translated.w[i] = mul(a->w[i],rat(7,3));
    }
    State moved = block(&translated,0,a->n);
    if (!eq(moved.m, add(top,shift))) return false;
    for (int j=0; j<a->d; ++j) {
        out[j] = divq(sums[j],mass);
        if (!eq(out[j],divq(moved.u[j],moved.mass))) return false;
    }
    for (int r=0; r<RULES; ++r) {
        int begin[N+1], size = cuts(a->n,r,begin);
        for (int reverse=0; reverse<2; ++reverse) {
            State x = {0};
            for (int i=0; i<size; ++i) {
                int b = reverse ? size-1-i : i;
                State y = block(a,begin[b],begin[b+1]);
                if (!i) x = y;
                else if (!merge(&x,&y,a->d)) return false;
            }
            if (!eq(x.m,top) || !eq(x.gauge,wmax) || !eq(mul(x.mass,wmax),mass))
                return false;
            for (int j=0; j<a->d; ++j)
                if (!eq(mul(x.u[j],wmax),sums[j])) return false;
        }
    }
    return true;
}

/* Use a common integer grid. Keep a separate monomial for each token.
   A rescale by exp(-delta/grid) adds delta to every exponent in the state.
   Comparing before grouping also proves equality for arbitrary values. */
static bool formal(int n, const int *s, int shift) {
    int top = s[0];
    for (int i=1; i<n; ++i) if (s[i]>top) top = s[i];
    for (int r=0; r<RULES; ++r) {
        int start[N+1], size = cuts(n,r,start);
        for (int rev=0; rev<2; ++rev) {
            int gap[N] = {0}, m = 0;
            for (int i=0; i<size; ++i) {
                int b = rev ? size-1-i : i;
                int l = start[b], h = start[b+1], local = s[l]+shift;
                for (int j=l+1; j<h; ++j) if (s[j]+shift > local) local = s[j]+shift;
                if (!i) m = local;
                int next = m>local ? m : local;
                for (int j=rev ? h : 0; j<(rev ? n : l); ++j) gap[j] += next-m;
                for (int j=l; j<h; ++j) gap[j] = local-(s[j]+shift) + (next-local);
                m = next;
            }
            if (m != top+shift) return false;
            for (int i=0; i<n; ++i)
                if (gap[i] != top-s[i] || gap[i]<0) return false;
        }
    }
    return true;
}

/* Horner form of the degree k alternating Taylor polynomial. */
static Rat taylor(Rat g, int k) {
    Rat y = rat(1,1);
    for (; k>0; --k) y = sub(rat(1,1),mul(y,divq(g,rat(k,1))));
    return y;
}

static bool formal_row(const Row *a, Rat shift) {
    int s[N];
    for (int i=0; i<a->n; ++i) s[i] = (int)mul(a->s[i],rat(60,1)).n;
    return formal(a->n,s,(int)mul(shift,rat(60,1)).n);
}

static bool envelope(Row *a, Rat shift, const int64_t *ends, const int64_t *f) {
    Rat m = a->s[0], lo[D], hi[D], sum[2], dummy[D];
    for (int i=0; i<a->n; ++i) m = maxq(m,a->s[i]);
    if (!formal_row(a,shift)) return false;
    for (int j=0; j<a->d; ++j) lo[j] = hi[j] = rat(0,1);
    sum[0] = sum[1] = rat(0,1);
    Rat weights[2][N];
    for (int i=0; i<a->n; ++i) {
        Rat g = sub(m,a->s[i]);
        if (g.n < 0 || g.n > g.d || !eq(g,sub(add(m,shift),add(a->s[i],shift))))
            return false;
        Rat l = taylor(g,7), h = taylor(g,8);
        if (l.n<=0 || cmp(l,h)>0 || h.n>h.d) return false;
        if (ends && (!claim(ends+4*i,l) || !claim(ends+4*i+2,h))) return false;
        weights[0][i] = l;
        weights[1][i] = h;
        sum[0] = add(sum[0],l);
        sum[1] = add(sum[1],h);
        for (int j=0; j<a->d; ++j) {
            Rat v = a->v[i][j];
            lo[j] = add(lo[j],mul(v,v.n<0?h:l));
            hi[j] = add(hi[j],mul(v,v.n<0?l:h));
        }
    }
    for (int k=0; k<2; ++k) {
        for (int i=0; i<a->n; ++i) a->w[i] = weights[k][i];
        if (!check_row(a,shift,dummy)) return false;
    }
    for (int j=0; j<a->d; ++j)
        if (!claim(f+4*j,divq(lo[j],sum[lo[j].n>=0])) ||
            !claim(f+4*j+2,divq(hi[j],sum[hi[j].n<0]))) return false;
    return true;
}

static bool extreme(const int64_t *f, size_t count, int n) {
    size_t pos = 1+2*(size_t)n;
    if (count < pos) return false;
    int s[N], v[N], top = -10000, bottom = 10000;
    for (int i=0; i<n; ++i) {
        if (f[1+2*i]<-10000 || f[1+2*i]>10000 ||
            f[2+2*i]<-10000 || f[2+2*i]>10000) return false;
        int x = (int)f[1+2*i];
        if (x>top) top = x;
        if (x<bottom) bottom = x;
        s[i] = 4*x;
        v[i] = (int)f[2+2*i];
    }
    if (top!=10000 || bottom!=-10000 || !formal(n,s,-492)) return false;
    /* 1/4 < exp(-1) < 1/2. Compare powers of two by exponent. */
    Rat one = rat(1,1);
    if (cmp(taylor(one,7),rat(1,4))<=0 || cmp(taylor(one,8),rat(1,2))>=0 ||
        top<=1024 || top-bottom<=1075) return false;
    int prev = -1;
    while (true) {
        int gap = 20001, mass = 0, u = 0;
        for (int i=0; i<n; ++i) {
            int g = top-s[i]/4;
            if (g > prev && g < gap) gap = g;
        }
        if (gap == 20001) return pos == count;
        for (int i=0; i<n; ++i)
            if (top-s[i]/4 == gap) { ++mass; u += v[i]; }
        if (pos+5>count || f[pos]!=gap || f[pos+1]!=mass || f[pos+2]!=u ||
            f[pos+3]!=-2*gap || f[pos+4]!=-gap) return false;
        pos += 5;
        prev = gap;
    }
}

static bool check_claim(Row *a, Rat shift, const int64_t *f) {
    Rat out[D];
    if (!formal_row(a,shift) || !check_row(a,shift,out)) return false;
    for (int j=0; j<a->d; ++j) if (!claim(f+2*j,out[j])) return false;
    return true;
}

bool online_verify(char tag, const int64_t *f, size_t count) {
    if (count<1 || f[0]<1 || f[0]>N) return false;
    int n = (int)f[0];
    if (tag=='X') return extreme(f,count,n);
    if ((tag!='A' && tag!='T') || count<5 || f[1]<1 || f[1]>D ||
        f[2]<0 || f[2]>=n) return false;
    int d = (int)f[1], last = (int)f[2], width = tag=='A' ? 2*d : 4*d;
    int end = 5+n*(2+2*d+(tag=='A'?3:0));
    if ((size_t)(end+2*width+(tag=='T'?4*n:0))!=count) return false;
    Row a = {.n = n, .d = d};
    Rat shift;
    if (!input(f+3,&shift)) return false;
    const int64_t *p = f+5;
    for (int i=0; i<n; ++i) {
        if (!input(p,&a.s[i])) return false;
        p += 2;
        if (tag=='A') {
            Rat r;
            if (*p < -12 || *p > 12 || !input(p+1,&r) || r.n<r.d || r.n>=2*r.d)
                return false;
            a.w[i] = mul(r, *p<0 ? rat(1,1<<(-*p)) : rat(1<<(*p),1));
            p += 3;
        } else if (4%a.s[i].d) return false;
        for (int j=0; j<d; ++j,p+=2) if (!input(p,&a.v[i][j])) return false;
    }
    if (tag=='A') {
        if (!check_claim(&a,shift,p)) return false;
    } else {
        if (!envelope(&a,shift,p,p+4*n)) return false;
        p += 4*n;
    }
    p += width;
    for (int trial=0; trial<2; ++trial) {
        if (trial) {
            for (int i=last+1; i<n; ++i) {
                a.s[i] = rat(10000+i,1);
                a.w[i] = rat(((I)1<<40)+i,1);
                for (int j=0; j<d; ++j) a.v[i][j] = add(a.v[i][j],rat(99,1));
            }
        }
        a.n = 0;
        for (int j=0; j<n; ++j) if (j <= last) ++a.n;
        if (tag=='A' ? !check_claim(&a,shift,p) : !envelope(&a,shift,NULL,p)) return false;
    }
    return true;
}
