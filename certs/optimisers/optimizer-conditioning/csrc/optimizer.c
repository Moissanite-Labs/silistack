#include "records.h"

#include <stdlib.h>

/* Translate the optimum to zero. The function value terms cancel since
 * rho+t=1. Evaluate the remaining homogeneous quadratic in y,z,w=g/m
 * on all basis vectors and their pair sums to recover its coefficients.
 * The common multiplier is 2*v^3/m. */
static void energy(z u, z v) {
    z d = v-u;
    for (int mask = 1; mask < 7; ++mask) {
        z y = mask&1, state = (mask>>1)&1, w = (mask>>2)&1;
        z diff = y-state;
        z next = d*state + u*(y-w); /* v*z' */
        z drop = d*v*v*state*state - v*next*next;
        z dx = 2*d*v*w*u*diff + d*u*u*diff*diff;
        z optimum = u*v*v*(y*y - 2*w*y);
        z smooth = v*u*u*w*w;
        z slack = d*u*(v+u)*diff*diff;
        require(drop + dx + optimum + smooth == slack, "energy coefficient");
    }
}

static void rates(z u, z v) {
    z m = u*u, upper = v*v, sum = v+u, diff = v-u;
    z d = sum*sum, b = diff*diff;
    require(d+b-4*m == 2*diff*sum && d+b-4*upper == -2*diff*sum,
            "heavy-ball endpoint traces");
    begin(30);
    field(m); field(upper);
    rational(2, m+upper);
    rational(upper-m, m+upper);
    rational(4, d);
    rational(b, d);
    rational(diff, sum);
    finish();

    /* In (y,z,g) coordinates the terms in g cancel by t^2=m/L.
     * The remaining quadratic form is m*rho*t*(1+t)*(y-z)^2/2.
     * Since x-z=(1+t)(y-z), its coefficient in (x-z)^2 follows. */
    energy(u, v);
    begin(31);
    field(m); field(upper);
    rational(u, v);
    rational(diff, v);
    rational(diff, sum);
    rational(m*diff*u, 2*v*sum);
    finish();
}

static void cycle(void) {
    const z x[] = {792, -2208, 2592};
    const z d = 1225;
    begin(32);
    for (int i = 0; i < 3; ++i) rational(x[i], d);
    for (int i = 0; i < 3; ++i) {
        z g = x[i] <= d ? 25*x[i] : x[i] < 2*d ? x[i]+24*d : 25*x[i]-24*d;
        require(g && 9*x[(i+1)%3] == 13*x[i]-4*x[(i+2)%3]-g, "cycle not closed");
        rational(g, d);
    }
    finish();
}

void momentum_cases(void) {
    for (z u = 1; u <= 16; ++u)
        for (z v = u; v <= 16; ++v) rates(u, v);
    cycle();
    const z upper[] = {1, 4, 9, 16, 25, 64, 256};
    for (int i = 0; i < 7; ++i) {
        begin(33);
        field(upper[i]);
        rational(3, upper[i]);
        z factor = upper[i] - 3*upper[i];
        require(factor < -upper[i], "gradient descent divergence");
        rational(factor, upper[i]);
        finish();
    }
}

static void sign_step(z b, const z *x, const z *m) {
    z loss = 0, gain = 0, floor = 0, updated[3];
    begin(40);
    field(b);
    for (int i = 0; i < 3; ++i) field(x[i]);
    for (int i = 0; i < 3; ++i) field(m[i]);
    for (int i = 0; i < 3; ++i) {
        z h = 1 << i, g = h*x[i], blend = b*m[i]+(4-b)*g;
        z d = (blend > 0) - (blend < 0);
        field(d);
        updated[i] = 7*m[i]+g;
        loss += llabs(g) - g*d;
        gain += 16*g*d - h*d*d;
        floor += 16*g*d - 4*d*d;
    }
    require(loss >= 0 && gain >= floor, "descent inequality");
    for (int i = 0; i < 3; ++i) field(updated[i]);
    field(loss); field(gain); field(floor);
    finish();
}

void sign_cases(void) {
    const z points[][3] = {{1,-2,0}, {0,0,0}, {3,3,-1}, {-1,1,1}, {8,-4,2}};
    const z states[][3] = {{0,0,0}, {3,-2,1}, {-1,2,-4}, {-8,8,-8}, {8,-8,8}};
    for (z b = 0; b <= 3; b += 3)
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) sign_step(b, points[i], states[j]);
}
