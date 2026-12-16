/* Included once per vector width. Each low signed 32-bit half is
 * multiplied into a 64-bit lane. All products are already on the Q16 grid.
 * (y XOR mask) - mask selects y or -y without branching. */
KERNEL(step)(int n, word *p, int a, int b, int c)
{
    V mask = BROADCAST(-(a < 0)), bias = BROADCAST(b), shift = BROADCAST(c);
    for (int j = 0; j < n; j += WIDTH) {
        V x = LOAD(p + j), y = LOAD(p + n + j);
        V ay = SUB(XOR(y, mask), mask);
        STORE(p + j, ADD(ADD(x, bias), MUL(ay, y)));
        STORE(p + n + j, SUB(shift, y));
    }
}

KERNEL(push)(int n, word *p, int a)
{
    V mask = BROADCAST(-(a < 0)), zero = BROADCAST(0);
    for (int j = 0; j < n; j += WIDTH) {
        V y = LOAD(p + n + j);
        V ux = LOAD(p + 2*n + j), uy = LOAD(p + 3*n + j);
        V ay = SUB(XOR(y, mask), mask);
        STORE(p + 2*n + j, ADD(ux, MUL(ADD(ay, ay), uy)));
        STORE(p + 3*n + j, SUB(zero, uy));
    }
}

KERNEL(pull)(int n, word *p, int a, const word *activation)
{
    V mask = BROADCAST(-(a < 0));
    for (int j = 0; j < n; j += WIDTH) {
        V y = LOAD(activation + j);
        V vx = LOAD(p + 4*n + j), vy = LOAD(p + 5*n + j);
        V ay = SUB(XOR(y, mask), mask);
        STORE(p + 5*n + j, SUB(MUL(ADD(ay, ay), vx), vy));
    }
}

#undef WIDTH
#undef KERNEL
#undef V
#undef LOAD
#undef STORE
#undef BROADCAST
#undef ADD
#undef SUB
#undef XOR
#undef MUL
