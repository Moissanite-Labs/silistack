# Dead units and negative lobes

For a fixed batch, let $z_i=x_i w+b$ and $y_i=v A(z_i)$. If every $z_i<0$,
then every ReLU output and every local slope vanishes. For any differentiable
loss that depends on these parameters only through the outputs, write
$c_i=\partial L/\partial y_i$. The chain rule gives

$$
r_i=c_i v A'(z_i),\qquad
\nabla_w L=\sum_i r_i x_i^\top,\qquad
\partial_b L=\sum_i r_i,\qquad
\partial_v L=\sum_i c_i A(z_i).
$$

All three gradients vanish term by term. The ReLU subdifferential here
is the singleton $\{0\}$. The same argument works for a dead ReGLU gate,
since the derivatives with respect to its other factors also contain the
zero gate value.

## When the trap persists

Plain SGD leaves the parameters unchanged. With zero moments and positive
stabiliser, Adam maps zero gradient to zero moments and a zero update at
each step. Induction preserves the strict negative margins whenever the
inputs stay fixed, all batches use these examples, and these parameters
receive no other updates. A changed input, shared parameter, regulariser
or retained first moment can invalidate this conclusion.

The two `adam` rows start the second update at bias $-1/2$ with input zero.
Let $\beta_1=1/2$, $\beta_2=1/3$, $\epsilon=1/6$ and step size 2.
Zero history leaves the bias at $-1/2$. A prior gradient of $-1$ on a
different example gives first-step moments $(-1/2,2/3)$ from a cold start.
Even with current gradient zero, bias correction at step two gives
$(\hat m,\hat v)=(-1/3,1/4)$. The bias becomes

$$
-\frac12-2\frac{-1/3}{1/2+1/6}=\frac12.
$$

This is a counterexample to unconditional permanence under Adam.

## Strict slopes on the same batch

Six batches have positive features, positive $v,c_i$ and $-1/2\le z_i<0$.
The loss is $\sum_i c_i y_i$. Closed-form gradients are checked by evaluating
the entire loss with one coordinate at a time perturbed by $\varepsilon$,
where $\varepsilon^2=0$. The coefficient of $\varepsilon$ is the exact
derivative. For each of the four proxies below, the outputs are negative
and the local slopes positive on these batches. Thus neither the feature
gradients nor the bias gradient can cancel, and the outgoing gradient
is strictly negative.

True SiLU and GELU also have strictly positive slopes throughout this
interval. Set $t=-z\in(0,1/2]$. For $s=\sigma(-t)$ the exponential series
gives $e^t<1/(1-t)$, so

$$
\operatorname{SiLU}'(-t)=s[1-t(1-s)]>
\frac{(1-t)^2}{2-t}>0.
$$

For the normal density $\phi$ and CDF $\Phi$, an inscribed regular
hexagon gives $\pi>3\sqrt3/2>5/2$. Hence $\phi(0)<1/\sqrt5<9/20$ and

$$
\operatorname{GELU}'(-t)=\Phi(-t)-t\phi(t)>
\frac12-\frac{9t}{10}>0.
$$

The certificates check the rational right sides for every example.
Both true activations have negative lobes. SiLU's derivative has the
sign of $1+x+e^x$, strictly increasing through zero between $-2$ and $-1$.
For GELU, $\Phi(-t)<\phi(t)/t$ for $t>0$ by integrating
$\phi(u)<u\phi(u)/t$ over $u>t$. Its derivative is therefore negative
for $x\le -1$ and increases through zero on $(-1,0)$ since
$\operatorname{GELU}''(x)=(2-x^2)\phi(x)>0$ there.
Both derivatives are positive on $[0,\infty)$.

## Exact proxy extrema

For each rational branch $f=N/D$ the `bound` rows store coefficients
in ascending powers of $x$. The checker forms $N-mD$ for the claimed
lower bound $m$ and $N'D-ND'$ for the slope. Polynomial equality checks
the factorisations over the whole branch. The `point` rows cover quarter
steps from $-8$ through $8$. A null slope marks a corner.

**HardSwish.** The tails are zero at $x\le-3$ and $x$ at $x\ge3$.
Inside the interval,

$$
H(x)=\frac{x(x+3)}6=\frac{(x+3/2)^2}{6}-\frac38,\qquad
H'(x)=\frac{x+3/2}{3}.
$$

The unique global minimum is $-3/8$ at $-3/2$. The slope changes from
negative to positive there, and $H<0$ exactly on $(-3,0)$. The flat
left tail and the stationary point both preclude a universal claim of
nonzero gradient at negative inputs.

**Rational sigmoid.** For $R(x)=x(1/2+x/(2(1+|x|)))$ and $x<0$,

$$
R(x)=\frac{x}{2(1-x)}=-\frac12+\frac{1}{2(1-x)},\qquad
R'(x)=\frac{1}{2(1-x)^2}>0.
$$

For $x>0$, $R(x)=x+R(-x)$ and $R'(x)=1-R'(-x)>0$.
At zero the slope is $1/2$. This proxy is strictly increasing.
It has infimum $-1/2$ as $x\to-\infty$ and no global minimiser.

**Squared-tail sigmoid.** A rational variant has the finite minimum
that the preceding proxy lacks. Use $S(x)=8x/(4-x)^2$ for $x\le0$
and $S(x)=x+S(-x)$ for $x>0$. Its sigmoid factor has central value
$1/2$ and slope $1/4$. On the negative branch,

$$
S(x)+\frac12=\frac{(x+4)^2}{2(4-x)^2},\qquad
S'(x)=\frac{8(x+4)}{(4-x)^3}.
$$

The minimum is $-1/2$ at $-4$ with a strict derivative sign change.
The positive branch is nonnegative.

**Cubic GELU proxy.** Replace $\Phi$ by $C(x)=(x+2)^2(4-x)/32$ for
$|x|<2$, extending by zero on the left and one on the right.
Its density on the interior is $3(4-x^2)/32$. The derivative of
$xC(x)$ is $-(x+2)(x^2-2x-2)/8$ there. The minimum occurs at
$1-\sqrt3$ and the left tail is flat. All four proxies are defined
independently of the analytic gates used in the [network proofs](NETWORK.md).
