# Gated network identities

Let $x$ be a row in $\mathbb Q^d$, let $G,U$ be $d\times h$ matrices and let $D$ be $h\times d$.
Write $g=xG$, $u=xU$, $p=A(g)\odot u$ and $y=pD$.
The coordinate function $A$ is the identity for Bilinear, ReLU for ReGLU, SiLU for SwiGLU and GELU for GEGLU.

## Diagonal scaling and permutation

For any positive diagonal $L_g,L_u$ over $\mathbb Q$, right multiplication of $G,U$ by these matrices scales $g_j,u_j$ by their respective diagonal entries. Both the identity and ReLU satisfy $A(az)=aA(z)$ for every $a>0$, including at $z=0$. Thus

$$
p'=p L_g L_u,\qquad
D'=(L_g L_u)^{-1}D,\qquad
p'D'=pD.
$$

This proves zero residual for every input. Setting $L_g=I$ gives the same result for **any** gate, including both smooth gates. The up scales may even be negative if nonzero. The certificates restrict both scales to positive rationals.

For a permutation $\pi$, let $P_{ij}=1$ when $i=\pi(j)$ and zero otherwise. Each row and column has exactly one unit entry, so $P^\top P=PP^\top=I$.
Replacing $(G,U,D)$ with $(GP,UP,P^\top D)$ gives
$A(gP)\odot(uP)=pP$ by coordinate indexing. The resulting output is $pPP^\top D=y$.

Each record includes original, scaled and permuted outputs. The verifier checks the transformed matrices and recomputes all three outputs. For smooth gates, each pair $[t,c_t]$ in an output represents a formal term $A(t)c_t$, where

$$
c_t=\sum_{j:g_j=t} u_j D_{j,:}.
$$

Both the argument and the coefficient vector are rational. Comparing these lists proves equality before evaluating the activation. Repeated arguments exercise the collection of multiple terms.

## A compensated gate scale changes SiLU and GELU

Take one unit with $x=U=D=1$ and $G=z\ne0$. Write $A(z)=zS(z)$, with $S$ the logistic function $\sigma$ or the standard normal CDF $\Phi$. Multiplying $G$ by $\alpha>0$ and dividing $D$ by $\alpha$ gives the residual

$$
\Delta=A(\alpha z)/\alpha-A(z)=z[S(\alpha z)-S(z)].
$$

Both $S$ are strictly increasing. Hence $\Delta$ has the sign of $\alpha-1$ for every nonzero $z$. This refutes universal gate scaling for either smooth network. Particular networks can still have zero residual through zero coefficients or cancellation.

For $|z|,|\alpha z|\le2$, the verifier uses a strict lower bound $m$ on $S'$ throughout the interval. The series for $e$ gives $e\le 2+(1/2)/(1-1/3)=11/4<3$ by bounding successive ratios from the quadratic term onwards. The unit disk lies inside its circumscribing square, giving $\pi<4$. Consequently

$$
\sigma'(t)=\frac{1}{2+e^t+e^{-t}}>\frac1{20},\qquad
\Phi'(t)=\frac{1}{\sqrt{2\pi}\,e^{t^2/2}}>\frac1{27}
\qquad (|t|\le 2).
$$

The mean value theorem gives $|\Delta|>m z^2|\alpha-1|$ for $\alpha\ne1$.
For example, $z=1$ and $\alpha=2$ increase the compensated SwiGLU output by more than $1/20$. The gap records check both signs of $z$ and both directions of scaling. All stored bounds use rational arithmetic.

## Gradient and Jacobian-vector product

For Bilinear set $s_j=1$. For ReGLU take $s_j$ equal to one on positive gate arguments and zero on negative ones. The derivative records exclude zero ReLU arguments. A direction can vary the input and every matrix at once. With $a=A(g)$, the product rule gives

$$
\begin{aligned}
\dot g&=\dot xG+x\dot G,&
\dot u&=\dot xU+x\dot U,\\
\dot p&=s\odot\dot g\odot u+a\odot\dot u,&
\dot y&=\dot pD+p\dot D.
\end{aligned}
$$

For an output covector $v$, the gradient of $\langle v,y\rangle$ follows by collecting coefficients of each perturbation. Set $b=vD^\top$, $r=b\odot u\odot s$ and $q=b\odot a$. Then

$$
\nabla_x=rG^\top+qU^\top,\qquad
\nabla_G=x^\top r,\qquad
\nabla_U=x^\top q,\qquad
\nabla_D=p^\top v.
$$

The generator uses these two chain rules. The verifier reconstructs every Jacobian column from two forward evaluations. Varying a **single** scalar coordinate of $(x,G,U,D)$ produces a polynomial of degree at most two within a fixed ReLU sign region. For ReGLU choose

$$
\epsilon=\frac{\min_j |g_j|}{2(1+\max(\|x\|_{\max},\|G\|_{\max}))},
$$

where the norms denote maximum absolute entries. Each gate argument moves by less than half the minimum margin along either one-coordinate step. Bilinear permits $\epsilon=1$. For $w=(x,G,U,D)$ and coordinate vector $e_i$ the centred difference

$$
J_{:,i}=\frac{y(w+\epsilon e_i)-y(w-\epsilon e_i)}{2\epsilon}
$$

is exact because the constant and quadratic terms cancel. Contracting each column with $v$ checks all 262 gradient entries. Combining the columns with the supplied direction checks all 22 JVP entries. The verifier also checks $\langle v,J\dot w\rangle=\langle J^\top v,\dot w\rangle$.
