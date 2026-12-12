# Why the binomial schedule is optimal

We use the offline, equal-cost, state-only model of
[Griewank and Walther, Algorithm 799](https://doi.org/10.1145/347837.347846).
The chain length is known in advance. A checkpoint retains one boundary
state, including the initial state. The working state, one local
linearization and running adjoints are separate. A step is a black box.
There is no inverse operation, compression or storage of a local tape
inside a checkpoint.

A **turn** evaluates a step and immediately applies its pullback. There are
exactly $L$ turns. The first turn completes the first trip through the chain.
Let $r_i$ count all other evaluations of step $i$. Both $r_i$ and the total
$R=\sum_i r_i$ subtract one mandatory evaluation per step. For example, two
steps with two slots require three forward evaluations. The first step runs
once on the way to the second step and again to regenerate its linearization.

## Capacity and total cost

Consider a recursive split after $k$ steps, $0<k<L$. Retain the initial
state, advance $k$ steps and reverse the suffix with $s-1$ slots. Release
the split checkpoint and reverse the prefix with all $s$ slots. The advance
has already charged one extra evaluation to every step of the prefix.

Write $B(s,t)$ for the maximum length when every $r_i\le t$. With one
slot the first step has to run $L$ times. With no extra evaluations only
one turn is possible. Thus $B(1,t)=t+1$ and $B(s,0)=1$. For $s>1,t>0$,

$$
B(s,t)=B(s,t-1)+B(s-1,t)=\binom{s+t}{s}.
$$

The two summands are upper bounds on the prefix and suffix, respectively.
Using full capacity in both subplans attains the sum. The last equality
follows by Pascal's identity. The one-slot cost is $L(L-1)/2$, and the
one-step cost is zero. For $s,L>1$ the optimal total satisfies

$$
R(L,s)=\min_{1\le k<L}\{k+R(k,s)+R(L-k,s-1)\}.
$$

The split dynamic program in [revolve.py](../src/revolve.py) also minimizes
$\max(1+t_{\rm left},t_{\rm right})$ independently. This distinguishes the
two objectives.

## Solving the recurrence

Let $e_s(i)$ be the least nonnegative $t$ with $B(s,t)\ge i$. We claim
$R(L,s)=\sum_{i=1}^L e_s(i)$. It holds for both base cases. By induction
on length, the cost at a split is the sum of two prefixes of sorted lists,
one of length $k$ from $1+e_s(i)$ and one of length $L-k$ from $e_{s-1}(i)$.
Take the $L$ smallest elements of their merge. Both lists can contribute
when $L\ge2$, since the first begins at 1 and the second begins at 0, 1.

Define $B(s,-1)=0$. There are $B(s,t-1)+B(s-1,t)=B(s,t)$ entries at most
$t$ in this merge. Its sorted values therefore coincide with $e_s(i)$.
This proves the claim. At $t=e_s(L)$ one valid prefix length is

$$
k=\min\{B(s,t-1),\ L-B(s-1,t-1)\}.
$$

This fills the prefix up to cost $t$ while reserving space for every suffix
entry of cost below $t$. The remaining suffix entries cost at most $t$ by
the capacity bound. The resulting schedule attains both optima.
Counting the entries below each integer level gives the closed form

$$
R(L,s)=tL-\sum_{j=0}^{t-1}B(s,j)=tL-\binom{s+t}{s+1}.
$$

The binomial term is zero for $t=0$. This is the extra-forward convention
in [Zhang and Constantinescu, equation 4](https://doi.org/10.1007/978-3-030-77961-0_37).

## What the executable checks cover

The derivation solves the recursive split model. The implementation
enumerates every split for all 1,024 requested pairs. The planner uses the
closed-form split, and the native implementation chooses its own minimizing
splits by dynamic programming. Ties can yield different traces.

An independent [0–1 shortest-path search](../tests/test_revolve.py) for
$1\le L\le9$ and $1\le s\le4$ also allows arbitrary save sets, releases
and restores. Its state consists of the next reverse target, the current
position and the set of saved positions. Only a one-step advance costs one.
The search agrees with the formula without requiring recursive splits.

For the uniform comparison, keep the eight block starts $0,8,\ldots,56$.
The initial advance costs 56. As later blocks finish, the current block can
use 1 through 8 slots in turn. Each block gets an optimal internal plan.
The resulting cost is $56+28+14+11+10+9+8+7+7=150$. The unrestricted choice
of split positions in the binomial plan costs $3\cdot64-\binom{11}{9}=137$.
Both peak at eight checkpoints. Saving local tapes, inverting steps or
charging for memory transfers changes the problem.
