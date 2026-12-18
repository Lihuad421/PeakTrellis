# Bounding the cost of replacing entire demand days

This note derives the certificate implemented in [reduction.py](peaktrellis/reduction.py), [solver.py](peaktrellis/solver.py) and [planner.py](peaktrellis/planner.py). It concerns a fixed finite distribution of load scenarios. It assumes a feasible uniform fallback, divisible work, a common plan across scenarios and the scalar maximum-utilization loss.

## 1. Feasible work

Index sites by $s$ and hours by $t=0,\ldots,23$. The controllable power $x_{st}$ is a fraction of site nameplate $P_s$ in MW. At hourly resolution, the work in MWh completed by boundary $b$ is

$$
W_b = \sum_{t<b}\sum_s P_s x_{st}.
$$

Batch $j$ arrives at hour $a_j$, is due by boundary $b_j$, and needs $e_j$ MWh. Define $L_b=\sum_{j:b_j\le b} e_j$ and $H_b=\sum_{j:a_j<b} e_j$. Require $L_b \le W_b \le H_b$ and $W_{24}=\sum_j e_j$.

If release times and deadlines are both nondecreasing, these prefix inequalities suffice. Lay jobs consecutively on a work axis in their given order. Intersect each cumulative hourly segment $[W_t,W_{t+1}]$ with each job's segment. The upper envelope prevents work before release and the lower envelope finishes a job by its deadline. Split each nonempty intersection across sites in proportion to that hour's energy. [The executable witness](peaktrellis/contract.py) checks both per-job and per-cell totals. This argument depends on jobs being freely divisible and migratable.

Power and ramp limits give $0\le x_{st}\le U_{st}$ and $|x_{st}-x_{s,t-1}|\le r_s$, including transitions to and from zero at both day boundaries. With rack limit $u_s$, the redundant tightened bound is

$$
U_{st}=\min\{u_s, (t+1)r_s, (24-t)r_s\}.
$$

## 2. The risk problem

Flatten a site and hour to cell $i$. For normalized base demand $d$, define peak utilization $\ell_d(x)=\max_i(d_i+x_i)$. The objective is a mixture of expected peak and upper-tail conditional value-at-risk, plus mean absolute ramp variation $V(x)$ including both day boundaries.

$$
F_D(x) = \rho(\ell_D(x)) + \gamma V(x),\qquad
\rho(Z)=(1-\lambda)E[Z]+\lambda\,\mathrm{CVaR}_{\alpha}(Z).
$$

For scenario probabilities $w_j$, the deterministic equivalent introduces peaks $p_j$, threshold $z$ and nonnegative excess $v_j$, with $p_j\ge d_{ji}+x_i$ for every cell and $v_j\ge p_j-z$. Use $z+\sum_j w_j v_j/(1-\alpha)$ for CVaR. The threshold may be restricted to nonnegative values for these nonnegative losses. We evaluate signed differences separately by sorting and taking the fractional mass at the cutoff. See [risk.py](peaktrellis/risk.py).

The LP can drop a peak inequality if $d_{ji}+U_i<\max_k d_{jk}$. This exact screening cannot affect any feasible objective. An independent implementation begins with the highest base cell and separates all violated peak rows after each solve. The latter terminates in finitely many additions. Both strategies reprice on all cells and retain dual values for the retained rows. Omitted inequalities can receive zero multipliers.

## 3. A day-specific floor

A tighter floor than the base peak can be computed cheaply. For a trial peak $z$, the largest cumulative work available by boundary $b$ after dropping cross-hour ramp coupling is

$$
C_b(z)=\sum_{t<b}\sum_s P_s\min\{U_{st},\max(0,z-d_{st})\}.
$$

On every interval $[a,b)$, at least $L_b-H_a$ work must be delivered. Necessarily $C_b-C_a\ge L_b-H_a$, or equivalently

$$
L_b-C_b\le\min_{a<b}(H_a-C_a).
$$

A running minimum verifies every interval in one pass. Start the search at the base peak and end at the feasible uniform plan's peak. Twenty bisection steps retain the **lower** endpoint as a valid floor $f_d$. Failure of the relaxed test proves infeasibility at that ceiling. Passing the test does not enforce all inter-hour ramps.

## 4. A distance in units of peak loss

Consider two complete days $a$ and $b$. Let $i$ be any winning cell for $a+x$. Day $b$ peaks at least at both $b_i+x_i$ and its floor $f_b$. Consequently,

$$
\ell_a(x)-\ell_b(x)
\le \min\{a_i-b_i,\ a_i+U_i-f_b\}
\le D(a,b),
$$

where $D(a,b)$ is the maximum over cells of the preceding minimum. $D$ may be negative. Take $d(a,b)=\max(0,D(a,b),D(b,a))$ for a symmetric bound on absolute loss changes. This value never exceeds the raw sup-norm difference. Large differences at cells that cannot determine a peak can cost zero. The implementation needs no triangle inequality.

Select representatives greedily. At each step choose the next input day minimizing $\rho$ of the nearest-representative distances. Assign every original day to its closest selected representative and transfer its probability mass. This is a greedy selection heuristic. The bound below applies to any such assignment, including the random and Euclidean controls.

## 5. Two certificates

Let $\pi(j)$ be the representative of original scenario $j$ and let $e_j=d(j,\pi(j))$. Mean and upper-tail CVaR are monotone and subadditive. For finite distributions, CVaR is the maximum weighted average over probability vectors with each coordinate capped by $w_j/(1-\alpha)$, which directly gives both properties. On the coupled original probability space,

$$
|F_D(x)-F_{\pi}(x)|\le \rho(e)=\Delta.
$$

The smoothness term cancels between distributions for the same plan. Apply the inequality first at the reduced optimizer and then at the original optimizer. Optimality on the reduced problem gives $F_D(\hat x)-F_D^*\le 2\Delta$ in exact arithmetic.

A second certificate uses the returned plan. Let $B_{\pi}$ be the reduced LP dual lower bound, and $s_j=D(\pi(j),j)$ be the **signed** switch from the original to its representative. Then $F_{\pi}(x)\le F_D(x)+\rho(s)$ for all feasible $x$. The nonnegative smoothness penalty also gives $F_D(x)\ge \rho(f)$. Hence

$$
F_D(\hat x)-F_D^* \le F_D(\hat x)-\max\left\{\rho(f),\, B_{\pi}-\rho(s)\right\}.
$$

The right side needs one full-cube evaluation of the candidate and no full LP. The interactive example also solves the full LP so the difference can be inspected.

## 6. Numerical contract and failure modes

The solver checks primal feasibility, sign conventions, stationarity, complementarity, absolute duality gap, worst omitted cut and direct repricing. A numerical residual above `2e-6` rejects the solve. The planner includes the observed maximum residual in its acceptance rule. These are floating-point checks, not interval-arithmetic proofs of numerical feasibility. The theoretical inequalities assume exact arithmetic.

A small certified gap controls approximation of one **input distribution**. Examples of issues outside its scope include unseen weather shifts, heterogeneous job efficiency, nonpreemptible jobs, queueing overhead, integer GPU placement and cross-day power coupling. A different dispatch objective needs its own sensitivity analysis.
