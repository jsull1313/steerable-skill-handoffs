# 4. What should a distribution of completions be worth?

Fix a start $s$. Let $a=P(A\text{ succeeds}\mid s)$ and $p=P(R\mid s,A\text{ succeeds})$. The masses per attempted trajectory are $m_R=ap$, $m_L=a(1-p)$ and $m_F=1-a$. Let $w_j(s)$ be the chance the next request requires completion $j$ at that start. In the running example, $w_L=w_R=1/2$. Take the expectation over starts **after** scoring each start. Averaging cellwise scores preserves the distinction between the checkerboard and a fair coin.

### Five readings of the same binary policy

| Question at a fixed start | Quantity for equal requests | Units and behavior |
| --- | --- | --- |
| How often can a selector find a requested success within $N$ candidates? | $J_N=1-\tfrac12[(1-m_L)^N+(1-m_R)^N]$ | Probability per request. Finite even when a mode is absent. Depends on deployment budget. |
| How much useful variation survives conditioning on the start and success? | $V=p(1-p)$ | Variance of the indicator for a right completion. Lucas’s useful-variance formulation gives 0 at either endpoint and $1/4$ at balance. |
| How uncertain is the direction of a successful completion? | $H=-p\log p-(1-p)\log(1-p)$ | Nats, using natural logs and $0\log0=0$. Maximum $\log 2$. |
| How many complete attempts until the first compatible success? | $\mathbb E[T]=\tfrac12(1/m_R+1/m_L)$ | Attempts, including the successful attempt. Infinite if either requested mode has zero mass. |
| What log penalty does the target assign the policy? | $D_{\mathrm{KL}}(Q\Vert P)=-\log a-\tfrac12\log[4p(1-p)]$ | Nats above a perfectly successful fair policy. Infinite if a requested mode is absent. |

Lucas’s proposal distinguishes a measurable deployment score, $J_N$, from the diagnostic $V$. For a Bernoulli completion feature, $\mathbb E[g^2]=\mathbb E[g]=p$, which gives $V=p-p^2$. At full success $J_2=1/2+V$. For $N>2$ the curves differ. Conditional entropy has derivative $\log[(1-p)/p]$. Both $V$ and $H$ increase up to the fair point and then decrease symmetrically. Each ignores failures by conditioning on success. If there are no successes at a start, report conditional diversity there as undefined.

For waiting time, fix the request first and keep it fixed. The first compatible attempt has a geometric distribution with mean $1/m_j$. Choosing a new random request on every retry gives a different experiment. At perfect success, the average waiting time is $1/[2p(1-p)]$. It is two attempts at balance, about 5.56 attempts at 90/10, and ten attempts for the rare direction alone. At a checkerboard cell half the requests have infinite waiting time.

For the KL row, order the outcomes as left, right and failure. The desired law is $Q=(1/2,1/2,0)$ and the policy law is $P=(a(1-p),ap,1-a)$. The KL direction matters. Minimizing **target-to-policy** KL is equivalent to maximizing the target-weighted log probability of producing each requested success. The loss increases by $-\log a$ as attempts fail. If the only law we compare is direction conditional on success, remove that term and report $a$ separately. Reversing the direction on the two successful buckets gives $D_{\mathrm{KL}}(P_{\rm side}\Vert U)=\log 2-H(P_{\rm side})$. Its endpoint cost is finite. Reversing the full three-outcome divergence would instead assign infinite cost to any failure because the target gives failure zero mass.

At a fixed positive $a$, equally likely requests and $N\ge2$, **all five criteria select $p=1/2$**. They weight departures differently. With $a=1$, the following scores illustrate what changes as the rare outcome vanishes.

| Right share | $J_4$ (higher) | Useful variance (higher) | Entropy in nats (higher) | Mean attempts (lower) | Target-to-policy KL in nats (lower) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.9375 | 0.250 | 0.693 | 2 | 0 |
| 0.90 | 0.6719 | 0.090 | 0.325 | 5.56 | 0.511 |
| 1.00 | 0.5000 | 0 | 0 | ∞ | ∞ |

For training, our reference objective is target-to-policy KL on the successful outcome masses. It specifies the desired mix at each start, charges for failed attempts, and makes the cost of dropping a required handoff explicit. Lucas’s target-weighted $\sum_j w_j\log m_j$ has exactly this data term up to a constant. His adaptation proposal also controls drift from the starting policy and can impose a floor on success. Those constraints can change the fitted optimum. For evaluation, report success, the per-start direction maps and a finite-budget $J_N$ with the intended request distribution. A mathematical optimum for the distribution does not guarantee that optimizing a motor network will reach it. The BC studies evaluate their learned distributions empirically. Most report RMS error in percentage points, which is directly interpretable even with sparse rollout counts.

### If requests have different frequencies

Suppose $a=1$ and the next request needs right with probability $w$. The finite-budget score becomes

$$
w[1-(1-p)^N]+(1-w)[1-p^N].
$$

For $0<w<1$ and $N>1$, setting the derivative to zero gives $w(1-p)^{N-1}=(1-w)p^{N-1}$. Thus the optimal right share is $w^{1/(N-1)}/[w^{1/(N-1)}+(1-w)^{1/(N-1)}]$. The waiting-time criterion instead selects $\sqrt w/(\sqrt w+\sqrt{1-w})$, and target-to-policy KL selects $w$. Uniform demand makes them agree in our benchmark. A particular application may favor one of these objectives for a reason visible in its retry budget or costs.

### Three buckets, then any finite number

Imagine an environment with three distinct clearance routes, each useful for a different request. Let the conditional successful proportions be $\mathbf p=(1/2,1/2,0)$, take $a=1$, and request each route with probability $1/3$. The finite-budget success rate is $\tfrac23(1-2^{-N})$ and can never exceed two thirds. The entropy is $\log 2$, while target-to-policy KL and expected waiting time are infinite. A uniform three-way policy instead achieves $1-(2/3)^N$, has entropy $\log 3$, and needs three attempts on average. At four draws these two availability scores are 62.5% and 80.25%.

For $K$ mutually exclusive buckets, give each a conditional probability $p_j$, mass $m_j=ap_j$, and demand weight $w_j$ with $\sum_j w_j=1$. Then

$$
J_N=\sum_j w_j[1-(1-m_j)^N],\qquad
\mathbb E[T]=\sum_{j:w_j>0}\frac{w_j}{m_j},
$$

$$
H=-\sum_jp_j\log p_j,\qquad
D_{\mathrm{KL}}(Q\Vert P)=-\log a+\sum_{j:w_j>0}w_j\log\frac{w_j}{p_j}.
$$

At fixed positive success and equal demand, concavity of $1-(1-m)^N$ for $N>1$, convexity of $1/m$, and the entropy and KL extrema all select $p_j=1/K$. A symmetric extension of useful variance represents each category by its own unit vector. Its covariance has trace $1-\sum_j p_j^2$, the probability that two independent successful draws differ. In the binary case this equals $2p(1-p)$. Encoding three unordered buckets as scalar values such as $-1,0,+1$ makes the answer depend on the assigned distances. For example, equal mass on the two endpoints gives larger scalar variance than equal mass on all three and never supplies the middle request. This is why the individual $m_j$ carry more information than a single spread statistic.

### Continuous outcomes require a definition of a hit

Suppose the successor requests a precise red landing position $y$ instead of a side. For an ordinary continuous density, hitting one exact coordinate has probability zero. Give the successor a physical acceptance set $B(y)$, such as all landings within a tolerance of $y$ that leave its route clear. Let $P_s$ be the **conditional-on-success** law of landings at $s$, and $\nu_s$ the distribution of requests. One attempt is compatible with probability $m_s(y)=a(s)P_s(B(y))$. Integrating over requests gives the finite-budget and waiting-time scores.

$$
J_N(s)=\int [1-(1-m_s(y))^N]\,d\nu_s(y),\qquad
\mathbb E[T\mid s]=\int \frac{1}{m_s(y)}\,d\nu_s(y).
$$

Overlapping tolerance regions, table boundaries and unequal demand can all change which density is best. For a desired successful **outcome** density $q_s$ and a learned density $f_s$ relative to the same reference measure, the target-to-policy loss is $-\log a(s)+\int q_s\log(q_s/f_s)$. Missing target support incurs infinite loss. Differential entropy depends on the coordinate and base measure. On a bounded interval it is maximized by the uniform density in the chosen coordinate. Ordinary position variance can instead favor mass at the endpoints. The binary agreement therefore has no universal continuous counterpart.

Our experiment takes a simpler step into continuity. It lets **starts** range continuously while the scored **outcome** remains left, right or failure. We can still use the exact binary formulas at a fixed reset. Estimating how the policy varies between observed resets becomes a statistical problem. [How the grid and continuous studies address it](experiments.md)
