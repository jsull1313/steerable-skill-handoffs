# One skill, two possible handoffs

A plunger lifts a red block off a delivery target. The reward arrives as soon as the target is clear. A second later, someone asks for the blue cube. Where did the plunger leave red? Two executions that earned exactly the same reward can leave very different problems for the next skill.

We study whether a reusable skill can supply the execution a successor needs **from the scene actually in front of it**. The tabletop gives us two possible completions, a physical test of which handoff each supports, and only two independent starting coordinates. That makes it possible to inspect an entire policy one starting scene at a time.

**Reading order** · [1. The handoff problem](#1-a-tabletop-with-two-independent-starting-coordinates) · [2. Sampling from one start](#2-how-many-rollouts-buy-a-handoff) · [3. Conditional diversity](#3-a-fair-coin-where) · [4. Objectives and generalizations](objectives.md) · [5. Training and evidence](experiments.md).

## 1. A tabletop with two independent starting coordinates

The green target occupies the center of a one-dimensional tabletop. A tall red block starts on top of it. A small blue cube stands on one side. A yellow cube stands the same distance away on the other. Overhead, a suction plunger can travel horizontally, descend, grip an object, raise it, carry it and release it.

![Four resets of the mirrored simulator with different cube and plunger positions](../figures/environment/mirrored-starts.png)

*Each panel is a simulator reset. Read the scene by locating blue and then the cup. Moving blue changes both cubes’ starting positions. Moving the cup changes neither cube.*

At each decision the controller outputs two numbers in $[-1,1]$.

| Control | What the simulator does |
| --- | --- |
| Horizontal | Negative moves the cup left, positive moves it right, and zero holds position. Magnitude scales the displacement up to 0.03125 in stage coordinates. A held block moves with the cup. Walls and solid objects constrain movement. |
| Suction | When the mechanism is idle, positive starts pickup with an empty cup and negative starts release with a loaded cup. Zero leaves the pump idle. An inapplicable sign has no effect. Once started, a stroke takes two decisions down and two up. Horizontal commands remain available during the stroke. |

Each skill designates the object that can be picked up. The cup must fit wholly over its top. The height of the raised cup is fixed. The tall red block cannot pass over a small cube when carried. Conversely, a carried small cube cannot clear a parked red block. There is no action for pushing an idle block aside. Each skill has 200 decisions to reach its own goal. [Geometry, observations and Gymnasium interface](../docs/environment.md)

A start is $s=(b,h)$, where $b$ is the signed horizontal blue center and $h$ is the signed **horizontal** plunger center. Yellow starts at $-b$. Red and the target start at zero. We allow $0.32 \leq |b| \leq 0.95$ and $-0.93 \leq h \leq 0.93$. That leaves room for an A completion on either side even at the innermost blue positions. A grid selects discrete coordinate values from these intervals. The continuous version samples locations directly in them. They describe the same two-dimensional starting geometry.

| Skill | Goal | State handed to the successor |
| --- | --- | --- |
| A · Clear red | Release red wholly to either side of the green target and complete the upward stroke. Left and right earn the same reward. | The final positions of the cup and all three objects. |
| B · Deliver blue | From A’s terminal scene, release blue wholly inside the green target. | Blue occupies the target. |
| C · Deliver yellow | From A’s terminal scene, release yellow wholly inside the green target. | Yellow occupies the target. |

Take the scene $b=+0.59,\ h=-0.63$. Blue starts on the right. If A parks red on the **left**, blue has a clear route and yellow encounters red. If A parks red on the **right**, yellow has a clear route and blue encounters red. Each row below begins at that same reset. The two successor columns independently continue the physical A end state in that row.

![Simulator frames showing both red placements followed by delivery or collision for each requested cube](figures/handoffs.png)

*The delivered frames follow pickup, transport and release. The blocked frames show the first transport collision with red. Reversing the cube colors’ starting sides reverses which request needs a left completion. The simulator tests exercise both orientations.* [Handoff tests](../tests/test_mirrored.py)

The starting coordinates tell us what would work **if we knew the request**. They do not tell us whether the next request will be B or C. A general-purpose A receives the scene with both successor-request flags set to zero. We want to train it once, then let a steering procedure use the request when choosing an execution. This gives a concrete distinction between executing A successfully and making the right A execution available.

## 2. How many rollouts buy a handoff?

Keep the scene fixed, keep blue on the right, and suppose every A rollout clears the target. Write $p$ for the chance that A parks red on the right. An always-right policy succeeds at A every time. Asked for blue, it can generate a million candidates and every one will block B. A 90%-right policy has a 10% chance to give B what it needs on any one draw. Four independent tries miss B only if all four park red on the right. That event has probability $0.9^4$.

| Policy at this start | Blue available in 1 draw | Blue available in 4 | Yellow available in 4 | Either request, averaged equally, in 4 |
| --- | ---: | ---: | ---: | ---: |
| Always right | 0% | 0% | 100% | 50% |
| 90% right | 10% | 34.39% | 99.99% | 67.19% |
| 50% right | 50% | 93.75% | 93.75% | 93.75% |

For $N$ independent rollouts from the same reset, B is available with probability $1-p^N$ and C with probability $1-(1-p)^N$. With equally likely requests at this start, the mean is

$$
J_N(p)=1-\tfrac12\big[p^N+(1-p)^N\big].
$$

For $N>1$ the two powers have a strictly convex sum symmetric about $1/2$. Its minimum occurs at $p=1/2$. A fair policy gives each request probability $1-2^{-N}$ of finding at least one compatible candidate. With one draw, the average is exactly $1/2$ for **every** policy. Balance already helps the worse-served request, and its advantage in the average appears on the second draw. If blue is the only request we will ever receive at this start, always clearing left is optimal. Equal demand for the two possible successors is what gives local balance its role here.

![Handoff availability versus candidate budget for one known blue request and for equally likely requests](figures/handoff-availability.png)

This calculation measures whether the candidate set **contains** a compatible handoff. It assumes independent candidates from an identical reset and a selector that can recognize a hit. It applies to candidate plans that can be evaluated before committing, or to a resettable simulator. The realized end-to-end rate also depends on the selector, the ability to execute its choice and the successor controller. The blocked and delivered examples above use scripted actions. The measured learning experiments below score A’s motor behavior.

## 3. A fair coin where?

Suppose a policy goes left in exactly half the logged episodes. A collaborator picks a particular reset and asks for the opposite of the previous run. What chance do we have? The log total cannot answer that. We need $p(s)=P(R\mid s,\ A\text{ succeeded})$. In the six analytical policies below, every rollout succeeds so we can inspect direction alone.

![Six per-start direction heatmaps, ranging from always-left to fair at every start](figures/conditional-policies.png)

*Each colored cell is one of the 30 × 32 starts. Columns vary the blue center. Rows vary the horizontal plunger center. Blue shading means a low probability of clearing right, rust a high probability, and cream a fair split. Gray is the excluded central band. These are specified probabilities, so a solid-color patch carries no rollout estimation noise.*

The top row holds the distribution constant over the table. In the lower left, a cup starting on the left clears right 10% of the time, while a cup starting on the right clears right 90% of the time. In the middle, each cell has a single possible direction. Its neighbor has the opposite direction. In the lower right **every** cell admits both directions with equal probability. Under equal weighting of these starts, all three bottom panels have exactly the same pooled 50/50 split.

Now hold one checkerboard cell fixed. For one request the first draw necessarily works. For the other, every draw fails. Averaging over the two requests gives $(1+0)/2=1/2$ after one draw, four draws or a thousand. By comparison, the plunger-dependent policy gives a mean of 67.19% at four draws, and the fair-everywhere policy gives 93.75%. At every budget above one their ordering is the same. Scattering both colors finely across the map can hide complete local determinism from a pooled histogram.

Formally, if $\mu$ is the test distribution over starts, the experiment scores $\mathbb E_{s\sim\mu}[J_N(p(s))]$. Substituting the pooled $\mathbb E_s[p(s)]$ before raising to the $N$th power changes the question. For $N>1$, concavity makes that substitution optimistic whenever $p(s)$ varies on the evaluated support under our equal-success assumptions. When success rates also vary, pooling successful episodes additionally upweights the easier starts. A repeated-reset heatmap exposes both effects by recording left, right and failure separately.

What should we train? The finite-budget score tells us whether a particular steering protocol has a chance. Variance, entropy, expected waiting time and KL give different answers to *how far* a distribution is from the one we want. Their agreement in the binary case has precise limits. [Compare the objectives and extend the math](objectives.md) · [Continue to the learning experiments](experiments.md)
