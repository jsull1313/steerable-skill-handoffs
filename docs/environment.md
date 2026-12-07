# The tabletop plunger

## Mirrored handoff environment

In this version, red starts on the green target. Blue occupies the former purple cube’s position. Yellow has the same size and starts equally far from the target on the opposite side. The signed blue center and the horizontal plunger position are the two independent reset coordinates. You can supply continuous coordinates in the original feasible bands or let the environment draw from the 960-scene grid.

![Four simulator resets showing the green target and mirrored blue and yellow cubes](../figures/environment/mirrored-starts.png)

**Task A** clears red to either side. Both small cubes are solid and stay on the table during A. After a successful placement, call `begin_handoff("B")` to place blue on the target or `begin_handoff("C")` to place yellow. The successor starts with the plunger and all three boxes exactly where A left them, with its own 200-decision budget. It can pick up only the requested cube. Delivery succeeds when that cube is released wholly inside the green target and the plunger finishes its upward stroke. The parked red box can obstruct the carry path.

```python
from plunger_bc import MirroredPlungerEnv, MirroredScene

with MirroredPlungerEnv() as env:
    obs, info = env.reset(options={"scene": MirroredScene(blue=0.32, plunger=-0.63)})
    frame = env.render()  # RGB frame, yellow at -0.32
```

During Task A the first 26 observation entries and first 23 reset-descriptor entries follow the original format, with blue in the former purple slot. Yellow’s reset position is exactly recoverable from blue’s. The full observation has 33 entries and the descriptor has 30. Seven appended entries describe yellow’s rectangle, whether it is held, and the B and C request flags. Both request flags are zero during A. During B or C the requested cube can move away from its reset position. The observation reports the actual positions of both cubes.

To recreate the screenshots or animate two Task A expert placements, run these commands from the checkout.

```sh
uv run plunger-bc mirrored-starts --output outputs/mirrored-starts.png
uv run plunger-bc demo --mirrored --output outputs/mirrored-placements.gif
```

## Original one-cube benchmark

The red box starts centered on the lavender target. The purple square is a stationary obstacle. An episode succeeds when the red box is released entirely to one side of the target and the plunger has completed its upward stroke. A red edge may sit flush with the target. Either successful side earns the same reward.

![Physical layout, allowed center positions and the two-dimensional grid](../figures/environment/starting-grid.png)

### Geometry and starting scenes

All dimensions below use the horizontal stage scale with walls at −1 and +1. Heights are measured from the tabletop. On a scene map the horizontal axis is the initial purple-box center and the vertical axis is the initial **horizontal** plunger position.

| Quantity | Value |
| --- | --- |
| Target | Width 0.25, centered at 0 |
| Red box | Width 0.10, height 0.25, initially centered at 0 |
| Purple box | Width 0.10, height 0.10 |
| Raised gripping point | 0.30 above the tabletop |
| Suction cup | Diameter 0.075, with the full width supported at pickup |
| Purple starting centers | 15 on each side, from 0.320 to 0.950 in magnitude, at spacing 0.045 |
| Plunger starting centers | 32 evenly spaced from −0.930 to +0.930, at spacing 0.060 |

At full lift the bottom of the red box is 0.05 above the tabletop. The purple box is 0.10 tall, so the red box cannot pass over it. A same-side landing first fits when the purple center is 0.275 from the stage center. The measured grid begins at 0.320, giving the red center 0.045 of same-side landing room at the innermost points. The two position axes give 960 grid scenes, all with both placements reachable.

### Controls and state

The environment accepts a two-value action in `[-1, 1]`. The first component sets horizontal displacement, up to 0.03125 stage units per decision. A positive second component starts pickup when empty. A negative component starts release when holding. A vertical cycle takes two downward and two upward decisions, and horizontal commands continue to operate during the cycle. The simulator checks swept geometry for collisions. Pickup additionally requires the whole suction cup to lie above the red box.

The Gymnasium observation contains 26 numbers. The first 15 encode the plunger and box geometry, holding flags, raised height, ceiling, and target bounds. Three task features give signed plunger-to-box offset, signed box-to-target offset, and remaining time. The final eight encode the vertical cycle. The diffusion policy also receives a normalized 23-value physical descriptor captured at reset. Images are for visualization. The goal-only reward is 1 on a successful placement and 0 otherwise. The 200-decision deadline ends the finite-horizon task with reward 0 and sets `info["horizon_reached"]` if unsuccessful.

```python
import numpy as np
from plunger_bc import PlungerEnv, Scene
from plunger_bc.expert import expert_episode

with PlungerEnv() as env:
    scene = Scene(purple=0.59, plunger=-0.51)
    obs, info = env.reset(options={"scene": scene})
    rgb = env.render()
    observations, actions, initial_state, final_obs = expert_episode(
        env, scene, side=-1, rng=np.random.default_rng(146)
    )
    assert env.success() and env.red_clear_side() == "left"
```

A reset without a supplied scene samples uniformly from the grid. Explicit scenes can use continuous coordinates between the legal endpoints, as in the held-out evaluation. Internally the simulator uses a positive coordinate system of width 1.6 to preserve the published observation vectors. The `Scene` interface and all scene plots use the −1 to +1 scale.

### A cloned policy in the same scene

The two trajectories below come from the same 50/50 clone trained with 50 demonstrations per scene for 60,000 updates. The only change is the sampling seed. For this illustration we selected the first successful sample on each side. Frequencies in the experiment tables use all attempts.

![Two sampled trajectories from the same trained diffusion policy](../figures/environment/cloned-placements.gif)
