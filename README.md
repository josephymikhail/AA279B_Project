# AA279B Project: Surveillance of a Target Satellite

One satellite (the **chaser**) flies in a loop around another satellite (the **target**) and takes pictures of it. This project works out which loops give the best pictures, which loops are safe, and how much fuel it takes to fly them.

| File | What it does |
|---|---|
| `leo_nmc.py` | Simulates both satellites in Basilisk, including the effect of Earth's flattening (J2) |
| `RelOrbitMaintenance.py` | Fires the chaser's thrusters to keep it on the chosen loop |
| `coverage_model/coverage.py` | Scores how well a loop lets the chaser see the target (explained below) |
| `coverage_model/validate_coverage.py` | Checks that the coverage model behaves correctly and makes `coverage_model/coverage_validation.png` |
| `candidates.py` | Builds the list of safe loops the planner can choose from (explained below) |
| `cost.py` | Estimates how much fuel (Δv) it takes to move to a loop and to stay on it (explained below) |
| `planner.py` | Picks the one loop that sees the most for the least fuel (explained below) |
| `visualizations/` | Interactive plots of the loop shapes |

---

## The coverage model (`coverage_model/coverage.py`)

### What question does it answer?

> "If the chaser flies this loop for this long, how much of the target has it seen, and how well?"

It gives back a score, so different loops can be compared. Later, the planner will use this score to pick loops.

### The picture to keep in mind

Imagine standing on the target and looking out. From there, the chaser traces a closed loop around you once per orbit (about 95 minutes). The loop is usually an ellipse twice as long front-to-back as it is up-and-down, and it can also swing side to side. The size, tilt and timing of the loop are set by six numbers called the **relative orbital elements** (ROE). `coverage.py` turns those six numbers into the chaser's position at each moment.

Directions are always measured from the target:
- **R (radial):** up, away from Earth (+R) or down toward Earth (−R)
- **T (along-track):** forward in the direction of travel (+T) or backward (−T)
- **N (cross-track):** out to the side, perpendicular to the orbit (+N or −N)

### Step 1: Turn the target into points

The target is a **2 m × 2 m × 2 m cube**. Each of its six faces is covered with an 8 × 8 grid of dots, giving 384 dots in total. Each dot is a spot we want to photograph. Each dot knows:
- where it is on the cube
- which way its face points
- how important it is. The bottom face (the one pointing at Earth, −R) counts **double**, and every other face counts once.

We assume the target always keeps the same face pointing at Earth, like most real satellites do. So the cube does not spin relative to the chaser's loop.

### Step 2: Work out where the chaser is

For each moment in time (we use 96 moments per orbit, about one picture per minute), the six ROE numbers give the chaser's position relative to the target.

### Step 3: Decide which dots are visible

A dot counts as **seen** in a picture only if all of these are true:

| # | Rule | Why |
|---|---|---|
| 1 | The dot's face points toward the chaser | You can't see the back of a box |
| 2 | The chaser is within **10 km** | Beyond that the picture is too blurry to be useful |
| 3 | The dot's face is lit by the sun | A face in its own shadow comes out black |
| 4 | The target is not in Earth's shadow | For about a third of each orbit the target is on the night side of Earth and everything is dark |
| 5 | The camera is not pointed within **30°** of the sun | Looking toward the sun blinds the camera (like taking a photo into the sun) |
| 6 | *(optional)* The picture is **sharp enough** | Set with `gsd_max`, see below |

Rules 1 and 2 come from the Nakka et al. paper. Rules 3–5 are the **sun model** we added, because for real surveillance lighting matters a lot. The sun rules are optional: if you don't give `coverage.py` a sun, it only uses rules 1 and 2.

**Rule 6, the sharpness requirement.** Each pixel of the camera covers a patch of the target, and the further away the chaser is, the bigger that patch. Its size is called the **GSD** (ground sample distance): GSD = distance × IFOV, where IFOV is how wide one pixel looks (we assume 10 µrad, a good telescope camera). If you pass `gsd_max`, a picture only counts when its GSD is at least that sharp. The planner uses `gsd_max = 0.03` (3 cm per pixel), which means the chaser has to be **within 3 km**. Without `gsd_max`, any picture within the 10 km range counts.

### Step 4: Score how good each picture is

A closer picture is a sharper picture. Each time a dot is seen, it earns points equal to **1 / (distance)²**, so a picture from 5 km is worth four times as much as one from 10 km.

Points add up over time. A dot photographed many times from close up builds up a lot of points, and a dot never seen stays at zero.

### Step 5: Turn the points into scores

We report two numbers:

**1. Percent seen:** the share of the 384 dots that have been seen at least once. It's easy to understand, but it stops changing once every reachable dot has been seen.

**2. Remaining uncertainty (H):** this is Nakka's score. Think of it as "how much we still don't know about the target." Every dot starts with some uncertainty, and each picture of it shrinks that uncertainty. Close pictures shrink it more, and further pictures keep shrinking it, but each one helps less than the last. The score adds up the leftover uncertainty of all dots, with the bottom face counting double.

We usually show it as **H / H0**, where H0 is the value before any pictures:
- **1** means nothing has been seen yet
- **0** means everything has been seen perfectly
- **lower is better**

A useful way to read it: one picture of a dot from the range limit (10 km, or 3 km with the sharpness rule) cuts that dot's uncertainty in half.

### How the sun is modelled (in simple terms)

The sun is so far away that, over a day, it effectively sits still in space. But the target is going around Earth, so from the target's point of view **the sun circles around it once per orbit**, like the sun rising and setting.

Our orbit is **sun-synchronous**: it is chosen so that the target always crosses the equator at the same local time on the ground. We use **10:30 am**, which is typical for Earth-imaging satellites. This keeps the lighting the same every orbit, so it can be described by just two numbers:
- **β (beta), the sun's height above the orbit's plane.** For our orbit it's about −22°, meaning the sun is always a bit off to the −N side.
- **The sun's timing in the orbit:** where in each loop the target is at "local noon."

`Sun.from_ltan(10.5)` works out both numbers from the 10:30 crossing time. Earth's shadow is modelled as a simple cylinder behind Earth. The target is in it for **37%** of every orbit.

### What we've learned so far

1. **Timing matters as much as shape.** With the sun included, two loops of the same size and shape can score very differently depending on *where* the chaser is when the target is lit. If the chaser is on the sunny side of the target, it sees lit faces. If it's on the dark side, it sees mostly shadow. In one test, the same loop saw **83%** of the target with good timing and only **17%** with bad timing. The default timing in `leo_nmc.py` (φ = 0) happens to be the bad one.

2. **The same loop sees the same faces every orbit.** The chaser goes around the target once per orbit, and so does the sun. So the lighting angle from the chaser repeats exactly each orbit. Coverage stops improving after the first orbit, and the only way to see new faces is to **move to a different loop**. This is why the planner (next phase) will switch loops over time.

3. **One face is never lit.** Because the sun always stays on the −N side, the +N face is always in its own shadow. No loop can see more than about **83%** of the cube in this setup. That is a real limit of this orbit, not a bug. Changing the season doesn't fix it: for a 10:30 orbit the sun stays on the −N side all year (only its angle changes, from about −17° to −30°). And since +N and −N face opposite ways, at any moment at most one of them can be lit.

4. **Big loops can be too far away.** The loop from Case 2 in `leo_nmc.py` (10 km by 20 km) never comes within the 10 km camera range during sunlight, so it scores zero. Loops need to be roughly 5 km or smaller to stay in range.

### What is *not* included (on purpose, to keep it simple)

- **Earth's flattening (J2).** Over one day it only turns the loop by a few degrees, so it is ignored when scoring. It *is* included in the full Basilisk simulation.
- **Camera pointing.** We assume the camera always points straight at the target.
- **Shadows the target casts on itself.** These can't happen on a cube, but would matter if solar panels were added.
- **Season.** The default is the March/September equinox. Other seasons can be set with `sun_decl_deg` in `Sun.from_ltan`.

### How to use it

Run this from the project root folder:

```python
from coverage_model import CubeTarget, Sun, trajectory, score, orbit_samples
from leo_nmc import make_roe

target = CubeTarget(size=2.0)                  # 2 m cube, bottom face counts double
sun    = Sun.from_ltan(10.5)                   # 10:30 sun-synchronous orbit
u      = orbit_samples(n_orbits=15)            # one day, one picture per minute

roe = make_roe(A=4e3, B=3e3, phi_deg=177, theta_deg=177)   # loop size (m) and timing (deg)
res = score(trajectory(roe, u), target, r_max=10e3, sun=sun, u=u)   # add gsd_max=0.03 for the 3 km rule

print(res["pct"][-1])      # fraction of dots seen by the end
print(res["H_norm"][-1])   # remaining uncertainty, 1 = nothing seen, 0 = perfect
print(res["face_pct"])     # fraction seen on each face
```

To continue scoring from where a previous run left off (for example, after switching loops), pass the earlier result back in with `prior_info=res["info"]`.

Run the checks and make the summary figure with:

```bash
python coverage_model/validate_coverage.py
```

---

## Candidate loops (`candidates.py`)

This builds the menu of loops the planner chooses from. Every loop on it is **safe**.

**What "safe" means.** Seen from behind (looking along the direction of travel), the chaser moves up/down and side to side. Its forward/back distance can't be trusted, because small errors make the loop slowly slide forward or backward. So the chaser must never be lined up directly in front of or behind the target. In that end-on view, the loop has to go *around* the target with at least **1 km** to spare.

**Step 1: pick safe shapes.** Three numbers decide whether a loop is safe:
- **A**: how far the chaser goes up/down
- **B**: how far it swings side to side
- **gap**: the timing offset between those two motions. Near 0° or 180° the loop circles the target. At 90° it passes straight through it.

The script tries a grid of A, B and gap values and keeps only those whose closest approach is at least 1 km (D'Amico's e/i-separation formula).

**Step 2: add the free knobs.** For each safe shape, it tries many values of:
- **φ**: where the chaser is on the loop when the sun is up
- **δλ**: sliding the whole loop forward/back

Neither changes the shape, so every result stays safe. They do change what the chaser can see, which is why they are kept.

```python
from candidates import generate
c = generate()            # dict: c["roe"] is (K, 6), plus A, B, gap, phi, theta, dlam, sep
```

With the default grid, 436 of 720 shapes are safe, giving 10,464 candidate loops. Run `python candidates.py` to check the safety formula against the actual trajectory and print these counts.

---

## Fuel cost (`cost.py`)

### What question does it answer?

> "How much fuel would it take to fly this loop?"

The planner has to compare thousands of loops, so it needs a fuel number for each one **instantly**, without running the full Basilisk simulation. `cost.py` gives that number with a short formula.

Fuel is measured as **Δv** (delta-v, in m/s): the total change in speed the thrusters have to give the chaser. More Δv means more fuel burned.

### The two kinds of cost

**1. Moving to a new loop (`transfer_dv`).** Going from the loop the chaser is on now to a different one. The more different the two loops are, the more it costs. Moving the loop forward/back is cheap, changing its size costs more, and shifting its timing on the loop (φ) is the most expensive.

**2. Staying on a loop (`maintenance_dv`).** Even if the chaser never changes loops, Earth's flattening (J2) slowly twists the loop out of shape, a few degrees per day. The thrusters have to keep nudging it back. This costs a little fuel every day, and more for bigger loops.

| Example (4 km × 3 km loop) | Δv |
|---|---|
| Stay on it for a day (side-to-side motion timed with θ = 90°) | 0.14 m/s |
| Stay on it for a day (θ = 0°, which J2 twists faster) | 0.57 m/s |
| Slide it 2 km forward | 0.1 m/s |
| Grow it to 6 km | 1.2 m/s |
| Shift its timing by 90° | 7.8 m/s |

### How it relates to the controller

`RelOrbitMaintenance.py` is what actually fires the thrusters in the simulation. `cost.py` uses the **same equations** (from the Chernick & D'Amico paper) to *predict* how much the controller will spend, before it flies. The prediction is the smallest possible Δv (a "lower bound"), so the real controller will spend that much or a little more. Comparing the two is one of the final checks.

```python
from cost import transfer_dv, maintenance_dv
dv_move = transfer_dv(roe_now, roe_candidates, a, i)            # one number per candidate (m/s)
dv_stay = maintenance_dv(roe_candidates, a, i, n_windows=7)     # 7 two-orbit windows ≈ 1 day
```

Run `python cost.py` to print the examples above.

---


## The planner (`planner.py`)

### What question does it answer?

> "Starting from where the chaser is now, which single loop should it fly to see the most of the target for the least fuel?"

It puts the other pieces together:

```
candidates.py  →  the menu of safe loops
coverage.py    →  how much each loop would let the chaser see
cost.py        →  how much fuel each loop would cost
planner.py     →  picks the best one
```

### How it decides

The planner looks at every safe loop, plus "stay where I am", and gives each one a score for the whole mission (default one day, 15 orbits):

> **score = how much information it gains − λ × fuel it costs**

- **Information gained** is the drop in the uncertainty H/H0 (see the coverage section) from flying that loop for the mission.
- **Fuel** is the cost of moving to the loop plus the cost of staying on it for the rest of the mission.
- **λ (lambda)** is a dial that says how much you care about fuel. λ = 0 means fuel is free, so just get the best pictures. A big λ means fuel is precious, so only move if it's really worth it.

It picks the loop with the best score. Only one loop is picked because one good loop already sees everything that can be seen (see "What we've learned so far"), so switching again later wouldn't help.

Two simplifications keep it fast:
- Each loop sees the same thing every orbit, so each loop is scored for one orbit and that is multiplied by the number of orbits flown.
- While the chaser is moving to the new loop (the first 2 orbits) it isn't counted as seeing anything.

By default the planner uses the **sharpness rule** from the coverage section (`gsd_max = 0.03`, so pictures only count from within 3 km). Pass `gsd_max=None` to turn it off.

### What comes out

One loop (its six ROE numbers, plus its size and timing), with its fuel cost and how much of the target it sees. In the full simulation, that loop becomes the controller's target (`roe_des`).

```python
from planner import plan, describe
from candidates import make_roe

roe0 = make_roe(4e3, 3e3, 0, 0)       # where the chaser starts
res = plan(roe0, lam=0.05)            # one day, 500 km, 10:30 orbit by default
print(describe(res))
roe_des = res["roe"]                  # give this to RelOrbitMaintenance
```

Other target orbits are set with `a`, `i`, `ltan` (crossing time, hours) and `sun_decl_deg` (season). The first run takes about a minute because it scores all ~10,000 loops. To try other λ values for the same target orbit, pass `cands=res["cands"], info1=res["info1"]` back in to skip that step.

### What it finds

The chaser starts on a 4 km × 3 km loop with bad sun timing (φ = 0). With the 3 km sharpness rule, it sees **nothing** from there: every time a face is lit, the chaser is too far away. Only about 5% of the safe loops can reach the 83% maximum, and they are all the smallest ones (A = 2 km).

Over one day:

| λ (per m/s) | Fuel used | Seen | What it did |
|---|---|---|---|
| 0 | 6.0 m/s | 83% | Moves to the best loop (A = 2 km, B = 1 km), whatever it costs |
| 0.02 – 0.2 | 4.2 – 4.5 m/s | 83% | Moves to a slightly cheaper loop that is almost as good (A = 2 km, B = 2 km) |
| 0.25 | 1.7 m/s | 33% | Small, cheap move that fixes the timing only partly |
| 0.3 and up | 0.6 m/s | 0% | Not worth moving, stays put |

Each row is a **separate mission** with a different λ, not one mission getting worse. Together they show the trade-off: more fuel buys more coverage, up to the 83% limit.

What this shows:
- **Both size and timing matter.** The chaser has to shrink its loop to get close enough for sharp pictures *and* shift its timing so it is on the sunny side when the target is lit. That costs about 4 m/s.
- **Safety and sharpness pull against each other.** Safety says stay at least 1 km away, sharpness says get within 3 km. The best loops sit close to the safety limit.
- **It's close to all or nothing.** Getting a bit closer or fixing the timing a bit doesn't help much on its own, so the planner either pays for both or doesn't move.

**Other target orbits.** Same starting loop, λ = 0.05, sharpness rule on, all sun-synchronous:

| Target orbit | Chosen loop | Fuel used | Seen |
|---|---|---|---|
| 500 km, 10:30, March/Sept (default) | A = 2, B = 2 km, φ = 75° | 4.2 m/s | 83% |
| 500 km, 10:30, June | A = 2, B = 2 km, φ = 300° | 3.6 m/s | 83% |
| 500 km, 6:00 dawn-dusk | A = 2, B = 3 km, φ = 0° | 1.6 m/s | 83% |
| 500 km, 13:30 | A = 2, B = 2 km, φ = 285° | 4.3 m/s | 83% (+N lit instead of −N) |
| 400 km, 10:30 | same as 500 km | 4.3 m/s | 83% |
| 800 km, 10:30 | same as 500 km | 4.0 m/s | 83% |

Every case still reaches 83%, so the target orbit mostly changes the **fuel**, not the coverage:
- **The crossing time and season matter most,** because they decide where the sun is and so which timing (φ) is good. At dawn-dusk the starting timing (φ = 0) is already right, so the chaser only has to shrink its loop, which costs 1.6 m/s instead of about 4.
- **A 13:30 crossing is the mirror image of 10:30.** It costs the same, but the sun is on the other side, so +N is the lit face and −N is the dark one.
- **Altitude barely matters.** It changes the fuel by less than 10% and never changes which loop is picked.

Run `python planner.py` to print the chosen loop and the λ table.

---

## Results

Setup for everything below: target at 500 km in a 10:30 sun-synchronous orbit at the March/September equinox, 2 m cube, 3 km sharpness rule, one-day mission. Where fuel is quoted, the chaser starts on a 4 km × 3 km loop with φ = 0 and λ = 0.05.

### 1. Why 83% and not 100%

The cube has six faces and **one of them, +N, is never lit**. 5 of 6 faces is 83%.

In a 10:30 orbit the sun always sits about 22° off to the −N side of the orbit plane (β ≈ −22°). The +N face points away from it all the time, so it is permanently in its own shadow and never counts as seen. A different season doesn't help, because β stays negative all year for a 10:30 orbit (it only moves between about −17° and −30°). And since +N and −N face opposite ways, at any moment only one of them can be lit. At a 13:30 crossing the sun is on the other side, so +N is lit and −N is the dark one. Either way the ceiling is 83%.

### 2. The resolution requirement

A picture only counts if it is **sharp enough: 3 cm per pixel or better**. With the camera we assume (each pixel spans 10 µrad), the pixel size on the target is distance × 10 µrad, so 3 cm per pixel means the chaser must be **within 3 km** when it takes the picture. Before this rule, any lit picture within 10 km counted, and about 60% of loops could reach 83%. With it, only 5% can.

### 3. Why only 5% of loops reach 83%

Of the 10,464 safe loops, **506 (4.8%)** see all five lit faces. To get there a loop has to pass two tests.

**Test 1: small enough (A = 2 km).** The chaser's distance from the target never drops below A, the loop's up/down size, because the loop is an ellipse that is A tall and 2A long. So a loop with A = 3 km is never closer than 3.0 km. That is right at the limit, so at best it gets a sharp view of the top and bottom faces, and every loop with A of 3 km or more fails. Only the A = 2 km loops (1,728 of them) are left.

**Test 2: right timing (φ).** The hardest face is the **bottom (−R, Earth-facing) face**. The sun lights it only when it is below the target's horizon, which is the night half of the orbit. But for most of that half the target is in Earth's shadow. That leaves two short windows, just after sunset and just before sunrise, when the bottom face is lit. The chaser has to be **underneath the target, within 3 km, during one of those windows**. Where the chaser is on its loop at a given moment is set by φ. Only φ ≈ 75°–135° or 210°–285° puts it underneath at the right time. That's about 29% of the A = 2 km loops.

The size and gap also matter a little. A big side-to-side swing (B) or a gap near 90° adds cross-track distance right when the chaser is underneath, which can push it past 3 km.

### 4. Which loops can't reach 83%

| Group | Loops | Best they do | Why |
|---|---|---|---|
| A = 3 km or bigger | 8,736 (83%) | 33% at most, and 98% of them see **nothing** | Almost always more than 3 km away, so nothing is sharp enough. (Their closest approach to a face is 3.0 to 6.0 km. A few A = 3 km loops just touch 3 km over the top and bottom faces.) |
| A = 2 km, wrong timing | 1,222 (12%) | 0–67% | Close enough, but not underneath the target when the bottom face is lit. They miss most of the bottom face, and often parts of the top and front/back faces. |
| A = 2 km, right timing | **506 (5%)** | **83%** | Pass both tests |

In total, 8,715 loops (83%) see nothing at all. The starting loop (4 × 3 km, φ = 0) is one of them.

### 5. Of the 83% loops, which needs the least fuel, and why

All 506 see the same faces, so the only difference between them is fuel. It ranges from **4.2 m/s to 13.0 m/s** (median 7.9 m/s) for the day.

| Rank | Loop | Move | Hold for the day | Total |
|---|---|---|---|---|
| Cheapest | A = 2, B = 2 km, φ = 75°, θ = 30° | 3.96 m/s | 0.27 m/s | **4.24 m/s** |
| 2nd | A = 2, B = 2 km, φ = 285°, θ = 330° | 4.02 | 0.27 | 4.29 |
| Most expensive | A = 2, B = 6 km, φ = 225°, θ = 225° | 12.41 | 0.59 | 13.00 |

**Why the cheapest one wins:**
- **Almost all the cost is the move, not the holding.** Over one day the move costs about 4 m/s and holding about 0.3 m/s. So the best loop is simply the one *closest to where the chaser starts*.
- **The timing change is as small as it can be.** The chaser starts at φ = 0. The nearest edge of the allowed timing windows is φ = 75° (or 285°, which is −75°). Both are about the same distance, which is why the top two are mirror images.
- **The side-to-side motion barely changes.** The start has B = 3 km at θ = 0. The winner has B = 2 km at θ = 30°, only a small change. Keeping B = 3 km at the new timing would need a gap that fails the safety test, so B = 2 km is the closest safe option.
- **It sits right at the safety limit.** Its closest approach in the end-on view is 1.08 km, just above the 1 km rule. Cheap loops end up near the edge of what is allowed.

The expensive ones are far from the start in every way. They have a large side-to-side swing (B = 6 km instead of 3) and timing on the far side of the window (φ = 225° instead of near 0). Each of those costs several m/s.

**For a longer mission the answer would change.** The cheapest loops to *hold* have θ = 90° or 270° (cross-track motion that J2 doesn't twist, see the fuel section). They cost about 0.07 m/s/day instead of about 0.3. That doesn't matter over one day, but over a few weeks the holding cost would outweigh the one-time move, and those loops would win.
