# AA279B Project: Surveillance of a Target Satellite

One satellite (the **chaser**) flies in a loop around another satellite (the **target**) and takes pictures of it. This project works out which loops give the best pictures, which loops are safe, and how much fuel it takes to fly them.

| File | What it does |
|---|---|
| `leo_nmc.py` | Simulates both satellites in Basilisk, including the effect of Earth's flattening (J2) |
| `RelOrbitMaintenance.py` | Fires the chaser's thrusters to keep it on the chosen loop |
| `coverage/coverage.py` | Scores how well a loop lets the chaser see the target (explained below) |
| `coverage/validate_coverage.py` | Checks that the coverage model behaves correctly and makes `coverage/coverage_validation.png` |
| `candidates.py` | Builds the list of safe loops the planner can choose from (explained below) |
| `visualizations/` | Interactive plots of the loop shapes |

---

## The coverage model (`coverage/coverage.py`)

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

Rules 1 and 2 come from the Nakka et al. paper. Rules 3–5 are the **sun model** we added, because for real surveillance lighting matters a lot. The sun rules are optional: if you don't give `coverage.py` a sun, it only uses rules 1 and 2.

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

A useful way to read it: one picture of a dot from the 10 km limit cuts that dot's uncertainty in half.

### How the sun is modelled (in simple terms)

The sun is so far away that, over a day, it effectively sits still in space. But the target is going around Earth, so from the target's point of view **the sun circles around it once per orbit**, like the sun rising and setting.

Our orbit is **sun-synchronous**: it is chosen so that the target always crosses the equator at the same local time on the ground. We use **10:30 am**, which is typical for Earth-imaging satellites. This keeps the lighting the same every orbit, so it can be described by just two numbers:
- **β (beta), the sun's height above the orbit's plane.** For our orbit it's about −22°, meaning the sun is always a bit off to the −N side.
- **The sun's timing in the orbit:** where in each loop the target is at "local noon."

`Sun.from_ltan(10.5)` works out both numbers from the 10:30 crossing time. Earth's shadow is modelled as a simple cylinder behind Earth. The target is in it for **37%** of every orbit.

### What we've learned so far

1. **Timing matters as much as shape.** With the sun included, two loops of the same size and shape can score very differently depending on *where* the chaser is when the target is lit. If the chaser is on the sunny side of the target, it sees lit faces. If it's on the dark side, it sees mostly shadow. In one test, the same loop saw **83%** of the target with good timing and only **17%** with bad timing. The default timing in `leo_nmc.py` (φ = 0) happens to be the bad one.

2. **The same loop sees the same faces every orbit.** The chaser goes around the target once per orbit, and so does the sun. So the lighting angle from the chaser repeats exactly each orbit. Coverage stops improving after the first orbit, and the only way to see new faces is to **move to a different loop**. This is why the planner (next phase) will switch loops over time.

3. **One face is never lit.** Because the sun always stays on the −N side, the +N face is always in its own shadow. No loop can see more than about **83%** of the cube in this setup. That is a real limit of this orbit and season, not a bug.

4. **Big loops can be too far away.** The loop from Case 2 in `leo_nmc.py` (10 km by 20 km) never comes within the 10 km camera range during sunlight, so it scores zero. Loops need to be roughly 5 km or smaller to stay in range.

### What is *not* included (on purpose, to keep it simple)

- **Earth's flattening (J2).** Over one day it only turns the loop by a few degrees, so it is ignored when scoring. It *is* included in the full Basilisk simulation.
- **Camera pointing.** We assume the camera always points straight at the target.
- **Shadows the target casts on itself.** These can't happen on a cube, but would matter if solar panels were added.
- **Season.** The default is the March/September equinox. Other seasons can be set with `sun_decl_deg` in `Sun.from_ltan`.

### How to use it

Run this from the project root folder:

```python
from coverage import CubeTarget, Sun, trajectory, score, orbit_samples
from leo_nmc import make_roe

target = CubeTarget(size=2.0)                  # 2 m cube, bottom face counts double
sun    = Sun.from_ltan(10.5)                   # 10:30 sun-synchronous orbit
u      = orbit_samples(n_orbits=15)            # one day, one picture per minute

roe = make_roe(A=4e3, B=3e3, phi_deg=177, theta_deg=177)   # loop size (m) and timing (deg)
res = score(trajectory(roe, u), target, r_max=10e3, sun=sun, u=u)

print(res["pct"][-1])      # fraction of dots seen by the end
print(res["H_norm"][-1])   # remaining uncertainty, 1 = nothing seen, 0 = perfect
print(res["face_pct"])     # fraction seen on each face
```

To continue scoring from where a previous run left off (for example, after switching loops), pass the earlier result back in with `prior_info=res["info"]`.

Run the checks and make the summary figure with:

```bash
python coverage/validate_coverage.py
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
