# F1 Race-Strategy Genetic Algorithm

**Project page: [zlouvat.github.io/f1-strategy-ga](https://zlouvat.github.io/f1-strategy-ga/)**

A genetic algorithm (GA) that evolves a Formula 1 dry-race strategy: which tire
compounds to use and on which laps to pit. Fitness is the total race time in a
lap-by-lap simulation (lower is better).

The project has two modes:

- **Real-race mode** (`run_real_race.py`): loads a real race (default: the
  2024 Spanish GP) and calibrates the tire model from the real lap times. It
  then evolves a strategy and compares it with what the top 5 actually did.
  See [Real-race mode](#real-race-mode-fastf1-data) below.
- **Synthetic mode** (`run_synthetic.py`): a fictional 10-car Bahrain race
  with traffic and overtaking, using hand-picked tire numbers. It needs only
  the standard library.

## Contents

New here? [About this project: my process](#about-this-project-my-process)
tells the story of how the project was built, and
[Quick start](#quick-start) gets it running.

- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [3D race replay (videos on the project page)](#3d-race-replay-videos-on-the-project-page)
- [The Strategy Lab (interactive project page)](#the-strategy-lab-interactive-project-page)
- [Real-race mode (FastF1 data)](#real-race-mode-fastf1-data)
  - [Install and run](#install-and-run)
  - [What the simulation includes](#what-the-simulation-includes)
  - [Pipeline](#pipeline)
  - [How the model is calibrated from the data](#how-the-model-is-calibrated-from-the-data)
  - [How the comparison is made fair, and how good the model is](#how-the-comparison-is-made-fair-and-how-good-the-model-is)
  - [Example output (2024 Spanish GP, FastF1 data)](#example-output-2024-spanish-gp-fastf1-data)
- [Synthetic mode](#synthetic-mode)
  - [Running](#running)
- [The track: Bahrain International Circuit](#the-track-bahrain-international-circuit)
- [Racing against other cars](#racing-against-other-cars)
- [Interactive race report](#interactive-race-report)
- [Design summary](#design-summary)
- [Example output (python run_synthetic.py --exhaustive)](#example-output-python-run_syntheticpy---exhaustive)
- [Things to try / extensions](#things-to-try--extensions)
- [About this project: my process](#about-this-project-my-process)
  - [Design choices](#design-choices)
  - [What I investigated](#what-i-investigated)
  - [Resources and class ideas I drew on](#resources-and-class-ideas-i-drew-on)
  - [Use of generative AI](#use-of-generative-ai)
- [Resources and references](#resources-and-references)
  - [Class material (DCS340)](#class-material-dcs340)
  - [Paper](#paper)
  - [Articles on F1 race strategy](#articles-on-f1-race-strategy)
  - [Data and tools](#data-and-tools)

## Quick start

Run all commands in a terminal opened in the project folder. In VS Code, use
**Terminal → New Terminal**.

**1. Install the libraries (once):**

```
pip install fastf1 matplotlib
```

**2. Run a real race:**

```
python run_real_race.py                                   # 2024 Spanish GP (default)
python run_real_race.py --event Monza                     # another race (name or round number)
python run_real_race.py --year 2025 --event "Spanish Grand Prix"
python run_real_race.py --driver NOR                      # simulate Norris's car instead of the winner's
python run_real_race.py --exhaustive                      # also check the GA against brute force
```

The results are printed to the screen and saved to
`output/real_race/<year>_<event>/`:

- `report.txt` is the full text report.
- `strategy_comparison.png` is the plot.

**3. Run the synthetic race (optional):**

```
python run_synthetic.py            # then open output/synthetic/race_report.html
python run_synthetic.py --open     # ...or let it open the report in your browser
```

**4. Run the tests:**

```
python -m unittest -v
```

**Lost?** Add `--help` to either script to list every option, for example
`python run_real_race.py --help`.

**Data source.** If you are signed in to F1 TV (see
[Data source and the FastF1 sign-in](#install-and-run)), races are loaded with
FastF1. Otherwise they come from OpenF1 automatically, and the results are the
same. A race is downloaded once and then read from `cache/`, even without
internet.

## Project structure

```
run_real_race.py          entry point: real race (FastF1 / OpenF1 data)
run_synthetic.py          entry point: synthetic 10-car Bahrain race
f1strategy/               the code, one sub-package per concern
  config.py               every parameter: race, tires, GA, RealRaceSettings
  paths.py                where output and cache files go
  core/                   the optimisation problem and its solver
    strategy.py             genotype (list of stints), random init, repair
    simulator.py            lap-by-lap race simulator = fitness function
    genetic_algorithm.py    selection, crossover, mutation, elitism, main loop
    search.py               brute-force search to check the GA
  realdata/               real races
    f1_data.py              load + normalise (FastF1, OpenF1 fallback)
    calibration.py          fit the tire model to the real laps
    field.py                the real field as rivals; calibrate overtaking
  reporting/              output
    formatting.py           time formatting, ASCII chart, log-to-file helper
    real_race_report.py     console report, written summary, plot
    visualize.py            interactive HTML race report (synthetic mode)
    web_export.py           the calibrated model as JSON for the Strategy Lab
tests/                    unit tests:  python -m unittest -v
docs/                     the project page (GitHub Pages)
  index.html                the page
  lab/sim.js                JavaScript port of the simulator, repair and GA
  lab/lab.js                the interactive Strategy Lab
  lab/test_parity.mjs       checks the JS port against Python:  node docs/lab/test_parity.mjs
  data/                     one JSON per race, from run_real_race.py --export-web
examples/                 a saved example run (2024 Spanish GP)
output/                   everything the scripts generate (safe to delete)
  real_race/<year>_<event>/   strategy_comparison.png + report.txt
  synthetic/                  race_report.html (+ fitness_progress.png)
cache/                    downloaded race data (safe to delete; re-downloads)
```

The scripts write only to `output/` and `cache/`, whichever folder you run
them from. The one exception is `--export-web`, which writes the Strategy Lab
data into `docs/data/`.

## 3D race replay (videos on the project page)

`docs/replay/` replays a real race in 3D: the real cars drive their real lap
times, and the GA's plan runs as a green **ghost car** in the reference
driver's car. The broadcast-style overlay shows a timing tower with live gaps,
tyres and pit flags, the lap counter, event banners, and a "GA ghost vs the
real driver" box. It is an original design, not F1's graphics.

- **Track:** the circuit's 3D centre line, elevation included, built from real
  position data (OpenF1 `location`, the reference driver's fastest clean lap).
  The terrain follows the track's height.
- **Motion:** inside a lap, every car follows that lap's measured speed
  profile, slow in the corners and fast on the straights. Pit stops run
  through a pit lane.
- **Camera:** a director cuts between chase, helicopter, drone and overview
  shots. Every frame is a pure function of the video time.

```
python run_real_race.py --export-replay                 # writes docs/replay/data/<year>_<event>.json
python -m http.server 8766 --directory docs              # then open http://localhost:8766/replay/
cd tools/replay-recorder && npm install && cd ../..      # once: puppeteer-core
node tools/replay-recorder/record.mjs --race 2024_spanish_grand_prix   # -> docs/replay/video/*.mp4
```

The recorder drives headless Edge or Chrome on the GPU (`--gl swiftshader`
for software rendering), renders each frame with `REPLAY.renderAt(t)`, and
pipes the frames to ffmpeg (from `pip install imageio-ffmpeg`). A 3-minute
video takes about 6 minutes to record on an RTX 2060. If the browser crashes,
the recorder re-opens it and continues from the same frame.

## The Strategy Lab (interactive project page)

The project page has a **Strategy Lab** where visitors can:

- **build a strategy**: drag the pit stops along a lap bar, pick compounds, and
  see the race time, finishing position, traffic loss and lap-by-lap position
  against the real field, ranked against the GA's plan and the real top five;
- **watch the GA evolve**: replay the recorded Python run, generation by
  generation;
- **run the GA themselves**: set the population, mutation rate, tournament size
  and seed, and watch it converge live in the browser.

It runs the real calibrated model in the browser. `docs/lab/sim.js` is a line-for-line
JavaScript port of the simulator, tyre-set rules, repair and GA, and
`node docs/lab/test_parity.mjs` checks that it gives exactly the same race
times as Python (40 random plans + the real plans per race; currently identical
to the last digit). The in-browser GA evolves the plan only, not the reactive
pit rules.

To add a race to the Lab or refresh it after changing the model:

```
python run_real_race.py --event Monza --export-web   # writes docs/data/2024_italian_grand_prix.json
node docs/lab/test_parity.mjs                         # JS and Python agree?
```

then add the file name to the `RACES` list at the top of `docs/lab/lab.js`.
To preview the page locally, serve the folder (the Lab loads its data with
`fetch`, which does not work from a `file://` page):

```
python -m http.server 8000 --directory docs        # then open http://localhost:8000
```

## Real-race mode (FastF1 data)

### Install and run

```
pip install fastf1 matplotlib          # also installs numpy and pandas
python run_real_race.py                # 2024 Spanish GP, the winner's car vs the real field
python run_real_race.py --event Monza  # 2024 Italian GP
python run_real_race.py --year 2025 --event "Spanish Grand Prix" --driver NOR
python run_real_race.py --exhaustive   # also brute-force every <=2-stop plan to check the GA
python run_real_race.py --no-reactive  # evolve the pit plan only (no reactive pit rules)
python run_real_race.py --no-traffic   # race alone in clean air (the simpler model)
python run_real_race.py --sets "S3 S0 M0 H0 H0"   # choose the tyre sets (compound + age)
python run_real_race.py --help
```

To change the race, pass `--year/--event`. The event can be a name or a
round number. You can also edit `RealRaceSettings` in `f1strategy/config.py`.
Choose a dry race: laps under the safety car or VSC are dropped automatically,
but a race with many of them leaves little clean data.

**Data source and the FastF1 sign-in.** FastF1 is the primary source. Since
FastF1 3.10, Formula 1's timing server needs a signed-in F1 account with an
**F1 TV subscription**. Without one, FastF1 downloads no lap times. Set
`F1_USERNAME` and `F1_PASSWORD` to use FastF1. If they are not set, the loader
falls back automatically to [OpenF1](https://openf1.org), which serves the
same official timing data without an account. `--source fastf1|openf1` forces
one source. Both are converted to the same lap table, so everything after
loading is identical. Downloads are cached in `cache/`, so later runs work
offline.

### What the simulation includes

| Feature                                                                                                                                                                                                                                                                                              | Where it comes from                                 |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| **The real field.** The GA's car (the winner's car by default) races every other finisher. Each rival has its fitted free-air pace, its actual stints and its real tyre-set ages.                                                                                                                    | `realdata/field.py`                                 |
| **Real lap 1.** Lap 1 is chaos, not strategy, so every car starts with the real order and gaps at the end of lap 1. Pace, tyres, stops and traffic decide from lap 2 on.                                                                                                                             | real lap-1 times                                    |
| **Overtaking.** A car stuck behind another builds up "pressure" from its pace advantage, lap after lap. It passes once the pressure reaches a threshold. The threshold is calibrated by replaying the whole race with everyone's real strategy and minimising the error against the real race times. | 1.75 s at Barcelona, 2.0 s at Monza                 |
| **Tyre sets.** The GA may only use the sets the driver actually had. Each stint needs its own set, and a used set starts worn. The freshest sets go to the longest stints (the optimal assignment under linear wear).                                                                                | sets used in the race + a prior for unused new sets |
| **Tyre model.** Linear wear, plus extra wear while heavy with fuel, plus curvature (wear that accelerates with age), plus a warm-up penalty on cold out-laps for each compound. Beyond the longest real stint, a "cliff" prior applies.                                                              | fitted to every clean lap                           |
| **Reactive pit rules.** Besides the plan, the GA evolves two rules that can bring the next stop forward: _cover_ (a rival close behind pits, so we pit next lap) and _undercut_ (stuck behind a car for N laps, so we pit now).                                                                      | evolved genes                                       |

Not included: safety cars and VSCs, retirements, driver errors and tyre
management. The report says this in its caveat.

### Pipeline

```
realdata/f1_data.py -> realdata/calibration.py -> realdata/field.py -> core/ (GA + simulator) -> reporting/
 load + normalise       tyre model, pit loss,       the real field,      evolve plan + pit rules    compare with
                        lap 1, dirty air            overtaking                                      the real race
```

The GA, the representation with its repair, and the simulator in `core/` are
the same modules the synthetic mode uses. The GA never sees the data. Real
data reaches the simulator only as calibrated parameters. The tests in
`tests/` (35 of them, no internet needed) check that the calibration recovers
known parameters from a synthetic race. They also check that the pit rules,
pressure passing and tyre-set rules behave exactly as described.

### How the model is calibrated from the data

1. **Clean laps.** These are dropped: lap 1, in-laps and out-laps, any lap
   that is not fully green (yellow, SC, VSC, red), the restart lap, wet
   compounds, laps slower than 107% of the fastest, and, after a first fit,
   residual outliers beyond 3σ.
2. **One least-squares fit (NumPy) on all clean laps:**
   `lap = a + driver[d] + offset[c] + deg[c] × W(φ) + curv[c] × age² + dirty_air × [following] + k × lap`.
   - **Driver terms** take car speed out of the compound estimates.
   - **Dirty air:** laps that crossed the line within 1.5 s of another car
     get a 0/1 term (0.31 s/lap at Barcelona, 0.09 s/lap at Monza). So each
     driver's pace is _free-air_ pace, and the traffic simulation adds the
     traffic back. Dropping those laps instead would bias drivers who spent
     long spells following, so they are kept.
   - **W(φ)** is fuel-weighted tyre age: each lap counts
     `1 + φ × fuel fraction`. φ enters the model non-linearly, so it is
     _profiled_. The
     model is refitted for φ = 0, 0.1, …, 1 and the φ with the smallest error
     is kept.
   - **Curvature** terms that come out negative (tyres getting faster with
     age) are removed and the model is refitted.
   - **`k`** is the combined effect of fuel burn and track grip. The two
     cannot be separated from lap times alone.
   - **Blue flags:** laps on which race control showed a driver the blue flag
     (OpenF1 `race_control`) get a 0/1 term (+0.60 s/lap at Barcelona), so
     backmarkers' pace is not dragged down by the laps they spent moving over.
   - **Team tyre wear:** each team gets its own wear deviation per compound,
     shrunk towards zero by a ridge penalty. Its strength is chosen by 5-fold
     cross-validation over driver-stints, and "no team effect" is one of the
     options. Barcelona keeps a small effect (±0.006 s/lap per lap). At Monza
     the cross-validation chose no team effect.
   - **Track temperature** (OpenF1 `weather`, per lap) enters as
     `temp × (°C − mean)`. It is kept only if |estimate| > 2 standard errors.
     At Monza it was dropped: the temperature fell steadily through the race
     (correlation −0.95 with lap number), so it cannot be told apart from `k`.
3. **Pit loss** = real in-lap + out-lap − the model's prediction for those
   laps, as a median over green-flag stops. Grouped by the compound fitted at
   the stop, the extra loss gives each compound's **warm-up** penalty. Every
   rival is charged **its own measured loss for each real stop** (21–40 s
   in the data). Our car is charged its team's median loss, so slow crews and
   slow stops are not averaged away.
   **Lap 1:** a line through (grid slot, real lap 1 − model) gives the start
   penalty and the extra time per grid slot.
4. **Mapping into the simulator:** `wear_rate = deg`, `curvature = curv`,
   `fuel_wear_factor = φ`, `fuel_time_per_kg = −k / fuel_per_lap`,
   `base_lap_time = a + k(N+1)`. The test suite checks that the simulator's
   lap-by-lap wear equals the closed form used in the fit.

Assumed values (priors, not measured) are listed in `RealRaceSettings`: start
fuel, cliff rate, the number of unused new tyre sets, and fallbacks. The
report labels each value as measured or prior.

### How the comparison is made fair, and how good the model is

**Every real top-5 strategy is re-run in the same car, in the same simulated
race**, so the face-off compares strategies, not cars or luck. The **model
check** replays the whole race with everybody's real strategy and compares
each driver's simulated time and position with reality. Below it, an **error
breakdown** splits each driver's error by kind of lap: lap 1, pit laps, SC/VSC
laps and green-flag running. In both races almost all of the remaining error is
in green-flag running, so pit stops and the start are not the problem. If the reference
car's own replay is more than 5 s off, the summary starts with a caution:
gaps of that size between strategies are within the model's error.

### Example output (2024 Spanish GP, FastF1 data)

The full output is in `examples/spanish_gp_2024_output.txt` and the plot is
`examples/spanish_gp_2024.png`. Every new run writes the same two files to
`output/real_race/<year>_<event>/`.

![GA vs real strategies, 2024 Spanish GP](examples/spanish_gp_2024.png)

```
  compound source    offset     deg     curv  warm-up  clean laps  longest stint
  Soft     fitted    +0.000   0.066  0.00160     0.12         403        26 laps
  Medium   fitted    +0.172   0.074  0.00000     0.00         373        32 laps
  Hard     fitted    +0.401   0.045  0.00089     0.54         308        37 laps
  fuel effect on wear    phi = 0.2: a full tank wears tyres 20% faster
  dirty air              +0.315 s/lap when within 1.5 s of another car (299 laps)
  blue flag              +0.601 s/lap when being lapped (61 laps, race-control BLUE flags)
  track temperature      +0.0193 +- 0.0094 s/lap per degC (kept)
  team tyre wear         shrinkage lambda 10000 (5-fold CV); team deviations -0.005 to +0.006
  pit-stop loss          22.50 s (measured; 42 green-flag stops, range 21.0-30.5 s)
                         rivals: each real stop's measured loss; VER's car (Red Bull Racing): 22.02 s
  lap 1                  start penalty 2.85 s + 0.42 s per grid slot further back
  overtaking             a car must build up 1.75 s of pace advantage to pass
Tyre sets available to VER's car: S new, S(3 laps), M new, M new, H new, H new

Plan:       M20 -> S21 -> M25  (2 stops, pit lap 20, 41)
Pit rules:  cover a rival <= 3 s behind if our stop is <= 2 laps away
Race time:  1:28:14.005 (5294.005 s), finishes P1, 1.2 s lost in traffic
Brute force: 33414 plans checked. Best: S19 -> M23 -> M24  1:28:13.704  -> GA +0.301 s

Strategy face-off: every strategy driven by VER's car, against the real field
  GA best                          1:28:14.005      P1        --
  VER's  S17* -> M27 -> S22        1:28:21.675      P1     +7.67
  RUS's  S15* -> M21 -> H30        1:28:23.276      P2     +9.27
  LEC's  S24 -> M23 -> S19*        1:28:25.685      P2    +11.68

Model check: the whole race replayed with everyone's REAL strategy
  driver    real   sim     real time     simulated     error
  VER         P1    P1   1:28:20.227   1:28:20.113    -0.11s
  NOR         P2    P2   1:28:22.446   1:28:22.563    +0.12s
  HAM         P3    P3   1:28:38.017   1:28:29.035    -8.98s
  LEC         P5    P4   1:28:42.936   1:28:39.980    -2.96s
  mean absolute error over all lead-lap finishers: 3.8 s

  Where the error comes from (simulated - real, s, summed over each kind of lap):
  driver       lap 1  pit laps    SC/VSC     green     other     total
  VER          +0.00     +0.01     +0.00     -0.12     +0.00     -0.11
  HAM          +0.00     +0.43     +0.00     -9.41     +0.00     -8.98
```

**Reading it.** The GA agrees with the teams on a two-stop race. It starts on
a new Medium and runs the new Soft in the middle stint, when the car is
lighter. Brute force finds a plan 0.3 s quicker, S19 → M23 → M24, which starts
on the Soft like the teams did. So the GA found a near-tie, not the exact
optimum. The model now replays Verstappen's own race within 0.1 s; it was
5.9 s before per-stop pit losses, team wear and the blue-flag term were added.
That makes the GA's 7.7 s gain over his real plan larger than the model's
error for his car. The error breakdown shows where the rest of the error is:
Hamilton is 9 s off, all of it on green-flag laps. That points to pace the
model gives him rather than to his stops.

**`--event Monza`** replays Leclerc's win within 1.0 s, with a mean error of
3.2 s over the field. The GA picks a one-stop (M21 → H32, the brute-force
optimum) that is 3.2 s quicker than Leclerc's real M15 → H38. Sainz's real
M19 → H34 is almost the same plan and only 0.35 s slower. The McLarens' and
Hamilton's two-stop plans come out 13–14 s slower in the same car. In this
race's data the Hard was 0.43 s/lap quicker than the Medium when new.

**Pit rules.** In both races the GA evolves active rules, but they never fire:
the evolved plan already keeps the car out of trouble. The tests show both
rules firing in hand-built situations (`tests/test_realism.py`).

The plot has three panels:

- **GA fitness progress.**
- **The calibrated tyre model.** Laps are corrected for car pace, fuel and
  dirty air, so each compound's curve can be seen against the laps it was
  fitted to.
- **The strategy chart.** One bar per strategy, with used sets hatched and the
  simulated finishing position next to each bar.

## Synthetic mode

### Running

```
python run_synthetic.py                    # default: 57-lap Bahrain Grand Prix
python run_synthetic.py --exhaustive       # also brute-force all <=2-stop strategies to check the GA
python run_synthetic.py --laps 70 --pit-loss 19 --max-stops 2
python run_synthetic.py --grid 9           # start from P9 instead of P4
python run_synthetic.py --no-traffic       # race alone (no rival cars)
python run_synthetic.py --lap-table        # every lap of the best strategy
python run_synthetic.py --plot             # also output/synthetic/fitness_progress.png (needs matplotlib)
python run_synthetic.py --seed -1          # a different random run each time
python run_synthetic.py --help
```

Every run writes `output/synthetic/race_report.html`. To change tire
behaviour, edit `DEFAULT_TIRE_MODELS` in `f1strategy/config.py`.

## The track: Bahrain International Circuit

The default race models the Bahrain Grand Prix:

- 57 laps of the 5.412 km Grand Prix layout.
- Race lap times of about 1:32–1:36.
- About 23 s lost per pit stop.
- About 105 kg of fuel at the start.

Bahrain's abrasive surface wears tires quickly, and the model reflects this:
the GA chooses a two-stop strategy, which is the most common real strategy
there. The tire-wear numbers themselves are illustrative, not official
Pirelli data. All of these settings are in `RaceConfig` in `f1strategy/config.py`.

Extra realism in the lap-time model:

- **Standing start:** lap 1 is 4.5 s slower (`start_penalty`).
- **Tire warm-up:** the out-lap on a new set is slower. Soft costs +0.4 s,
  Medium +0.7 s and Hard +1.1 s (`TireModel.warmup_penalty`).
- **Track evolution:** the track gets 0.012 s faster every lap as rubber
  builds up (`track_evolution`).

## Racing against other cars

Our car races 9 rivals with fictional names. Each rival has its own car pace,
a grid slot and a fixed strategy (`DEFAULT_RIVALS` in `f1strategy/config.py`). The rivals
use a realistic mix of one- and two-stop plans.

The simulator first computes every car's _clean-air_ lap times. It then
replays the race lap by lap, in track order, and applies three traffic rules
(`TrafficConfig`):

1. A car that catches the car ahead (would cross the line less than
   `min_gap` = 0.5 s behind it) must pass it or stay behind.
2. It passes if its pace advantage on that lap is at least
   `overtake_threshold` (0.5 s per lap). Passing costs `overtake_cost`
   (0.4 s). Otherwise it is stuck `min_gap` behind.
3. A car on its in-lap is heading into the pit lane, so it never blocks anyone.

Nothing else is programmed in. Undercuts (pit early, then gain time on fresh
tires), overcuts, DRS trains and "pitting into traffic" all emerge from these
three rules. Fitness is still our race time, but it now includes time lost in
traffic. A strategy that is fast in clean air can therefore lose if it drops
the car into a train of slower cars. The best strategy depends on the starting
position: from P4 the GA picks a two-stop plan, and from P9 a one-stop plan
that gains 5 places.

Rival clean-air laps are computed once and reused. The GA also uses a fast path
that skips per-lap records, so a full GA run takes about 1.5 s.
`--no-traffic` switches back to the single-car race.

## Interactive race report

Every run of `run_synthetic.py` writes `output/synthetic/race_report.html`. It
is a single offline file you open in a browser (`python run_synthetic.py --open`
opens it for you). It shows:

- **Race replay:** the full 10-car race on a map of the real Bahrain circuit,
  played back from the simulator's lap times. With `--no-traffic`, the GA
  strategy and the hand-written strategies race each other as ghost cars
  instead. Each car takes exactly its simulated lap time to go
  round. Within each lap it brakes for corners and accelerates on the
  straights, using a speed profile computed from the track's curvature.
  Each car's ring shows its current tire in the F1 colors
  (Soft = red, Medium = yellow, Hard = white). A live leaderboard shows gaps,
  tire age and pit stops. Play, pause, change the speed or scrub through the race.
- **Tire strategy chart:** the F1 broadcast graphic, with one bar per strategy
  and each stint colored by compound.
- **Positions, lap by lap:** the classic F1 lap chart. Dots in the new tire's
  color mark pit stops, so undercuts are easy to spot.
- **Lap times:** the selected car's laps. A line shows its clean-air pace, and
  a dot sits above the line on any lap where it lost time in traffic. You can
  also see tire degradation, the standing start, and the car speeding up as
  fuel burns off.
- **Gap to your car:** a race-history chart of every car's time gained or lost
  against yours on every lap.
- **How the GA found it:** a convergence chart, plus the best strategy at each
  generation where the GA improved.

Click any strategy to highlight it in the charts. Hover over a chart for exact
values. A lap-by-lap table is at the bottom.

The circuit outline comes from GPS centre-line data in
[bacinger/f1-circuits](https://github.com/bacinger/f1-circuits)
(© 2019-2025 Tomislav Bacinger, MIT License). It is stored in `BAHRAIN_LONLAT`
in `f1strategy/reporting/visualize.py`. The map is rotated so the main straight runs along the
bottom. Corner numbers T1–T15 are placed at approximate apexes.

## Design summary

**Genotype:** an ordered list of `Stint(compound, laps)`, for example `M21 -> S18 -> S18`.
The pit laps are implied by the cumulative stint lengths. Strategies with
different numbers of stops are just lists of different lengths.

**Constraints:** the stint lengths must sum to the race distance, every stint
must be between `min_stint` and `max_stint` laps, there can be at most
`max_pit_stops` stops, and at least two different compounds must be used.
Operators may break these rules. `repair()` then makes the smallest fix it can:
it merges stints that are too short, merges or splits stints to get a legal
count, and rebalances lengths to the exact distance.

**Simulator (per lap):** the clean-air lap time is the sum of:

- the base lap time, plus the car's pace offset (for rivals)
- the compound's pace offset
- accumulated wear
- a quadratic "cliff" penalty once the tire is past its life
- `fuel_kg × 0.03 s`
- the standing-start penalty (lap 1) and the tire warm-up penalty (out-laps)
- minus track evolution
- the pit loss, on in-laps only

The traffic rules (see _Racing against other cars_) then add any time lost
behind other cars.

Wear builds up faster while the car is heavy with fuel. Softs are fastest when
new, but they wear the most and hit the cliff earliest. All modelling
assumptions are documented at the top of `f1strategy/config.py`.

**GA:**

- **Selection:** tournament selection, size 3.
- **Elitism:** the best 2 strategies pass unchanged to the next generation.
- **Lap-cut crossover:** both parents are cut at the same race lap and their
  tails are swapped. A child is "parent A's plan up to lap c, then parent B's
  plan." Because the cut is measured in laps, the children always cover the
  exact race distance.
- **Mutation:** one of four operators. It can change a compound, shift a pit
  stop by ±1–5 laps, add a stop, or remove a stop. The child is repaired
  afterwards.
- **Fitness caching:** the simulator is deterministic, so each strategy is
  simulated only once and its time is cached.
- **Stopping:** after a maximum number of generations, or after `patience`
  generations without improvement (a plateau).

## Example output (`python run_synthetic.py --exhaustive`)

```
  gen         best         mean  unique  best strategy
    0  1:30:26.172  1:32:59.574      72  H38 -> S19  (1 stop, pit lap 38)
    2  1:30:25.004  1:30:47.323      79  M23 -> S15 -> S19  (2 stops, pit lap 23, 38)
    3  1:30:23.699  1:30:51.873      77  M23 -> S17 -> S17  (2 stops, pit lap 23, 40)
    9  1:30:22.279  1:30:48.832      74  M21 -> S18 -> S18  (2 stops, pit lap 21, 39)
   ...
-- stopping: no improvement for 40 generations --

Finished after 49 generations (plateau), 2341 race simulations, 1.45 s.

Best strategy: M21 -> S18 -> S18  (2 stops, pit lap 21, 39)
Race time:     1:30:22.279  (5422.279 s)
Result:        P3 of 10 (started P4), 2.1 s lost in traffic, 5 on-track passes

stint  tire    laps   lap range   stint time   avg lap     first      last   traffic
    1  Medium    21        1-21     2036.268    95.870   100.213    95.714     0.15s
    2  Soft      18       22-39     1715.190    94.011    93.946    94.469     0.40s
    3  Soft      18       40-57     1670.071    92.782    92.731    93.093     1.60s
(pit stops: 2 x 23.0 s included in stint times; lap 1 includes the standing start)

Classification (Bahrain International Circuit, 57 laps):
  pos car        grid    pace  strategy                    time / gap
  P1  Aurora       P1   -0.35  S17 H22 S18                1:30:04.705
  P2  Cobalt       P3   -0.10  M21 S18 S18                    +11.702
  P3  You (GA)     P4   +0.00  M21 S18 S18                    +17.574  <--
  P4  Bolt         P2   -0.20  S16 H19 H22                    +21.575
  P5  Ember        P6   +0.15  S19 M19 M19                    +36.776
  P6  Falcon       P7   +0.25  S19 H38                        +40.732
  P7  Dune         P5   +0.05  M26 H31                        +41.232
  P8  Granite      P8   +0.40  S17 M20 S20                    +44.542
  P9  Halo         P9   +0.55  H35 S22                        +58.016
  P10 Ion         P10   +0.70  M17 H23 S17                    +68.064

Comparison with hand-written strategies (same car, same rivals):
  1-stop Medium-Hard            1:30:28.611  P4   (+ 6.333 s vs GA)
  1-stop Soft-Hard              1:30:30.824  P4   (+ 8.545 s vs GA)
  2-stop Soft-Medium-Medium     1:30:32.081  P4   (+ 9.802 s vs GA)
  2-stop Soft-Hard-Soft         1:30:31.598  P4   (+ 9.319 s vs GA)

Exhaustive search over 22692 strategies with <= 2 stops (13.2 s):
  best: M21 -> S18 -> S18  (2 stops, pit lap 21, 39)  1:30:22.279
  -> GA matched it
```

(The progress log is trimmed, and the ASCII chart is left out.)

The GA's strategy has a clear logic. The heavy early-race car starts on
Mediums, which tolerate the extra wear. Once the fuel has burned off, the car
switches to Softs, which are fast but short-lived. Our car is 0.20 s per lap
slower than Bolt but still beats it, because Bolt's Soft–Hard–Hard plan keeps
it on the slower Hard tires for most of the race.

## Things to try / extensions

- Change the starting position (`--grid 1`, `--grid 9`) and watch the best
  strategy change: from the back, a one-stop that avoids traffic wins.
- Change `pit_loss` (`--pit-loss 26`). At about 26 s or more, a one-stop
  strategy wins.
- Make overtaking harder (`overtake_threshold = 0.8`, a Monaco-style track) or
  easier, and see how much more track position matters.
- Co-evolution: let the rivals evolve their strategies too, instead of
  keeping them fixed.
- Run with `--no-fuel`. Stint order then barely matters.
- Run several seeds. The GA usually finds the brute-force optimum, but it can
  stop in a near-optimal local optimum. In one test (70 laps, no fuel, 30 s
  pit loss) it finished 0.02 s off the optimum. More generations, a higher
  `patience` or a larger population usually fix this.
- Make fuel load a gene, or add safety cars or rain.

## About this project: my process

### Design choices

When I was designing this project, I decided to start with the tire model, as this was the only piece I did not have when it came to modeling lap time. The paper I highlight used tire data from Pirelli themselves, which I would never have access to. With this data being locked, the tire model was crucial for recreating this paper with a GA, as getting close with a fit tire model is the best way to mimic the paper. Following this, I decided to start simple by using the test track that F1 used this year, Bahrain, and apply a simple tire model with hand-picked numbers to a basic set of fictional cars: no weather, no track temps, just a simple circuit with tires and basic traffic rules, where a car that catches the car ahead has to be at least 0.5 s per lap faster to pass it, or it gets stuck behind. After this, I moved to real races and explored adding more of the data available through FastF1 and OpenF1: a tire model fitted to the real lap times, track temperature, the other real cars and their strategies, and the flag data. Laps under red flags, yellow flags, safety cars and VSCs are removed before the fit, and blue flags are modelled as time lost while being lapped. The model only covers dry races, so rain is not included. This allowed me to get very close to real life race times: the model replays Verstappen's 2024 Spanish GP win within 0.1 s.

### What I investigated

One major thing that I tried to understand better is what impacts an F1 race. The obvious is the pit stops, and when is the perfect time to do them. But adding things such as reactionary pit strategy, by pitting based on how your position has changed to better suit a different strategy. I have experimented with this a bit by adding traffic to the model and letting the GA evolve two pit rules alongside the plan: an undercut rule (if the car is stuck behind another car for a certain number of laps, pit now) and a cover rule (if a rival close behind pits, pit next lap). What I learned is that in both real races the evolved rules never actually fired: the plan the GA found already kept the car out of traffic, so the rules had nothing to react to. The tests show both rules working in hand-built situations, so a race with more traffic, or with safety cars, would be the place to see whether they change the result.

### Resources and class ideas I drew on

I drew on the basic principles of genetic algorithms with the ideas of elitism, tournament selection, mutation, and crossover. Obviously I had to adjust a few of them to better fit the situation, such as crossover, where we have to replace at the exact same time in the race, which presents an interesting problem with crossover where most tire strategies will align with each other, meaning the same tire type. For most of the genetic model, and the philosophy behind it came from the paper itself, Bonomi et al., _Evolutionary F1 Race Strategy_, where my tire model plays the role of Pirelli's tire parameters in the paper. Since that data is private, I fitted my tire model to real 2024 lap times instead, and tested on real races instead of the F1 2021 video game data the paper also used.

### Use of generative AI

**Where GenAI helped:**

GenAI developed the code structure, applying my ideas and translating them to code, the file structure, creating the whole website and video replays, it also helped me find the F1 data, as it parsed the FastF1 data I presented it with and understand how we can apply the available data to the GA to get closer to real life times.

**Where I directed or verified the work:**

I found the paper, and directed GenAI to model the tire model off of the real life data from FastF1 using the 2024 data. I then proceeded to research different strategies I can apply the GA to, which ended up being Pit strategy to simplify the approach to all cars. I worked back and forth with AI to add more to the model (track temperature, blue flags, removing safety car and flag laps), verifying against real life times to understand the discrepancy between my tire model and different parameters in the GA.

## Resources and references

This section lists what I studied for this project and where each idea shows
up in the code. The same sources are noted in comments next to the code that
uses them (search for "Background").

### Class material (DCS340)

| Resource                                                                                                                                                          | What I took from it                                                                                                                                                                                                                                                                                              | Where in the code                                                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| **8-Queens EA** (class exercise)                                                                                                                                  | The generational loop: evaluate, keep the best individual (elitism), select parents, cross over, mutate. Its single-point crossover (`parent1[:cut] + parent2[cut:]`) became the lap-cut crossover, with the cut measured in race laps because if we used the exact same crossover it would misalign lap counts. | `core/genetic_algorithm.py`: `GeneticAlgorithm.run`, `lap_cut_crossover`                                     |
| **Continuous-landscape EA** (class exercise)                                                                                                                      | Tournament selection: pick random individuals and keep the best. The continuous landscape version uses 2 contenders; this uses `tournament_size` (default 3) and the lowest race time wins, very similar structure.                                                                                              | `core/genetic_algorithm.py`: `tournament_select`                                                             |
| **De Jong's unified EA framework**, as used in my [object-oriented maze solver](https://github.com/zlouvat/Object-Oriented-Programming---Evolutionary-Algorithms) | Keep representation, fitness and population dynamics in separate parts, so the GA treats fitness as a separate black box. This was the topic of my class presentation: essentially, OOP.                                                                                                                         | `core/strategy.py` (representation), `core/simulator.py` (fitness), `core/genetic_algorithm.py` (population) |

### Paper

- Andrea Bonomi, Evelyn Turri, and Giovanni Iacca. 2023. **Evolutionary F1
  Race Strategy.** In _Genetic and Evolutionary Computation Conference
  Companion (GECCO '23 Companion)_, Lisbon, Portugal. ACM.
  [doi:10.1145/3583133.3596349](https://doi.org/10.1145/3583133.3596349) ·
  [code](https://github.com/bonom/Evolutionary-F1-Race-Strategy)

The paper evolves F1 race strategies with a GA whose fitness is total race
time. It is tested on lap data from the F1 2021 video game and on tyre data
from Pirelli. What this project takes from it:

- **Fitness as a sum of per-lap losses.** Their Eq. 1 adds a best lap time and
  losses for compound, tyre wear, fuel and pit stops. `core/simulator.py` uses
  the same structure and adds traffic, warm-up, the standing start and track
  evolution.
- **Fuel effect of about 0.03 s per kg.** The default `fuel_time_per_kg` in
  `config.py`. They cite it from the Royal Academy of Engineering (2010),
  _Formula One Race Strategy_. In real-race mode this value is fitted from the
  data instead.
- **Mutation moves.** Change a compound, remove a pit stop, add a pit stop
  (`mutate_compound`, `mutate_remove_pit`, `mutate_add_pit`). This project
  adds a fourth move, shifting a pit stop.
- **Brute force with at most two stops as the baseline** (`core/search.py`).
- **The two-compound rule** as a hard constraint (`repair` in
  `core/strategy.py`).

Where this project does things differently:

|                  | Bonomi et al. (2023)                                                                       | This project                                         |
| ---------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------- |
| Genotype         | per-lap arrays: compound, fuel load, pit stop                                              | list of stints (compound, laps) + two pit rules      |
| Illegal plans    | kept, with a dynamic penalty on fitness                                                    | fixed by `repair()`                                  |
| Crossover        | swaps the starting fuel load only (crossover on tyres and pit stops gave infeasible plans) | lap-cut crossover on the plan, then repair           |
| Data             | F1 2021 game telemetry; Pirelli tyre parameters                                            | real lap times from FastF1 / OpenF1, fitted per race |
| Rivals           | single car                                                                                 | the real field, with traffic and overtaking          |
| Weather and fuel | rain forecast per lap; fuel load is evolved                                                | dry races only; fixed starting fuel                  |

### Articles on F1 race strategy

- **"Strategically speaking: F1 strategy explained with Tom McCullough."**
  Aston Martin Aramco F1 Team.
  [astonmartinf1.com](https://www.astonmartinf1.com/en-GB/news/feature/strategically-speaking-f1-strategy-explained-with-tom-mccullough)
  The team's Performance Director goes through the main variables a team
  weighs when planning a race strategy. This is the background for what the
  simulator models and what it leaves out (see *What the simulation
  includes*).
- **Gemma Hatton, "How Track Surface & Temperature Impact F1 Race Strategy."**
  Catapult, March 2024.
  [catapult.com](https://www.catapult.com/blog/race-strategy-f1-track-surface)
  How track surface and temperature change tyre degradation, and how
  strategists feed per-compound degradation curves into simulations to choose
  the number of stops and the compound order. In this project that is the
  per-compound tyre model fitted in `realdata/calibration.py`, the
  track-temperature term, and track evolution in `core/simulator.py`.

### Data and tools

- [FastF1](https://github.com/theOehrly/Fast-F1) and
  [OpenF1](https://openf1.org): the official timing data, loaded in
  `realdata/f1_data.py`.
- [NumPy](https://numpy.org) least squares (`numpy.linalg.lstsq`) for the
  lap-time fit in `realdata/calibration.py`.
- [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits): the Bahrain
  circuit outline in `reporting/visualize.py` (MIT License).

---

An unofficial student project, not associated with Formula 1 or any team. Timing data via [FastF1](https://github.com/theOehrly/Fast-F1) and [OpenF1](https://openf1.org).
