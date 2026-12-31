# The MetSim ablation model: what it computes and how far to trust it

**`wmpl.MetSim.MetSimErosion`** simulates a meteoroid entering the atmosphere: it slows down, loses mass,
erodes into small grains, can break into fragments, and gives off light. It follows the erosion model of
Borovička et al. (2007) as used in Vida et al. (2023). The [MetSim GUI](MetSimGUI.md) (`wmpl.MetSim.GUI`) and
the [nested-sampling fits](../Dynesty/README.md) (`wmpl.Dynesty`) both run it.

This page explains, in plain terms, what the simulation computes at every step, how the grains and the
fragmentation entries work, and how the simulation was checked against an exact solution of the equations
of motion. Read it if you want to know how far to trust a simulated light curve or lag, how to choose the
time step, or before you change the simulation.

## Table of Contents

- [The idea in one paragraph](#the-idea-in-one-paragraph)
- [The equations](#the-equations)
- [The drag coefficient: 0.78 for fireballs, 1.21 for faint meteors](#the-drag-coefficient-078-for-fireballs-121-for-faint-meteors)
- [Gravity](#gravity)
- [Stepping through time](#stepping-through-time)
- [The motion of the grains](#the-motion-of-the-grains)
- [Erosion into grains](#erosion-into-grains)
- [Fragmentation entries](#fragmentation-entries)
- [Checks against an exact solution](#checks-against-an-exact-solution)
- [Old fits run again](#old-fits-run-again)
- [Choosing the time step](#choosing-the-time-step)
- [Limits of the model](#limits-of-the-model)

---

## The idea in one paragraph

The simulation follows a list of fragments. At the start there is one, the meteoroid. Every time step
(5 ms by default) each fragment moves along the path, slows down because the air drags it, and loses mass
because the air heats and vaporises its surface (ablation). A fragment which erodes also sheds small grains,
which become fragments of their own. The light is added up over all fragments, and the height and the
length of the leading fragment give the trajectory that is compared to the observations.

## The equations

Every fragment has a mass `m`, a speed `v` and a length `l` travelled along the path. A fragment that
stands for a group of identical grains also has a count `n`, and gives `n` times the light of one grain.
They change as

```
dm/dt = -K*sigma*m^(2/3)*rho_atm*v^3          (mass loss)
dv/dt = -K*m^(-1/3)*rho_atm*v^2 + g*cos(z)     (drag, and gravity along the path)
dl/dt = v
```

- `K = Gamma*A*rho_m^(-2/3)` is the shape-density coefficient: the drag coefficient `Gamma`, the shape
  factor `A` and the bulk density `rho_m`. A larger `K` means more drag and more mass loss for a given mass.
- `sigma` is the ablation coefficient, plus the erosion coefficient `eta` while the fragment erodes.
- `rho_atm` is the air density at the height of the fragment.
- The cross-section goes as `m^(2/3)`, so the fragments keep their shape. The shape change coefficient `mu`
  (`shape_change_coeff` in the saved constants, 2/3 by default) changes this for the main fragment and the
  fragments, down to 0, when the cross-section stays the same while the mass ablates. `K` is then multiplied by
  `(m/m_s)^(mu - 2/3)`, where `m_s` is the mass of the fragment at its birth. A fragmentation entry which takes
  mass from a fragment keeps the shape it has then, so `m_s` decreases in proportion to the mass. The grains keep
  2/3. This `mu` is not the `mu` in the ionization below, which is the mean mass of an atom.
- `z` is the local zenith angle of the path, and `g` the gravity at the height of the fragment.

The light `I` and the ionization `q` come from the mass loss and from the slowing down by the air:

```
I = -tau*(v^2/2*dm/dt + m*v*dv_air/dt)
q = -beta/(mu*v)*dm/dt
```

where `tau` is the luminous efficiency and `beta` the ionization coefficient, both of which depend on the
speed (and `tau` also on the mass for some of its types). A fragment slower than `v_kill` gives no light and
no ionization, as the formulas of both are out of their range there.

The height comes from the length: the path is a straight line in space from the beginning height at the
beginning zenith angle, so the height follows the curvature of the Earth, and gravity pulls the fragment
below the line (next section). The vertical and horizontal components of the velocity turn with the local
vertical along the line. A grazing fragment climbs after the lowest point of the line and keeps ablating, and
it leaves the simulation when it climbs above the beginning height.

## The drag coefficient: 0.78 for fireballs, 1.21 for faint meteors

The simulation only uses the product `Gamma*A` of the drag coefficient and the shape factor. MetSim starts with 1.21,
which is right for faint meteors. **For fireballs, choose `Fireballs` in the menu `ΓA` of the GUI**, which sets 0.78:

| Meteor | `Gamma*A` | Menu `ΓA` in the GUI | Prior file |
|---|---|---|---|
| Faint meteors, up to a few mm | 1.21 | `Faint meteors` (default) | no lines needed |
| Fireballs, larger than a few cm | 0.78 | `Fireballs` | `gamma,1.0,fix` and `shape_factor,0.78,fix` |
| Any other value | | `Custom`, and type the value below | `gamma,1.0,fix` and `shape_factor` with the value |

`Gamma` is half of the drag coefficient `C_d` used in aerodynamics. The menu only changes `A` (`shape_factor` in the
saved fit) and leaves `Gamma` at 1. The dynamic pressures in the GUI then stay `rho_atm*v^2`, the form in which the
strengths of meteoroids are usually published. The `Gamma` of a fragmentation entry is multiplied by the same `A`, so 1 is
also the usual value there. An older fit with another `Gamma` keeps it, and the menu shows its product. The masses of
fireballs elsewhere in WMPL use the same 0.78 (`wmpl.Utils.Physics.GAMMA_A`).

The value matters: for the same deceleration, the mass goes as `(Gamma*A)^3` and the density as `(Gamma*A)^1.5`. A
fireball modelled with 1.21 instead of 0.78 needs 3.7 times the mass or 1.9 times the density.

![The drag of a sphere with height, the constant value which returns the right density, and the Winchcombe fireball](figures/MetSim_drag_coefficient.png)

*(a) The drag coefficient of a sphere at 20 km/s. (b) Simulated stones with 0.78 in dense air and 1.21 in thin air, fitted
with one constant value: the value which gives the right density. (c) The misfit of the Winchcombe fireball for different
constant values.*

**Why there are two values.** Around small meteoroids high in the atmosphere, the air molecules hit the surface one by
one (free molecular flow), and `Gamma` is about 1 for any shape. Around large bodies lower down, the air flows as a
continuous gas and is compressed in front of the body. There `Gamma` is 0.46 for a sphere and 0.83 for a cube which flies
with a face forward ([Carter et al. 2011](https://ntrs.nasa.gov/citations/20110016614)). The formula of
[Singh et al. (2022)](https://arxiv.org/abs/2012.04813) for a sphere gives the change in between, shown in panel (a). At
20 km/s, a 20 cm body goes through it between about 101 and 90 km, long before it slows down, so one constant value is
enough for a fireball.

**Where 0.78 comes from.**

- The Canadian fireball network used `C_d = 1` and a brick with sides 2:3:5 which flies with its largest face forward
  ([Halliday et al. 1996](https://doi.org/10.1111/j.1945-5100.1996.tb02014.x)). This is `Gamma = 0.5` and `A = 1.55`, so
  `Gamma*A = 0.78`.
- [Borovička et al. (2020)](https://doi.org/10.3847/1538-3881/ab9608) use 0.8 as the standard value for fireballs of the
  European Fireball Network. [Henych et al. (2026)](https://arxiv.org/abs/2512.14516) use 0.8 for Geminid fireballs and
  `Gamma = 1` for faint Geminids.
- For stones which tumble, a simple calculation (Newtonian flow averaged over all orientations) gives 0.69 for a cube and
  0.74 for the 2:3:5 brick, compared to 0.56 for a sphere.
- Meteorites whose mass is known give 0.55 to 1.10, with a mean of 0.78: four stones of Innisfree 0.79, 0.55, 0.97 and
  0.72 (from the mass ratios in [Halliday et al. 1984](https://doi.org/10.1126/science.223.4643.1405)), Lost City 1.10
  ([Ceplecha et al. 1998](https://doi.org/10.1023/A:1005069928850)) and Winchcombe 0.55 near the end
  ([McMullan et al. 2024](https://doi.org/10.1111/maps.13977)).
- One constant value for the whole path of Winchcombe is best at 0.77, and values from 0.67 to 0.91 fit almost as well.
  The misfit with 1.21 is 1.5 times larger, see panel (c).

**How uncertain it is.** The shape differs from stone to stone, so `Gamma*A` of a single fireball is only known to about
30%, which is a factor of 2 to 3 in a mass from the deceleration alone. Fit it only if something else gives the mass, such
as a well calibrated light curve or a [recovered meteorite](../Dynesty/README.md#recovered-mass-and-calibration-error).
Otherwise keep 0.78.

**Sizes in between.** A body of a few mm to a few cm can go through the change while it is observed. In panel (b), one
constant value returns the right density at:

| Diameter | 18 km/s | 35 km/s | 60 km/s |
|---|---|---|---|
| 1 mm | 1.21 | 1.21 | 1.21 |
| 3 mm | 1.03 | 1.21 | 1.21 |
| 5 mm | 0.89 | 1.18 | 1.21 |
| 1 cm | 0.82 | 0.98 | 1.21 |
| 3 cm | 0.78 | 0.82 | 1.27 |
| 10 cm | 0.78 | 0.78 | 0.90 |

Use the nearest value for such a meteor, and make a second fit with the other end of the range to see how much the
density changes. The table is a guide and not a measurement: the formula was only tested up to about Mach 6 in the change
between the two kinds of flow, the vapour around the body is left out, and the simulated stones do not fragment.

## Gravity

Gravity does two things to a fragment:

- **Along the path,** `g*cos(z)` speeds the fragment up. For a fireball at 45 deg this is about 7 m/s for
  every second of flight. It is in the speed equation above, so it is also in the length.
- **Across the path,** `g*sin(z)` pulls the fragment below the straight line. The fragment gets a small
  speed across the path, which grows with `g*sin(z)`, and the air slows it down in the same way as it slows
  the fragment. The height of the fragment is the height of the straight line minus the vertical part of
  this drop.

Without drag, the drop is the free fall `g*t^2/2`. With drag it is smaller: a fireball that slows from
13 to 2.5 km/s drops by 86 m in 9 s, not 390 m.

### Simulating a meteor on another planet

`wmpl.MetSim.PlanetMeteor` shows how a meteor fitted on the Earth would look on another planet, e.g. on Mars:

```
python -m wmpl.MetSim.PlanetMeteor fit.json --trajectory trajectory.pickle --atmosphere mars.csv --planet mars
```

`fit.json` is the fit saved by the MetSim GUI or by the Dynesty fit, and `mars.csv` is the density profile of
the atmosphere ([see below](#the-density-profile)). To try it on the example files, run this in the folder of the
repository:

```
python -m wmpl.MetSim.PlanetMeteor \
    wmpl/MetSim/examples/20100228_222447_Kosice/20100228_222447_sim_fit.json \
    --trajectory wmpl/MetSim/examples/20100228_222447_Kosice/20100228_222447_trajectory.pickle \
    --atmosphere wmpl/MetSim/examples/mars_atmosphere_example.csv --planet mars --output_dir .
```

The script prints what it does and saves two files next to the fit, or in `--output_dir`:

- `fit_mars.json`, the simulation on the planet. It opens in the GUI like any other fit, and the GUI keeps the
  atmosphere, the gravity and the radius of the planet. Copy it to another folder with the trajectory first, as
  the GUI saves its latest fit next to the trajectory and would write over the one for the Earth.
- `fit_mars.png`, the two light curves against the height.

It can also compute if [a camera would detect the meteor](#would-a-camera-detect-it) on the planet.

**The encounter is hypothetical.** A meteoroid which hit the Earth has a node of its orbit at the Earth. To
hit Mars, its orbit first has to precess until a node is at the orbit of Mars.

![Winchcombe on the Earth and on Mars](figures/MetSim_planet_winchcombe.png)

*The simulated light curve of the Winchcombe fireball on the Earth and as it would look on Mars. The density of
the atmosphere of Mars is from the Mars Climate Database. The last three fragmentations do not happen on Mars,
because the dynamic pressure does not get high enough.*

What changes on the planet:

- **Speed.** The [entry speed](PlanetEncounter.md) is computed from `a`, `e` and `i` of the trajectory. The
  mean speed is used, and the range along the orbit is printed. Give another orbit with `--orbit A E INCL`, or
  the speed at the height of 180 km with `--speed` (km/s).
- **Zenith angle.** It is the same as on the Earth at the height of 100 km. Give another one with `--zenith`
  (deg).
- **Atmosphere, gravity and radius.** They are those of the planet, and the rotation of the Earth is removed.
- **Beginning and end.** The simulation begins at 180 km. It ends at the bottom of the density profile, as the
  thin air lets large fragments get much lower than on the Earth.
- **Heights of the erosion and of the fragmentations.** They are moved, as described next.

The meteoroid itself stays the same: its mass, density, ablation and erosion coefficients, grains and
compressive strength. The zero-magnitude power `P_0m` also stays, and `--p0m` (W) changes it.

#### How the heights are moved

A fit says that the erosion starts at e.g. 95 km. That height means nothing on Mars, where the air at the ground
is almost 100 times thinner. So the script finds out what the meteoroid felt at that height on the Earth, and
looks for the height on the planet where it feels the same. `--condition` chooses what is compared:

| `--condition` | What is the same on both planets |
|---|---|
| `dynamic_pressure` (default) | `density*speed^2`, the pressure which breaks the meteoroid |
| `density` | The density of the air |
| `energy` | The energy received from the air per unit cross-section since the beginning |

This is done for the start and the change of the erosion (`erosion_height_start` and `erosion_height_change`)
and for every entry of the fragmentation file (`A`, `M`, `F`, `EF` and `D`). For the Winchcombe fireball:

```
Heights moved to where the dynamic pressure is the same:
                      Earth (km)         kPa    Mars (km)
A                         66.000       22.44       51.713
EF 0.2 %                  65.300       24.77       50.756
EF 1 %                    62.000       38.92       46.173
EF 1.5 %                  59.000       57.69       42.066
EF 36 %                   56.250       81.57       38.475
EF 46 %                   56.200       82.08       38.413
EF 20 %                   48.000       210.7       29.019
EF 30 %                   46.000       260.2       26.870
EF 30 %                   44.500       302.2       25.261
EF 37 %                   40.800       419.9       20.840
D 28 %                    35.100       567.4            -  not reached, at most 514.8
A                         35.100       567.4            -  not reached, at most 514.8
F 25 %                    34.900       573.1            -  not reached, at most 514.8

Earth: 13.64 km/s, peak magnitude -10.37 at 54.18 km (zero-magnitude power 1500 W)
Mars: 15.50 km/s, peak magnitude -10.91 at 36.34 km (zero-magnitude power 1500 W)
```

- The heights are moved one after the other from the top down. Each one depends on how much mass was lost and
  how much the meteoroid slowed down before it.
- The pressure is that of the fragment which breaks. An entry with a parent uses the path of that parent.
- If the condition is never reached on the planet, the event does not happen at all. The fragments it would
  have made do not exist, so their own entries do not happen either.
- A height which was not active on the Earth stays inactive. An example is an erosion change at 1 m, which the
  Dynesty fits use for no change.
- The dynamic pressure rises, reaches a peak, and falls as the meteoroid slows down, so most values are reached
  twice. The first height on the way down is taken. Only if the event was below the peak on the Earth it is
  also put below the peak on the planet. It is then marked with `on the falling side`.
- The disruption by the `compressive_strength` needs no moving, as MetSim compares it with the pressure itself.
- Entries for the way up of an Earth-grazer are not moved and are left out.

Moving a meteor from the Earth to the Earth gives back the same heights and the same light curve. The tests in
`wmpl/MetSim/Tests/test_PlanetMeteor.py` check this, and compare the heights in exponential atmospheres with
the exact ones.

#### The density profile

The file is a text table with two columns. `wmpl/MetSim/examples/mars_atmosphere_example.csv` shows the format:

```
height (km),density (kg/m^3)
0,2.000e-02
10,8.058e-03
20,3.246e-03
...
200,2.540e-10
```

- The first column is the height above the ground in km. If the highest one is 1000 or more, the heights are taken
  to be in m.
- The second column is the density of the atmosphere in kg/m^3. It has to be above zero.
- The columns are separated by commas, semicolons or spaces. Further columns, the header and comments after `#` are
  skipped.
- The heights can be in any order and with any step, but no height may be there twice. Between them, the density is
  interpolated as in an exponential atmosphere.
- The simulation begins at 180 km, so the profile has to reach this height. The simulation ends at the lowest
  height of the profile, so start the profile at the ground.

**The example only shows the format, so do not use it for science.** It is not a real atmosphere, but the formula
`density = 0.02*exp(-height/11)`. The density at the ground (0.02 kg/m^3) and the scale height (11 km) are round
values for Mars. The [NASA Mars fact sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html) gives
0.016 +/- 0.006 kg/m^3 and 11.0 km. The real atmosphere gets colder with height, so at the heights of meteors it is
much thinner than in the example.

For a real fit, make your own table. WMPL does not include one, because the data of the Mars Climate Database may
not be passed on. Get them from its [web interface](https://www-mars.lmd.jussieu.fr/mcd_python/):

1. Choose `Density (kg/m3)` as `Variable 1`.
2. Give the season (`Solar longitude (Ls)`), the `Local Time`, the `Latitude` and the `Longitude`, one value each.
3. Give a range as the `Altitude`, e.g. `0 60000`, and keep `m above surface` next to it.
4. Press `SUBMIT` and save the ASCII file linked under the plot. Its heights are in meters, which the script
   recognizes.
5. The interface gives a limited number of levels at a time. Repeat this for the next altitudes, e.g.
   `62000 120000` and `122000 200000`, and put the files together into one. No height may be there twice.

Give this file to `--atmosphere` as it is. The lines with `#` at the top of each part are skipped.

If you publish the results, cite Forget et al. (1999), *Improved general circulation models of the Martian
atmosphere from the surface to above 80 km*, JGR 104, 24155, and Millour et al. (2018), *The Mars Climate
Database (version 5.3)*, From Mars Express to ExoMars Scientific Workshop.

#### Would a camera detect it?

Give the limiting magnitude of a camera with `--limiting_mag`, and the script also computes if the camera would
detect the meteor on the planet. The other options describe the camera. By default, it is METEORCAM on the
LightShip-1 orbiter of ESA, right above the meteor. For the example files:

```
python -m wmpl.MetSim.PlanetMeteor \
    wmpl/MetSim/examples/20100228_222447_Kosice/20100228_222447_sim_fit.json \
    --trajectory wmpl/MetSim/examples/20100228_222447_Kosice/20100228_222447_trajectory.pickle \
    --atmosphere wmpl/MetSim/examples/mars_atmosphere_example.csv --planet mars --limiting_mag 4 --output_dir .
```

This prints:

```
Camera 5720 km above Mars, 0 km to the side, 15 fps
Peak apparent magnitude: -8.90 at a range of 5706.9 km
Brightest frame: -8.82 to -8.64 mag, depending on when the frames start
Consecutive frames brighter than the limiting magnitude 4.00: 143 to 144
Detected in at least 4 frames: yes
Limiting magnitude needed to always detect it: -8.36, which is 12.36 mag brighter than the limit
```

It also saves `fit_mars_detection.png`:

![Kosice on Mars seen from an orbiter](figures/MetSim_planet_detection.png)

*The Kosice fireball in the example atmosphere of Mars, seen from a height of 5720 km. The line is the
simulation, and the points are the frames of the camera.*

| Option | Meaning |
|---|---|
| `--limiting_mag` | Apparent limiting magnitude of the camera for **moving** objects. It turns this calculation on. |
| `--camera_ht` | Height of the camera above the surface (km), 0 for a camera on the ground. 5720 by default. |
| `--camera_dist` | Distance along the ground between the camera and the brightest point of the meteor (km), to the side of its path. 0 by default, with the camera right above or below this point. |
| `--fps` | Frames per second. 15 by default, the rate assumed for METEORCAM. |
| `--min_frames` | Number of consecutive frames in which the meteor has to be brighter than the limit. 4 by default. |
| `--extinction` | Extinction in the atmosphere (magnitudes per air mass) for a camera on the ground. 0 by default. |

How it is computed:

- **Magnitude.** The apparent magnitude is `m = M + 5*log10(range/100 km)`. The range is taken at every time step
  from the camera to the fragment which is the brightest at that time.
- **Horizon.** The planet hides the part of the path which is below the horizon of the camera. The peak is then
  the brightest point which the camera sees.
- **Extinction.** It is multiplied by the air mass, which is about `1/sin(elevation)` and at most 40 at the
  horizon. This formula was made for the Earth, so it is not accurate within a few degrees of the horizon.
- **Frames.** The magnitude of a frame is from the mean light during its exposure, which is `1/fps`. A flash which
  is shorter than a frame is therefore fainter in the frame than in the simulation.
- **Start of the frames.** The camera does not know when the meteor comes, so the script tries 100 evenly spaced
  starts of the first frame. If only some of them give enough frames, it prints e.g.
  `Detected in at least 4 frames: in 54 % of the cases`. The figure shows the frames for one start.
- **Needed limiting magnitude.** With this limit, the camera would just detect the meteor for every start of the
  frames. It shows how far the camera is from the detection, or how much it has to spare.

The light of a moving meteor is spread over many pixels, and the script does not compute this loss. The limiting
magnitude for stars is therefore too optimistic, so give the one for meteors.

The script does not check if the meteor is in the field of view. The magnitudes are in the band of the
zero-magnitude power, so choose `--p0m` for the band of the camera.

#### Limits

- The luminous efficiencies were measured or computed for the air of the Earth. How bright a meteor is in the
  CO2 atmosphere of Mars is not known well, so the magnitudes are less certain than the heights.
- The density of the atmosphere of Mars changes with the season, the time of the day, the place and the dust.
  Run the script with several profiles to see how much this matters.
- The same event at the same pressure is an assumption. Compare the three conditions to see how much depends
  on it. The peak of the Winchcombe fireball on Mars is at -10.9 mag and 36.3 km with the dynamic pressure, at
  -11.1 mag and 34.4 km with the density, and at -10.7 mag and 38.6 km with the energy.
- The planet is a sphere without rotation or wind.

The method follows Vovk et al. (2026), *From Earth Meteors to Mars: Predicting Where to See the First Martian
Meteors*, [arXiv:2608.16558](https://arxiv.org/abs/2608.16558).

In Python, `simulateOnPlanet()` of the same module gives the two simulations and the moved heights, and
`apparentMagnitudes()`, `frameMagnitudes()` and `detectInFrames()` compute what the camera sees. To change
the planet by hand, set `g0` (m/s^2), `r_earth` (m) and the density table (`atm_table_ht`, m, from the bottom
up, and `atm_table_log10_rho`) in the constants.

## Stepping through time

The equations of a fragment which erodes or changes its shape cannot be solved on paper, so the simulation
takes them in steps of `dt`. In each step, the mass, the speed and the length of the main fragment and of the
fragments are advanced **together** with the 4th order Runge-Kutta method (`ablationStepRK4()` in
`MetSimErosionCyTools.pyx`). The grains take the same steps, but from the solution of their motion (see
[The motion of the grains](#the-motion-of-the-grains)):

1. Take the rates of change at the start of the step.
2. Use them to estimate the state half a step later, and take the rates there. Do it twice.
3. Estimate the state at the end of the step, and take the rates there.
4. Advance by a weighted average of the four rates.

The light and the ionization are integrated in the same way, as two more quantities that change with the
mass and the speed, so the light of a step is the energy radiated over the step divided by the step.

At each of the four stages, the air density is taken at the height where the fragment would be at that
stage. This matters: a fast meteor descends by 50-150 m in one step, and the air density changes by 1-2 %
over that distance, so the density at the start of the step is not good enough.

A small fragment deep in the atmosphere can lose most of its mass or speed within a fraction of a step. A step
which would change the mass or the speed by more than 30 % is split into two halves, and again if needed,
until every piece resolves the motion, and the pieces get longer again once it does. Larger fragments are
never split, as they change by much less than that in a step.

The erosion starts and changes at given heights, and the fragmentation entries are applied at given heights.
The step in which a fragment passes such a height is taken in parts: the first part ends a millimetre below
the height, the change is made there, and the next part takes all fragments to the end of the step
(`splitTimeStep()` in `MetSimErosion.py`). Without it, the change would be made at the end of the step, up to
`v*dt` further along the path (75 m at 15 km/s and 5 ms). Moving the height by less than that could then change
nothing, and moving it a little more would change the light curve in a jump, which a fit cannot follow.

The results are still given once per step, at its end, so their times are equally spaced by `dt`. The light of
a step taken in parts is the average of the parts. A fragment which ends in one of the parts, e.g. one that
turns completely into dust, keeps the height and the length at which it ended. The time saved for a
fragmentation entry is the exact time at which it was applied. If an entry is at the same height as the entry
of its parent fragments, it is applied up to one step after it.

The loop which takes every fragment through a step is written in Cython (`ablateAllCy()` in
`MetSimErosionCyTools.pyx`, called by `ablateAll()` in `MetSimErosion.py`), and the fragments are a Cython
class with typed fields, so that a step of a fragment runs without Python objects. The rare events, the
erosion into grains, the disruption, the fragmentation entries, the end of a fragment and the wake, are the
Python functions of `MetSimErosion.py`. The tests run the same loop in Python
(`wmpl/MetSim/Tests/MetSimErosionReference.py`) and check that it gives the same results to the last bit. The
loop in Cython runs 1.6-5.6 times faster on 24 saved fits (3.7 times in total).

![Speed of the loop in Cython](figures/MetSim_cython_speedup.png)

The substeps are also chosen so that few are wasted. Each fragment remembers the last substep which resolved
its motion and starts the next step from it, instead of from the full step. After a resolved substep, the
next one is twice as long only if the last one changed the mass and the speed by at most half of the 30 %
limit, as a substep which changed them by more would fail when doubled. This made the Dynesty runs 1.9 times
faster (median of 41 runs) and the 24 saved fits 1.3 times faster in total, and changed their light curves by
at most 0.01 mag and their lengths by at most 0.3 m. The figure shows the largest change of every case against
the loop before, where a change of 1e-14 mag or 1e-7 m is none.

![Speed and change of the results of the substeps](figures/MetSim_rk4_substeps.png)

## The motion of the grains

A simulation has one main fragment, a few fragments and thousands of grains, so 97-99 % of all steps are steps
of grains. A grain is much simpler than the other fragments: it does not erode, does not break up and keeps its
shape. The equations of such a body have a solution. Dividing the mass loss by the drag gives the mass from the
speed alone,

```
m = m0*exp(sigma/2*(v^2 - v0^2))
```

which means that only the speed has to be followed. The light does not have to be integrated either, as it is the
part `tau` of the kinetic energy which the grain lost. The speed follows from the mass of the air the grain swept
up. Its full formula has exponential integrals, which are slow to compute and overflow for fast grains which
ablate easily, so MetSim takes its series in one step (`grainStepC()` in `MetSimErosionCyTools.pyx`):

```
e = K*m^(-1/3)*rho_atm*v*dt                 (part of the speed lost at the initial deceleration)
s = sigma*v^2/6
v_new = v*(1 - e + (1 - s)*e^2 + (-1 + 3*s - 4/3*s^2)*e^3 + (1 - 6*s + 43/6*s^2 - 2*s^3)*e^4)
```

The length is the integral of the same series over the step. The air density is taken once, at the height in the
middle of the step, instead of four times. The series is used while a grain loses at most 10 % of its speed and
20 % of its size (the cube root of the mass). A step in which it would lose more is taken in parts, until the mass
is below `m_kill` or the speed below `v_kill`, and the light is taken only until then. `tau` and `beta` are
taken at the mean square of the speed, or averaged over the step if the grain changes a lot in it. They are
interpolated from a table, which is made from the same functions which the other fragments use.

Everything else is as before. The grains are still fragments in the same loop, with the same releases, gravity,
wake, ionization and light curves of the fragmentation entries, and nothing has to be chosen or set. The main
fragment and the other fragments are still integrated, as they erode, change their shape and break up, and there
are few of them. The idea to use the closed form of the ablation of a single body comes from Eloy Pena-Asensio's
pull request #259, a simulation built on the alpha-beta solution.

![Light curve of Winchcombe, its change, and the speed](figures/MetSim_grain_solution.png)

The figure shows the simulated light curve of the Winchcombe fireball, and how much it changes with the solution
instead of the integration (blue). This is at most 0.00004 mag, and much less than the error of the 5 ms step
itself, which is the change to a step of 0.2 ms (grey). Changes below 1e-7 mag are not shown. The table compares
saved fits at a step of 5 ms with the integration at 0.2 ms, in frames of 1/30 s within 3 mag of the peak. The
light error is the median and the largest one, and the time is the one of a simulation on one core.

| Fit | Light error, integrated (mag) | Light error, solution (mag) | Time, integrated (ms) | Time, solution (ms) | Faster |
|---|---|---|---|---|---|
| Winchcombe | 0.0003 / 0.013 | 0.0003 / 0.013 | 437 | 83 | 5.3x |
| Golden | 0.0001 / 0.002 | 0.0001 / 0.003 | 292 | 53 | 5.5x |
| Kosice (example) | 0.0002 / 0.003 | 0.0002 / 0.003 | 887 | 216 | 4.1x |
| CAMO meteor | 0.0003 / 0.004 | 0.0003 / 0.004 | 237 | 43 | 5.5x |
| 2022 WJ1 | 0.0001 / 0.011 | 0.0001 / 0.010 | 222 | 64 | 3.5x |
| Alberta | 0.0008 / 0.007 | 0.0008 / 0.007 | 57 | 15 | 3.8x |

The length of the leading fragment changes by less than 0.02 m in these fits. In 120 simulations with random
parameters, from faint meteors to fireballs of 10 tonnes, the light changes by 0.00003 mag at the median. It
changes by up to 0.012 mag for fine dust deep in the atmosphere, where the integration was less accurate than
the solution. One call of the likelihood of the nested sampling of a faint meteor is 4.7 times faster, and the
logarithm of the likelihood changes by less than 0.1 close to the best fit. The gain depends on how many grains
there are: it was 1.1-7.3 times in 14 more saved fits (3 times at the median), with the same accuracy. A
simulation without grains is as fast as before.

## Erosion into grains

A fragment that erodes loses mass to grains at the rate `-K*eta*m^(2/3)*rho_atm*v^3`, where `eta` is the
erosion coefficient. The grains have masses between `erosion_mass_min` and `erosion_mass_max`, with a
power-law (or gamma) distribution of masses set by the mass index. The range of masses is split into bins,
`erosion_bins_per_10mass` per factor of 10 in mass, and every bin releases grains of one mass.

In one time step a fragment often erodes less mass than one grain of a bin, especially the bins of the
largest grains. So every bin keeps count of the fraction of a grain it has gathered over the steps, and
releases a grain when it has gathered a whole one. When the fragment ends, whatever fractions are left in
the bins are released as fragments that stand for a fraction of a grain. This way:

- all of the eroded mass ends up in grains, and
- the grains have the same masses whatever the time step.

### Fractions of grains

A meteoroid which erodes into a few large grains releases them one by one, so its light curve, lag and wake jump
if a small change of a parameter releases a grain one step earlier or later. This is right for one meteoroid, but
it makes automatic fits difficult. With `erosion_grain_fractions` set to `true` in the JSON file with the
constants (`false` by default), every bin releases its fraction of a grain in every step instead. The simulation
is then the average of many meteoroids with the same parameters and changes smoothly with them:

- The leading fragment is where the grains, counted from the front, add up to one. There can be some light in
  front of it, from the grains which only some of the meteoroids have there.
- The light curve, the lag and the wake are the same as with whole grains if there are many grains, and differ if
  there are only a few large ones. In five meteors measured with CAMO, the light changed by up to 12 % and the
  leading fragment by up to 110 m, but by less than 5 m in three of them. So compare a fit only with simulations
  which use the same option.
- A disruption still makes whole fragments.
- The simulation takes 2 to 4 times longer.

`wmpl.Dynesty` turns the option on if it fits the wake.

### Time at which the grains are released

The grains eroded in a step leave the fragment all through it. They are released together in the middle of the
step, with the motion which the fragment has there, and they ablate for the other half of the step. If they
were released at the end of the step, all of their light would come late, by about a third of the step
(`0.34*dt`, or 1.7 ms at 5 ms).

| Eroding meteoroid | Error of the light curve at 5 ms, released at the end | Released in the middle |
|---|---|---|
| 2e-5 kg at 40 km/s | 0.07 mag | 0.001 mag |
| 2e-5 kg at 65 km/s | 0.10 mag | 0.001 mag |
| 100 kg at 15 km/s | 0.02 mag | below 0.001 mag |

The errors are the 95th percentiles of the difference from a simulation with a step of 0.2 ms (0.5 ms for the
100 kg meteoroid), averaged over frames of 20 ms, for the part of the light curve within 4 mag of the peak. A
disruption by the dynamic pressure (`disruption_on`) still happens at the end of a step, one to two steps after
the pressure exceeds the strength.

A fragment which ends because it is too slow (`v_kill`), too low (`h_kill`) or too far (`len_kill`) does not
release the grains of its last step, as grains with its speed and height would end soon after. Neither does a
fragment which climbs above the beginning height, as its grains would leave the atmosphere with it.

The wake (`compute_wake`) has the light of all fragments which shine in the step, also of the grains which are
released or end in it, so the light of the wake adds up to the light curve. As the luminosity is the average
over the step, the fragments are placed where they were in the middle of it. This works for meteors, but very
fine grains (below about 1e-9 kg) of a fireball below 45 km slow down and end within one step. Their wake needs
a smaller step.

The figure shows it for a 1e-7 kg meteoroid. On the left, the share of the eroded mass that goes into
grains of each mass, at a 5 ms and a 0.5 ms step. If every step rounds the number of grains in a bin down
and passes the rest to the next smaller bin (orange), the smaller the step, the more mass ends up in the
smallest grains, and up to 5 % of the mass is lost. With the bins keeping their fractions (blue), the
distribution is the same at any step, and so is the light curve (middle and right).

![Grain masses and light curves at different time steps](figures/MetSim_grains.png)

## Fragmentation entries

The [fragmentation file of the GUI](MetSimGUI.md#fragmentation-file) lists events at given heights:

| Type | What it does |
|---|---|
| `M` | Changes the main fragment: ablation coefficient, Gamma, erosion coefficient, grain masses, mass index. The erosion coefficient of the entry is kept from its height down; the height-dependent erosion coefficient (`erosion_height_change`) no longer applies to the main fragment after that. |
| `A` | Changes the ablation coefficient and Gamma of all fragments. |
| `F` | Splits off single-body fragments with a percentage of the mass of the main fragment, at most 100 %. A Gamma given in the entry is the drag coefficient of the new fragments. |
| `EF` | Splits off eroding fragments. The mass index is 2.0 if none is given. A Gamma given in the entry is the drag coefficient of the new fragments and of their grains. |
| `D` | Releases dust grains with a percentage of the mass. The mass index is 2.0 if none is given. A Gamma given in the entry is the drag coefficient of the grains. |

The figure shows an `M` entry at 95 km that sets the erosion coefficient to 0.6 s^2/km^2. The new
coefficient must stay below 95 km (left, blue), and it changes the light curve (middle). On the right, the
count of active fragments, which ends the simulation when it reaches zero, must match the fragments that
are really active, also after a disruption.

![Fragmentation entries and the count of active fragments](figures/MetSim_fragmentation.png)

The fragments made by an `F` or `EF` entry with a name can break again. An `M`, `F`, `EF` or `D` entry with
that name as its parent is applied to each of these fragments, instead of the main fragment, when the fragment
passes the height of the entry, and its mass percentage is of that fragment. An `M` entry with an erosion
coefficient also starts the erosion of the fragments of an `F` entry. An `A` entry changes all fragments, so it
cannot have a parent. This writes a fragmentation cascade like that of the semi-empirical model of Borovička
et al. (2013, 2020), in which groups of fragments made high up break into dust further down. Their model of
the Košice fall (Borovička et al. 2013, MAPS 48, 1757, Table 5) needs this: 1300 of its 3500 kg go into groups
of 5 and 10 kg fragments at 55 km, which break at 34-37 km. Without them breaking, the 190 fragments would
reach the ground as 3 and 6 kg meteorites.

This model of the Košice fall is in `wmpl/MetSim/examples/20100228_222447_Kosice`, with the entries in
`metsim_fragmentation.txt`. Copy the folder and open it with the GUI, which writes its files into the folder of
the trajectory:

```
python -m wmpl.MetSim.GUI 20100228_222447_trajectory.pickle --lc 20100228_222447_lc.csv --load .
```

The largest fragments end with 6.46, 1.94 and 0.34 kg, against 6.5, 2.0 and 0.34 kg in Table 5. The `README.md`
of the folder gives the source of each file and parameter. The trajectory is not a solution of the original
measurements, which are not published, but was made from the published lengths.

The names and the parents are two optional columns of the fragmentation file, `Name` and `Parent`, after the
mass index. The GUI only writes them if an entry uses them, because older versions of WMPL cannot read a file
with these columns, and would write it back without its entries.

With "Show individual fragments" checked in the GUI, a run also keeps the light, the motion and the mass of
the fragments of every entry. Each `F` and `EF` entry has its own color in the magnitude, velocity and lag
plots, and in the plots of the mass loss and of the luminous efficiency. The label at the end of a line is the
name of the fragments, or the type and the number of the entry (e.g. `EF2` for the second `EF` entry) if it has
no name. The grains and the dust are dashed, in the color of the fragments they come from, and red if they come
from the main fragment. A star on the light curve marks where fragments with a name break again. If an entry
makes several fragments, the light is that of all of them, and the velocity, the lag and the mass are those of
the leading one.

## Checks against an exact solution

The tests in `wmpl/MetSim/Tests/test_MetSimGravityDrop.py` and `test_MetSimIntegration.py` solve the motion
of a single body in a completely different way: in the plane of its path, in a frame fixed to the centre of
the Earth, with the full central gravity, the same drag and mass loss as MetSim, and an adaptive
high-accuracy integrator (`scipy.integrate.solve_ivp`, DOP853, relative tolerance 1e-11). This is as close
to the exact answer as we can get. MetSim is compared to it in height and speed at the same time.

![Errors of MetSim against the exact solution as a function of the time step](figures/MetSim_integration.png)

Three bodies are shown: a 1 g meteor at 30 km/s, a 0.01 g meteor at 60 km/s and a 1000 kg fireball at
15 km/s. If the mass and the speed are stepped separately with the air density held at the start of the
step (orange), the errors shrink only in proportion to the step, and at the default 5 ms step the 1 g
meteor is off by up to 65 m/s in speed and 34 m in height. Stepped together with the density at every
stage (blue), the errors are a few cm and cm/s at the default step. For the 1000 kg fireball, the 0.3 m
that is left in height does not change with the step: it is the difference between "a straight line plus a
drop" and the full motion under central gravity over 100 km of path, and is far below what can be measured.

## Old fits run again

24 saved MetSim fits of real events (GMN meteors, CAMO meteors, fireballs, USG events and an earthgrazer)
were run with their own time step and with a 10 times smaller one. A fit is only meaningful if it does not
depend on the time step, as the time step is a numerical choice, not physics.

![How much each old fit changes when the time step is divided by 10](figures/MetSim_timestep_fits.png)

With the mass and the speed stepped separately and the grains rounded down in every step (orange), the
eroding CAMO meteors changed a lot with the time step: the end height by up to 2.1 km, and the RMS of the
light-curve residuals of two Orionids went from 0.15 and 0.26 mag to 1.9 and 1.5 mag. The lag at the end of
a US fireball of 2025 moved by 1.2 km. These fits had been tuned, without anyone knowing, to the numerical
error of the time step. With the coupled steps and the grain bins (blue), the largest changes are 0.14 km
in the end height and 0.13 mag in the RMS of the residuals, 15 times smaller. What was left came from things
which happen at the end of a step: the start of the erosion, a fragmentation entry, or the end of a
fragment. The first two now happen at their heights (see [Stepping through time](#stepping-through-time)).
The largest change left in the lag, 0.3 km for the CAMO Lyrid, is of that kind: once the main
fragment is gone, the leading fragment is the leading grain, and the step in which it ends sets where the
lag stops (at 75 % of the path the two steps agree to 0.3 m).

The substeps also matter for short flares from fragmentation entries. Dust released deep in the atmosphere
burns up within a fraction of a step, and a step which does not resolve it loses 13-15 % of the light of the
flares of the 2022 WJ1 and the Ontario 2022 fireballs at their time step. With the step taken in parts, the
light in the flares is the same as with a 10 times smaller step, and their peaks are 0.3-0.4 mag brighter than
with the steps taken separately. The peak magnitude of a flare shorter than a step still depends on the
step, as the light of a step is its average over the step, but the light in the flare does not.

![Two old fits, before and after, each at its own time step and a 10 times smaller one](figures/MetSim_fit_examples.png)

The two CAMO Orionids show the light curve and the lag moving with the time step before (orange solid vs
dotted), but not after (blue solid vs dotted). The figure also shows that a fit made with the old code is
not exactly a fit with the new code (orange solid vs blue solid), so old fits of eroding meteors need to be
adjusted to be used with it.

## Choosing the time step

With the coupled steps, the default `dt = 0.005 s` follows the motion of a fragment to a few cm and cm/s
for meteors and fireballs, and the grains do not depend on it, so a smaller step does not change a fit.
Use a larger step only for long, slow events such as earthgrazers, and check the result once with a step
10 times smaller.

The start and the change of the erosion and the fragmentation entries do not depend on the step, as they are
made at their heights. The end of a fragment is still at the end of a step, up to `v*dt` further along the
path, and the disruption at a dynamic pressure (`compressive_strength`) one to two steps after the pressure
exceeds the strength.

The light of a step is its average over the step, but it is given at the height at the end of the step, so a
light curve against height is `v*cos(z)*dt/2` too low, e.g. 110 m at 60 km/s, 45 degrees and 5 ms. The
nested-sampling fits do not have this offset where the exposure of the camera is longer than the step, as the
light is averaged over the time of every frame.

A flare which is shorter than a few steps, e.g. of fine dust, needs a smaller step. Its light is averaged over
every step, so its peak changes with the time at which the flare starts within a step, by up to 0.2 mag for a
flare as short as one step. The total light of the flare does not change.

## Limits of the model

- The height comes from a straight line in space plus the gravity drop. For a long grazing path lasting
  minutes, this is not a substitute for integrating the full motion in three dimensions.
- The simulation runs in the frame of the ground, with the speed and zenith angle relative to the air
  (`constantsRelativeToGround()`), but the path is a straight line in that rotating frame, so the
  vertical Coriolis acceleration, `2*Omega*cos(latitude)*v_east`, is left out. It is up to about 5 % of
  `g`.
- `Gamma*A` is constant along the path, while the drag of bodies of a few mm to a few cm changes on the way
  ([the drag coefficient](#the-drag-coefficient-078-for-fireballs-121-for-faint-meteors)). The ablation coefficient
  should also change with the kind of flow, which is left out.
- The drag and the mass loss of a fragment do not depend on the other fragments, and the grains do not
  shield each other.
- The light of a step is its average over the step, so the peak of a flare shorter than a step depends on
  the step, while the light in the flare does not.
