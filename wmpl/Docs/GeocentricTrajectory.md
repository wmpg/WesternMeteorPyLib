# Trajectories and orbits of objects bound to the Earth

**`wmpl.Trajectory.GeocentricTrajectory`** solves the trajectory of an object which enters the atmosphere
below the escape velocity: a re-entering satellite, rocket body or piece of debris, or a natural object
temporarily captured by the Earth. The normal solver fits a straight line with small corrections for
gravity and drag, and computes a heliocentric orbit, which these objects do not have. A re-entry can last
minutes and cover a thousand kilometres on a path bent by gravity, so this solver fits a path propagated
under the gravity of the Earth and the drag of the air instead, and gives the orbit around the Earth
before the atmosphere.

## Table of Contents

- [Quick start](#quick-start)
- [The model](#the-model)
- [The drag models](#the-drag-models)
- [Command line reference](#command-line-reference)
- [Reading the report](#reading-the-report)
- [What the object is](#what-the-object-is)
- [Close encounters with the Moon](#close-encounters-with-the-moon)
- [Uncertainties](#uncertainties)
- [Geocentric or heliocentric](#geocentric-or-heliocentric)
- [Using it as a library](#using-it-as-a-library)
- [The geocentric pipeline](#the-geocentric-pipeline)
- [Data products and the private view](#data-products-and-the-private-view)
- [Limits](#limits)

---

## Quick start

Solve an object from the trajectory pickle of the normal solver:

```
python -m wmpl.Trajectory.GeocentricTrajectory /path/to/20261211_235805_trajectory.pickle
```

or from ECSV files, which are solved with the normal solver first:

```
python -m wmpl.Trajectory.GeocentricTrajectory /path/to/*.ecsv --cores 8
```

The report is written next to the input, as `<date>_<time>_geocentric_report.txt`, together with the
solution as `<date>_<time>_geocentric_trajectory.pickle` and the plots `<date>_<time>_geocentric_*.png`. The
outputs of the straight-line solver for the same event are not changed: the geocentric solver starts from them
and does not replace them.

REBOUND and REBOUNDx are needed (`pip install rebound reboundx`). They are not available on Windows and on
aarch64 Linux.

---

## The model

The straight-line solution of the normal solver is only the starting point. The fit then works with:

- **The state** (position and velocity in the Earth-centred inertial frame of date) at the time of the
  first point.
- **The ballistic coefficient** K (m^2/kg) of the drag equation dv/dt = -K*rho*v^2, the same coefficient as in
  [the drag fit](DragFit.md). K = C_d*A/(2*m), so a body with a larger K slows down faster.
- **The timing offsets** of all stations but the first one, relative to the times of the straight-line
  solution, each with a Gaussian prior of 0.1 s (`--clocksigma`), or held (`--holdclocks`). Free offsets
  trade off against the speed when a station has only a few points. The fit allows offsets up to 1 s
  and extends the path backward in steps of 1/32 s to cover the corrected times. The interpolation
  points stay fixed as a clock changes. This limits propagation under strong drag before the first
  measurement.

The state is propagated with REBOUND (IAS15) under the central gravity of the Earth, its oblateness (J2 and J4
from REBOUNDx) and the drag of the air, which rotates with the Earth. The air density comes from the
NRLMSISE model at the middle of the observed part. A re-entry can cross many degrees of latitude, so the
logarithm of the density also changes linearly with the distance along the ground track, between the MSIS
profiles at the first and the last observed points, and this change is extrapolated before and after the track
(up to 3000 km from its middle). On an observed track longer than 1000 km, MSIS profiles are made every 200 km
along it instead, and the log density is interpolated between them (constant beyond the ends). The drag fades out
with height, so the same propagation gives both the observed part and the orbit above the atmosphere. The drag is
computed by a compiled force (Cython, `wmpl/Rebound/GeocentricDragCy.pyx`), which is built on the first use like
the other Cython modules of WMPL. If it cannot be built, the same force in Python is used, which is about five
times slower.

The fit minimises the angles between the measured lines of sight and the directions to the propagated path, with
a robust loss. The angle of each point is split into the part along the apparent motion of the object, which also
takes up the timing errors, and the part across it, and each station has a noise of each part estimated from its
residuals. So the geometry is set by the precise part across the motion, as in the straight-line solver, and the
timing does not pull it. On a track longer than 10 s, all stations are used, including those the straight-line
solver rejected, as a station can look bad on a straight line only because it sees the curvature of the path; a
shorter track keeps the stations and points of the straight-line solution. A station whose residuals are more
than three times those of the other stations (and above 60 arcsec) is rejected and the fit is repeated, unless
the remaining stations do not see the first or the last third of the track, or the fit without it fails, in which
case all stations are kept.

A fit whose state at the first observed point is faster than 20 km/s, or lower than 10 km or higher than 500 km,
is rejected. On a track shorter than 10 s, the average speed of the stations on the fitted path is compared with
the one of the straight-line solution; if they differ by more than 10%, the fit has moved to another geometry (as
for two stations which see the track from almost the same plane) and is not trusted.

Each model is fitted from two starting states: the straight-line solution, and a fit to the first half of the
track, where the drag is the weakest. The better of the two is kept.

---

## The drag models

Three models of the ballistic coefficient are fitted, and the one with the lowest Bayesian information
criterion (BIC) is used:

| Model | Parameters | Suited for |
| :--- | :--- | :--- |
| constant K | one K | intact objects |
| two K values | K before and after a change at a fitted time | fragmentation, or a change of attitude |
| K changing along the track | log K changing linearly with time over the observed part | ablating natural objects, without photometry |
| K changing linearly along the track | K changing linearly with time over the observed part | as above |

K ranges from 5e-6 to 20 m^2/kg, so it covers the small meteoroids which decelerate the most. Above the observed
part K is kept at its value at the beginning, which is what matters for the speed and the orbit before the
atmosphere.

The two shapes of the change of K along the track give K at the first observed point, and so the speed before
the atmosphere, a few percent apart: on synthetic ablating objects whose K grows linearly, the log-linear shape
put the speed at 122 km 3-16 m/s too high. The Monte Carlo runs of these models therefore take each shape in
turn, so the uncertainty covers it.

In simulations of 52 re-entries (2 to 6 stations, 45 arcsec noise, see
`wmpl/Trajectory/Tests/GeocentricSimulation.py`), the speed at 122 km was recovered with a median error of
1.2 m/s (90th percentile 17 m/s), against 1.9 m/s (80 m/s) for the straight-line solver with its drag
correction. The straight line breaks down for strong drag (K around 0.05 m^2/kg), for fragmenting and
ablating objects, and for shallow entries.

---

## Command line reference

```
python -m wmpl.Trajectory.GeocentricTrajectory INPUT_PATH [INPUT_PATH ...] [options]
```

| Option | Meaning |
| :--- | :--- |
| `INPUT_PATH` | One trajectory pickle of the normal solver, or two or more ECSV files. |
| `-o`, `--output` | Output directory of the geocentric report and pickle. The directory of the first input by default. |
| `-r`, `--mcruns` | Number of Monte Carlo runs. 100 by default. |
| `--densityruns` | Number of the Monte Carlo runs of the density model, reported separately. 30 by default. |
| `--nodensitymc` | Do not make the Monte Carlo runs of the density model. |
| `-c`, `--cores` | Number of processes of the Monte Carlo runs. 1 by default. |
| `--noapogee` | Do not propagate back to the previous apogee. |
| `--encounterdays` | Time to propagate back to search for close encounters with the Moon (days), twice that if none was found by then. 365 by default. |
| `--noencounters` | Do not search for close encounters with the Moon. |
| `--nosurvival` | Do not do the survival test of the previous perigee passage, and always propagate back to the previous apogee and the close encounters. |
| `--noplots` | Do not save the plots. |
| `-x`, `--exclude` | IDs of stations not to use. |
| `--clocksigma` | Standard deviation of the prior of the timing offset of each station from the times of the straight-line solution (s). 0.1 by default. |
| `--holdclocks` | Do not fit the timing offsets, keep the times of the straight-line solution. |
| `-d`, `--dragmodels` | Drag models to fit: `constant`, `two_values`, `along_track`, `along_track_linear`. All by default. |

A fit of all models takes from tens of seconds to a few minutes, and each Monte Carlo run a few seconds, so
use several cores for the Monte Carlo.

---

## Reading the report

The report follows the order of the report of the straight-line solver (`Trajectory.saveReport()`), with the
geocentric quantities: distances in km, times in s and min, mean motions in rev/day, and the orbit around the
Earth in the equatorial frame of date. Its first line says `GEOCENTRIC TRAJECTORY SOLUTION`, so it is not taken
for the heliocentric report. Then:

- **Status flags.** All flags (see [What the object is](#what-the-object-is)), in three groups: those which apply,
  with the criterion, the measured values with their Monte Carlo spread and the thresholds; those which are
  undetermined, with the fraction of the Monte Carlo runs which meet the criterion; and those which do not
  apply, one line each.
- **Interpretation.** Two to five lines: what the object most likely is, the previous perigee passage, the
  apogee and the speed against the escape speed, the closest approach to the Moon, and the caveats.
- **Solution.** Geocentric, or heliocentric for the normal pipeline, with the reason (see
  [Geocentric or heliocentric](#geocentric-or-heliocentric)), the flag of the other solution and the fractions of
  the Monte Carlo runs unbound at the first observed point and at the entry interface, under each bound of the
  speed there.
- **Input measurement type, uncertainties type, reference JD.** As in the straight-line report. The
  uncertainties are given as `value +/- sigma, 95% CI [low, high]` from the Monte Carlo runs, followed by the
  formal sigma where there is one.
- **Starting solution.** The straight-line solution the fit starts from, in place of the plane intersections.
- **Least squares solution.** The state vector at the first observed point (ECI of date, J2000 and ECEF), its
  formal sigma and covariance matrix, and the timing offset of each station with its Monte Carlo spread and
  its prior.
- **Reference point, radiant and orbit at the first observed point.** The main result: the location, the
  apparent radiant in the inertial frame and relative to the ground (R.A., Dec, azimuth, elevation, speed,
  entry angle), and the osculating elements around the Earth: a, e, i, node, argument of perigee, true anomaly,
  the perigee and apogee heights above the WGS84 ellipsoid, the period, the mean motion, the geocentric
  Keplerian energy and the class of the orbit by its apogee. Then the covariance matrix of the elements. The
  perigee of a re-entering object is usually below the surface, as its orbit intersects the Earth.
- **Entry interface (122 km).** The same quantities, extrapolated back from the first observed point, with
  the duration and the length of the extrapolation, the speed the drag took off on the way, and the escape
  speed. For a natural object the values are those of the lower bound of the speed, with the difference of the
  upper bound as `(systematic +...)` after each value; for an artificial object those of the upper bound, with
  the lower bound in one line (see [Uncertainties](#uncertainties)). The orbit is marked UNCERTAIN if the
  extrapolation is longer than 1000 km, if the drag took off more than 100 m/s, or if the Monte Carlo spread of the speed at 122 km is above 50 m/s. In the review of the
  solver, the orbits of real re-entries seen at 80-95 km by timelapse cameras, extrapolated over 4,000-7,000 km
  of grazing path, had apogees of 1,000-400,000 km against 150-430 km from the TLEs, while those extrapolated
  over 1,400 km or less were right.
- **Previous perigee passage.** The survival test (see [What the object is](#what-the-object-is)).
- **Previous apogee.** The same quantities, propagated back with the drag and the tides of the Moon and the Sun,
  so they are those of the orbit before the last revolution. Not computed for an object which did not survive
  its previous perigee passage.
- **Drag model.** The chosen model, the BIC of all models, and the fitted K values with their spread.
- **Residuals.** The RMS of the residuals along and across the apparent motion.
- **Begin, end and lowest points.** Time, location, heights and speed, with their spreads.
- **Capture by the Earth** and **close encounters with the Moon**, see below.
- **Monte Carlo runs.** How many succeeded, the fractions unbound and surviving, and the classes of the runs.
- **Stations** and **Points.** As in the straight-line report: the location, the number of points, the heights
  of the first and last points, the RMS residuals along and across the motion, the noise of the fit and the
  timing offset of each station, and for every point the measured and fitted directions, the fitted position
  (with the height above the WGS84 ellipsoid, not above sea level as in the straight-line report), the
  measured length along the path and its lag, the speed and the residuals. The points of stations
  which were not used have `1` in the `Ignore` column.

The capture criterion of Granvik et al. (2012), after Kary & Dones (1996), which Shober et al. (2019) also
used for a fireball, is a negative geocentric Keplerian energy while within three Hill radii of the Earth (R_H
is about 1.5 million km, 0.01 AU). The report gives the energy at the entry interface and at the previous
apogee, the apogee distance in km and in Hill radii, and the fraction of the Monte Carlo runs which meet the
criterion. Any object which has long orbited the Earth also meets it, satellites included. Granvik et al.
(2012) call a captured object an orbiter (TCO) if it completes at least one revolution around the Earth after
the capture and a flyby (TCF) otherwise. The report also gives the length of the path propagated back from the
entry (up to a year, one revolution for an apogee far below the Moon), why it stopped, and whether and when
the object was unbound or beyond three Hill radii on it. The flag "possible temporarily captured object
(Granvik et al. 2012)" is set if it was, in the nominal solution and in at least half of the Monte Carlo runs,
and "bound for the whole backward span (N days)" if it was not in both.

### Plots

`saveReport()` also saves the plots, as the straight-line solver makes them where they make sense, all with
`geocentric` in the file name and `GEOCENTRIC` in the title:

- `_geocentric_all_angular_residuals.png`: the residuals along and across the motion of each station against
  time (open circles: points not used).
- `_geocentric_lags_all.png`: the lag of the measured length behind the speed at the first observed point, with
  the fitted path.
- `_geocentric_velocities.png`: the speeds between the measured points, with the fitted speed.
- `_geocentric_ground_track.png`: the observed part and the extrapolation from 122 km, and the stations.
- `_geocentric_speed_height.png`: the speed against the height from 122 km, with the escape speed and the speeds
  of the Monte Carlo runs at 122 km.
- `_geocentric_orbit.png`: the path back through the previous perigee passage in the plane of the orbit, in
  full and near the Earth.

---

## What the object is

Every bound object which enters the atmosphere has its osculating perigee inside the Earth, re-entries
included, so a perigee below the surface proves nothing. What tells the objects apart is whether the object
could have come out of its previous perigee passage.

### The survival test

The fitted state at the entry interface is propagated back with the drag and the tides of the Moon and the Sun,
past the previous apogee, to the previous perigee passage (`previousPerigee()`); the state of the lower bound of
the speed at 122 km (see [Uncertainties](#uncertainties)) without the drag, as its previous apogee. The lowest height of that
passage is the osculating perigee height where the path goes back into the air (the drag below 122 km changes
it by little compared with the heights tested), or the lowest point of the path if it stays above the air.
On a steep return toward Earth, the solver limits the estimated radial drop between checks to 2.5 km
near the atmosphere so that it can detect entry before backward integration reaches dense air.
The object survived the passage if it stayed above **80 km** (`SURVIVAL_MIN_HT`). In the drag model of the
solver, a passage from an orbit with the apogee at 36,000 or 150,000 km is the last one if it goes below
75-80 km for K = 0.003 m^2/kg, 80-85 km for K = 0.01, 90-95 km for K = 0.03, and 95-100 km for K = 0.1.
Satellites and rocket bodies (K of 0.003-0.01) therefore survive passages down to about 80 km, and they break
up at about 78 km. A decaying LEO, HEO or GTO object passed its previous perigee at 100-200 km, as the drag
lowered its orbit gradually, while a meteor at 10.5 km/s on a steep path had its previous perigee thousands of
km inside the Earth. The test also stops if the object left three Hill radii of the Earth (it arrived from
outside within the last revolution) or reached the surface of the Moon. It is done for the nominal solution
and for every Monte Carlo run.

If the object did not survive, the solver checks whether something could have changed its orbit within the
last revolution: a close encounter with the Moon (within 3 lunar Hill radii) on the way back, or a change of
the perigee distance by the tides over the last revolution at least as large as needed to lift the passage
above 80 km. If neither, the object is not propagated further: the previous apogee and the long search for
close encounters are skipped, in the nominal solution and in the Monte Carlo runs.

### The classes of the orbits

The orbit is classified by its apogee (`apogeeClass()`), at the entry interface, or at the first observed point
if the entry interface was extrapolated over a long grazing path through the air (longer than 1000 km with more
than 100 m/s of drag, as for the real re-entries whose orbits before the atmosphere were wrong), or if the orbit at
the first observed point stays below the entry interface (its apogee is below 122 km). For
orientation, the speed at 122 km of each class from the vis-viva equation:

| Class | Apogee | Speed at 122 km (km/s) |
| :--- | :--- | :--- |
| LEO | below 2,000 km high | below about 8.3 (7.8 circular) |
| MEO | 2,000-30,000 km high | 8.3-10.1 |
| HEO/GTO | 30,000-50,000 km high (GTO 35,800, Molniya 39,800) | 10.1-10.4 |
| high Earth orbit | up to 172,000 km from the centre, too far from the Moon for a close encounter | 10.4-10.85 |
| cislunar | inside the orbit of the Moon (384,400 km) | 10.85-10.98 |
| beyond the Moon | within the Hill sphere (1.5 million km) | 10.98-11.05 |
| beyond the Hill sphere | | above 11.05 |

### The interpretation

`classifySolution()` applies these rules in order to a solution:

1. Not geocentric (see [Geocentric or heliocentric](#geocentric-or-heliocentric)): a **heliocentric meteor**.
2. The state at the entry interface cannot be used, so neither can the path back from it: an **artificial
   re-entry** if the orbit at the first observed point is LEO or MEO, otherwise **undetermined**.
3. The path back intersects the Moon, or its last close encounter with the Moon is within one lunar Hill radius
   and more recent than any time the object was unbound or beyond three Hill radii of the Earth (a path which
   passed the Moon and then, going back, left the Hill sphere): **possible lunar ejecta**.
4. The path back was unbound or beyond three Hill radii while bound within three Hill radii at the entry (the
   criterion of Granvik et al. 2012), or the object arrived from beyond three Hill radii within the last
   revolution: **possible natural capture**.
5. A close encounter with the Moon precedes the entry: **possible lunar ejecta**. If no previous perigee
   passage was found, as for rule 2.
6. It survived the previous perigee passage: an **artificial re-entry** (LEO, MEO, HEO/GTO, high Earth orbit or
   cislunar) if the apogee is inside the orbit of the Moon, as a natural object cannot reach such an orbit
   without passing close to the Moon (any orbit changed by the Moon still passes through the point of the
   encounter) or through the air; otherwise a **possible natural capture**.
7. It did not survive it: if the tides could have lifted the previous perigee within the last revolution, a
   **possible natural capture** with the apogee beyond the Moon, otherwise **undetermined**. Without such a
   change: **artificial, possibly a controlled deorbit** if the orbit is LEO, as an engine burn within the last
   revolution lowers the perigee of a spacecraft into the air (as for Progress MS-31); **artificial object with
   an MEO/GTO-like orbit; previous perigee in the atmosphere (possible deorbit, breakup or measurement
   problem)** if it is MEO (apogee 2,000-30,000 km). A natural object is never on such orbits, and a meteor
   would have to be slower than the escape speed by 9% (1 km/s) or more, several times the systematic errors of
   the speeds of meteors. Otherwise a
   **physically inconsistent bound orbit**: "the previous perigee was N km inside the Earth, and no lunar or
   solar perturbation could change the orbit within the last revolution; most likely a heliocentric meteor
   whose speed is underestimated by X% (Y km/s below escape)", with Y the escape speed at 122 km minus the
   speed there, and X its fraction of the escape speed. A deorbit burn from a GTO would also be labelled
   inconsistent, as its speed differs from a slow meteor by only a few percent.

The interpretation of the report is the class of the nominal solution, with the fraction of the Monte Carlo
runs of the same class. A geocentric object whose nominal class fewer than half of the runs share is
**undetermined**, with the nominal class and the classes of the runs.

The class is decided under both bounds of the speed at 122 km (see [Uncertainties](#uncertainties)). An object
bound under the lower bound and unbound under the upper bound is analysed from the lower bound, and is a
heliocentric meteor under the upper bound. An artificial object keeps its K above the first observed point, so
it would be unbound too, and the artificial classes are not possible from the lower bound: the rules which give
them give a physically inconsistent bound orbit (a deorbit or an MEO-like object) or undetermined (an artificial
re-entry). If the two classes differ, the object is **undetermined**, with the
reason "bound under the lower speed bound, unbound under the upper bound" and the speeds of both bounds. A
physically inconsistent bound orbit under the lower bound agrees with the upper bound, as both say that it is
most likely a heliocentric meteor. The same holds for the Monte Carlo runs: a class which at least half of the
runs share under the lower bound, but fewer than half under the upper bound, is undetermined.

In the pickle, `geo_traj.interpretation` has the class `'class'`, the label `'label'`, the lines `'lines'` and
`'text'`, the fractions of all classes in the runs `'class_fractions'`, the values the rules used `'values'` and
the diagnosis of an undetermined object `'diagnosis'` (below); `'class_fraction_upper'` and
`'class_fractions_upper'` are the same under the upper bound and `'bounds'` the reason when the two bounds decide
differently. `geo_traj.interpretation_class` is the class alone, one of `heliocentric`, `artificial_reentry`,
`artificial_deorbit`, `artificial_meo`, `natural_capture`, `lunar_ejecta`, `inconsistent` and `undetermined`.

### Why an object is undetermined

When the class or a flag is undetermined, `uncertaintyDiagnosis()` says why, in the flag block of the report
("Why undetermined") and in `geo_traj.flags[name]['reason']` and `['diagnosis']`:

- the classes the Monte Carlo runs split between, with their fractions;
- the quantities which drive the split, ranked by the fraction of the runs which change their class and are on
  the other side of the boundary of the quantity: the energy at the first observed point against zero, the
  speed at 122 km against the escape speed, the apogee against 30,000 km (MEO) and against the orbit of the
  Moon, the previous perigee against 80 km, the closest approach to the Moon against 3 lunar Hill radii, and
  whether the extrapolation to 122 km is a long grazing path. Each is given with its Monte Carlo spread and its distance from the boundary in sigma;
- the trade-offs of the fit: drag models within 6 of BIC, a spread of K above 0.3 dex, clock offsets which
  spread by more than 10 ms, a spread of the 122 km speed more than three times the one at the first observed
  point (from the extrapolation);
- the limitations of the data: two stations, a convergence angle below 15 deg, a track shorter than 1 s, fewer
  than 40 points, residuals above 120 arcsec across the motion, or one station with more than 60% of the
  points;
- what would decide it, e.g. "a speed at 122 km known to 36 m/s (2 sigma from escape)", "a third station",
  "an earlier first point".

### The flags

The same rules are applied to every Monte Carlo run of the measurements (see [Uncertainties](#uncertainties)),
and each flag is decided on the fraction of the runs which meet its criterion: it **applies** if at least 90%
of the runs do, **does not apply** if at most 10% do, and is **undetermined** in between (without runs, the
nominal solution decides). Each flag is decided under both bounds of the speed at 122 km, and it is
undetermined if the two decisions differ, with a line `speed bounds: ...` which gives both and the fraction of
the runs bound under the lower bound only. The runs sample the uncertainty of
the solution, so a flag which 90% of them meet holds at about 1.3 sigma, and with 30 runs each limit allows 3
runs on the other side. The flags of the other solution ("heliocentric solution possible", "geocentric
solution possible") apply if more than 10% of the runs allow it, and those of the fit (poorly constrained,
departs from the straight line, stations rejected) apply or not.

| Flag | Criterion of a run |
| :--- | :--- |
| `viable_candidate` | VIABLE NATURAL GEOCENTRIC CANDIDATE: a possible natural capture or lunar ejecta, bound at 122 km |
| `artificial_reentry` | an artificial re-entry, including a possible controlled deorbit |
| `controlled_deorbit` | did not survive the previous perigee passage on a LEO orbit |
| `artificial_meo` | did not survive the previous perigee passage on a MEO orbit |
| `natural_capture` | a possible natural capture |
| `temporary_capture` | the capture criterion of Granvik et al. (2012) on the path back |
| `lunar_ejecta` | possible lunar ejecta |
| `close_lunar_encounter` | a passage within 3 lunar Hill radii on the way back |
| `intersects_moon` | the path back reaches the surface of the Moon |
| `inconsistent` | a physically inconsistent bound orbit |
| `previous_perigee_failed` | the previous perigee passage went below 80 km |
| `bound_backward` | bound for the whole path back |
| `heliocentric` | a heliocentric meteor |
| `heliocentric_possible` | more than 10% of the runs unbound at 122 km under the upper bound of the speed, for a geocentric object |
| `geocentric_possible` | more than 10% of the runs bound, for a heliocentric one |
| `extrapolation_uncertain` | the extrapolation to 122 km is longer than 1000 km, took off more than 100 m/s, or the spread of the speed at 122 km is above 50 m/s |
| `poorly_constrained` | fewer than 95% of the runs bound at 122 km, or a spread of the speed there above 150 m/s |
| `straight_line_departure` | a short track whose fit departs from the straight line |
| `stations_rejected` | stations rejected for large residuals |
| `drag_at_limit` | K at the limit of its range |

The runs of the density model are classified in the same way, and each flag of the report has a second line
with their decision, which is not used, e.g. `with the density-model uncertainty: 62% of the runs, the decision
would be: undetermined` or `..., the same decision`. The interpretation has the same line for the class, with the
spread of the speed at 122 km with and without the density model. The decision, the class, the fractions and
the spreads are compared with the measurement runs of the same seeds only (the seeds for which both runs
succeeded), so the difference is from the density model and not from the smaller number of its runs.

`geo_traj.flags` is a dictionary by flag name, in this order, with `'reason'` and `'diagnosis'` for an
undetermined flag (see above), `'bounds'` (why the two bounds of the speed decide differently, or None),
`'density'` (the decision of the runs of the density model: `'mc_fraction'`, `'state'` and `'text'`, or None),
`'title'`, `'state'` (`'applies'`, `'undetermined'` or `'does not apply'`), `'applies'`, `'mc_fraction'` and
`'mc_fraction_upper'` (under the lower and the upper bound, None without runs), `'summary'` (the
criterion with the measured values, their spreads and the thresholds), `'short'` (the deciding numbers in a
few words, as in the list of the flags which do not apply) and `'values'`, so a script can select the objects
from many pickles:

```python
from wmpl.Utils.Pickling import loadPickle

geo_traj = loadPickle(dir_path, file_name)
if geo_traj.flags['viable_candidate']['state'] != 'does not apply':
    print(file_name, geo_traj.interpretation['label'], geo_traj.flags['viable_candidate']['mc_fraction'])
```

---

## Close encounters with the Moon

The fitted state at the entry interface is propagated backward with the tides of the Moon and the Sun (DE430,
in the fixed axes of the propagation, the frame of date at the entry), past the previous apogee, to find the
close encounters with the Moon. The drag is left out: above 122 km it changes the speed of a meteoroid by a few
m/s at most, and an earlier perigee passage through the upper air on the path back is taken as an error of the
path, which in truth passed above the air. A state unbound at the entry interface, or one which cannot be used
(a long grazing extrapolation, see [What the object is](#what-the-object-is)), is not propagated back. The
propagation:

- goes on through earlier perigee passages which stay above the survival height (80 km), listed in the report
  (`passages`), and stops at one which goes lower;
- goes on through an excursion beyond three Hill radii of the Earth which comes back, and stops beyond ten
  Hill radii;
- stops at the surface of the Moon (a possible lunar origin);
- stops after 365 days (`--encounterdays`) if a close encounter was found by then, and otherwise goes on to
  twice that, as lunar ejecta reach the Earth up to two years after their launch.

The last close encounter before the entry, the most recent one, is the one reported and used, as the path before
it is the least certain; the closest approach of the whole path is also given. Temporarily captured objects
stay bound to the Earth for about nine months on average (Granvik et al. 2012), and the chaos of repeated lunar
encounters makes the backward path uncertain long before a year, which the Monte Carlo runs show: each run has
its own search, and the flags are decided on the fraction of the runs with a close encounter. An orbit whose
apogee stays far below the Moon (more than three lunar Hill radii inside its perigee distance) cannot pass close
to it, and is followed over one revolution only, which keeps decaying satellites fast.

For an orbit whose apogee at 122 km reaches the Moon (a natural candidate), the path back is analysed from both
bounds of the speed at 122 km (see [Uncertainties](#uncertainties)): K held at its value at the first observed
point, which is too fast for an ablating meteoroid, and no drag above the first observed point. On 140
synthetic lunar ejecta (K growing threefold over the track), the first was too fast by 14 m/s in the median, 44
m/s at the 90th percentile and up to 112 m/s, as a constant K fitted to an ablating meteoroid is several times
its K at the first observed point; the second was within +2 m/s in the median, +15 m/s at the 90th percentile
and +29 to -50 m/s at the extremes. The close encounter whose last passage is the most recent is taken from
either (with the capture criterion on the state of the bound it is from), and the survival test from the lower
bound if the fitted state did not survive. The report gives the
closest approach from each bound. An object bound only under the lower bound is analysed from it alone. The
routing is decided on the lower bound (see [Geocentric or heliocentric](#geocentric-or-heliocentric)), so the
bias of the upper bound no longer moves near-escape natural objects to the heliocentric pipeline (8 of the 140
ejecta did with the routing on the upper bound).

A close encounter is a passage within three Hill radii of the Moon (R_H = 61 485 km, relative to the Earth), the
criterion of the close encounters of `wmpl.Rebound.REBOUND`. A path which reaches the surface of the Moon (1737 km
from its centre) intersects the Moon, a possible lunar origin. The Sun is not searched, as the object stays
about 1 AU from it, and `wmpl.Rebound.REBOUND` does not give the Sun a Hill sphere either.

The report has a block with a one-line tag, which is easy to search for in many reports. This one is from a
synthetic object which passed 19 000 km from the centre of the Moon 2.6 days before it entered the atmosphere,
observed by four synthetic stations and solved with 20 Monte Carlo runs (see `test_GeocentricEncounters.py`):

```
Close encounters with the Moon (< 3 Hill radii), propagated back 11.87 days until the path re-entered the atmosphere
CLOSE ENCOUNTER: Moon, 0.303 lunar Hill radii, 2.55 days before entry (MC 100%)
    Closest approach to the Moon: 18617 km = 10.72 lunar radii = 0.303 lunar Hill radii (R_H = 61485 km)
    At 2024-10-16 17:12:11 UTC, 2.554 days before entry, speed relative to the Moon 1.468 km/s
    MC: closest approach 18704 km (16-84%: 17871 - 19341 km), 20 runs
    MC: the runs stay within 1 lunar Hill radius of the nominal path for 11.75 days before entry (median, 16th percentile 11.26 days)
```

Without an encounter the tag is `CLOSE ENCOUNTER: none, closest approach to the Moon ... lunar Hill radii (MC ...%)`,
and a path to the surface of the Moon adds `INTERSECTS THE MOON: yes, ... lunar radii (MC ...%)`. The Monte Carlo
runs give the fraction of the runs with a close encounter and an intersection, the spread of the closest distance,
and how long the runs stay within one lunar Hill radius of the nominal path, beyond which the backward path is not
determined by the measurements. The closest distance of a run is the one of its whole path back, and the smaller
one of the paths of the two bounds of the speed, as a run intersects the Moon if either path does.

In the pickle, `geo_traj.encounter` has the nominal last close encounter, or the closest approach without one
(`min_distance` in km, `min_lunar_radii`, `min_lunar_hill`, `jd`, `days_before_entry`, `rel_speed`, the
position of the object then `position`, `close`, `n_close`), the closest approach of the whole path
(`closest_lunar_hill`, `closest_days_before_entry`), `intersects` (the path of either bound reaches the Moon),
`span_days`, `end_reason`, `passages`, the bound it is from (`bound`), the closest approach from each bound
(`bounds`) and the last unbound time of the path of each bound (`unbound_days`); it is None for an object which
did not survive its previous perigee passage or is unbound at the entry interface. `geo_traj.encounter_mc` has
the Monte Carlo statistics (`close_fraction` and `intersects_fraction` of all runs, the runs which were not
searched counting as without one, `n_runs`, `n_searched`, `min_distance` as the 16th, 50th and 84th percentiles,
`coherent_days`), so a script can select the objects from many pickles:

```python
from wmpl.Utils.Pickling import loadPickle

geo_traj = loadPickle(dir_path, file_name)
nominal_close = (geo_traj.encounter is not None) and geo_traj.encounter['close']
mc_close = (geo_traj.encounter_mc is not None) and (geo_traj.encounter_mc['close_fraction'] > 0.5)
if nominal_close or mc_close:
    print(file_name, geo_traj.encounter['min_lunar_hill'] if nominal_close else None, \
        geo_traj.encounter_mc['close_fraction'] if geo_traj.encounter_mc else None)
```

The backward run uses the tides in Python, as the compiled force has no tides. It takes about a second
for a decaying satellite and a few seconds per month of propagation for an object far from the Earth, for the
nominal solution and for each Monte Carlo run.

---

## Uncertainties

Two uncertainties are given:

- **Formal**, from the covariance of the fit, for the values at the first observed point and at the entry
  interface. They include the measurement noise only.
- **Monte Carlo of the measurements**, from fitting again measurements resampled around the fitted path with
  the noise of each station along and across the motion, for the values at all three points. With K changing
  along the track, every other run takes the other shape of the change (see the drag models). These runs give
  the `+/-` and the confidence intervals of the report, and decide the routing, the class and the flags.
- **Monte Carlo of the density model**, a second set of runs (30 by default, `mc_runs_density`, or
  `--densityruns`) which take the same resampled measurements and also change the shape of the MSIS profile:
  the density is multiplied by exp(e*(h - h_mid)/20 km), with e drawn from a normal distribution with a
  standard deviation of 0.15 (a 15% error of the scale height per 20 km), and h_mid the height of the middle of
  the observed part, where K takes up a uniform error of the density. Such an error moves the speed at 122 km
  by 1-70 m/s, many times the spread from the measurement noise alone. On synthetic data, which use the true
  density, the spreads of these runs were 10-20 times the errors, and every natural object near escape was
  undetermined with them, while the measurement runs labelled the synthetic captures and ejecta correctly. So
  they are reported separately and do not decide: as `(density model +/- ...)` after each value of the orbit
  and radiant tables, as a block in the Monte Carlo section (the spreads of the speed and the energy at 122 km,
  the energy at the first observed point and the apogees, with and without the density model, the fractions
  unbound and the classes), and as a line under each flag (see [The flags](#the-flags)). In the pickle,
  `geo_traj.mc_results_density` has the runs and `geo_traj.density_mc` their statistics (`sigma` by epoch as
  `geo_traj.mc_sigma`, `unbound_fraction_first`, `unbound_fraction`, `survival_mc`, `encounter_mc`, `n_runs`),
  and `geo_traj.interpretation['density']` the decisions (`class_fractions`, `class_fraction`,
  `class_undetermined`, `flags`, `quantities`, and in `measurements` the fractions of the measurement runs of
  the same seeds). `density_shape_mc=False` (`--nodensitymc`) skips them.

The Monte Carlo runs whose path diverges on the way back to the entry interface are counted as unbound there.

The fitted state at the entry interface is extrapolated from the first observed point with K held at its value
there, which is the upper bound of the speed at 122 km, as the K of an ablating meteoroid was smaller before it
lost mass. The lower bound is the path back without the drag above the first observed point, with the energy of
the first observed point. On 140 synthetic lunar ejecta the lower bound was within +2 m/s of the truth in the
median (29 m/s at most), the upper bound too fast by 14 m/s in the median and up to 112 m/s. So:

- the routing is decided on the lower bound, and a class or a flag which the upper bound decides otherwise is
  undetermined (see [What the object is](#what-the-object-is));
- the reported state and orbit at 122 km and the previous apogee of a natural object (any class but the
  artificial ones, `entryBound()`) are those of the lower bound. The difference of the upper bound from it is
  given after each value at 122 km as `(systematic +...)`, and stored in `geo_traj.entry_systematic` (upper
  minus lower, by quantity), with `geo_traj.entry_bound` (`'lower'`). The Monte Carlo spreads and the formal
  uncertainties are those of the lower bound;
- an artificial object (an artificial re-entry, a possible controlled deorbit or an MEO-like object), whose K
  does not change before the first observed point, keeps the fitted state (`geo_traj.entry_bound` is
  `'upper'`), with the lower bound in one line of the report;
- `geo_traj.nominal` has both, `'entry_upper'` and `'entry_lower'`, and the previous apogees from both,
  `'apogee_upper'` and `'apogee_lower'`, as has every Monte Carlo run. The path back of a natural candidate is
  analysed from both (see [Close encounters with the Moon](#close-encounters-with-the-moon)).

---

## Geocentric or heliocentric

`geo_traj.routing` (from `routingDecision()`) says which pipeline an object belongs to, on the geocentric
solution rather than on the straight-line initial velocity, which underestimates the speed of slow meteors that
decelerate strongly:

1. A fit of a short track which departs from the straight-line solution is not trusted: normal pipeline.
2. Unbound at the first observed point: the drag before it only took energy away, so the object was unbound
   before the atmosphere too. Normal pipeline.
3. Bound at the first observed point, and extrapolated over more than 1000 km to the entry interface (a decaying
   satellite on a grazing path), or with the apogee of the orbit there below the entry interface (an orbit which
   stays in the air, which only the drag model extrapolates to 122 km): geocentric, with the orbit before the
   atmosphere marked as uncertain.
4. Otherwise the Monte Carlo runs at the entry interface decide: geocentric if at least half are bound under the
   lower bound of the speed there, without the drag above the first observed point (the nominal solution decides
   without Monte Carlo runs). This bound is nearly unbiased for ablating meteoroids, while the upper bound (K held
   at the first observed point) sent 8 of 140 synthetic near-escape lunar ejecta, bound in truth, to the normal
   pipeline. The lower bound keeps the energy of the first observed point, which also decides when its path does
   not reach 122 km (a low orbit) or the fitted path diverged on the way back, so every object bound at the first
   observed point goes to the geocentric pipeline. An object bound under the lower bound and unbound under the upper bound has the reason
   "bound under the lower speed bound, unbound under the upper bound", and the flag "heliocentric solution
   possible" with the fraction of the runs unbound under the upper bound. Its class is undetermined unless it is
   physically inconsistent (see [What the object is](#what-the-object-is)).

`routing['geocentric']` is the decision, `routing['geocentric_upper']` the decision under the upper bound,
`routing['reason']` the rule which made it, `routing['flag']` the flag for the other solution, and
`routing['bound_fraction_entry']` and `routing['bound_fraction_entry_upper']` the fractions of the runs bound at
122 km under each bound.

---

## Using it as a library

```python
from wmpl.Utils.Pickling import loadPickle
from wmpl.Trajectory.GeocentricTrajectory import GeocentricTrajectory

traj = loadPickle("/path/to", "20261211_235805_trajectory.pickle")

geo_traj = GeocentricTrajectory(traj, mc_runs=50, cores=8).run()

print(geo_traj.reportText())

first = geo_traj.nominal['first']
print(first['speed'], first['entry_angle'], first['perigee_ht'])

entry = geo_traj.nominal['entry']
if entry is not None:
    print(entry['speed'], entry['perigee_ht'], entry['period'])

print(geo_traj.routing['geocentric'], geo_traj.routing['reason'], geo_traj.routing['flag'])
print(geo_traj.interpretation_class, geo_traj.interpretation['text'])
```

`geo_traj.reportDict()` has all reported values. The pickle written by the command line loads back with
`loadPickle()` and makes the same report:

```python
geo_traj = loadPickle("/path/to", "20261211_235805_geocentric_trajectory.pickle")
print(geo_traj.reportText())
```

The pickle of an older version of the solver also gives the report and the plots. The quantities of its states
which that version did not compute (the radiant, the energy, the height above the mean sea level) are computed
from the saved state vectors, the saved values are not changed, and the parts which were never computed (the
interpretation and the flags, the survival test, the lower bound of the speed) are left out, so solve the object
again to get them. A solution from before the state at the first observed point was the main result (before the
solver was merged) has to be solved again.

---

## The geocentric pipeline

On the GMN server the objects bound to the Earth come from the correlator, which runs with `--geocentric`. A
simple solution of the correlator whose speed before the atmosphere is below the escape velocity is not
published with the meteors but put into the queue of the geocentric pipeline, with its observations paired
to it, and a second pairing finds the long passes whose stations the normal pairing does not pair (see
[Correlator.md](Correlator.md#objects-bound-to-the-earth)). A separate job solves the queue:

```
python -m wmpl.Trajectory.GeocentricCorrelate /srv/meteor/rms/gmn/extracted_data --auto --cores 4 \
    --logdir /home/gmn/traj_logs --lockdir /home/gmn/trajectory_solver_db
```

The first argument is the output folder of the correlator, the one with `trajectories/`, and the pipeline
keeps everything in `geocentric/` under it (or in `--geocentricdir`, which must then be the same as the
correlator's):

```
geocentric/queue/<traj_id>_trajectory.pickle          waiting to be solved
geocentric/queue/<traj_id>_trajectory.pickle.solving  being solved
geocentric/queue/done/                                 solved
geocentric/queue/failed/<name> and <name>.error.txt    the solver failed, with the error
geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/  report, pickle and plots
geocentric/summary/                                    summaries and the private index page
geocentric/logs/                                       logs, unless --logdir is given
```

In each pass the job solves the queued objects one by one, oldest first, with the defaults of the solver
(100 Monte Carlo runs, 30 runs of the density model, the previous apogee, the survival test and the close
encounters). It writes each solution to `queue/work/` first and then moves the folder into place, so the
summaries never read a half written one, and a new solution of the same object replaces the old folder. An
object is renamed to `.solving` while it is solved, so if the correlator queues it again in the meantime (e.g.
after a rebuild with more stations), the new input waits in the queue for the next pass.
After a pass which solved something, and at the start, it rebuilds the summaries and the index page (see
[Data products and the private view](#data-products-and-the-private-view)), so a separate
`GeocentricAggregate` job is not needed. Without `--auto` it makes one pass and exits.

| Option | Meaning |
| :--- | :--- |
| `OUTPUT_DIR` | Output folder of the correlator, with `trajectories/` (the data folder unless the correlator was given `--outdir`). |
| `--geocentricdir` | Root folder of the pipeline, if it is not `geocentric/` under `OUTPUT_DIR`. |
| `-a`, `--auto` | Go through the queue periodically. |
| `--autofreq` | Minutes between two passes in the auto mode. 10 by default. |
| `--timelimit` | Maximum minutes per queued object, including solver startup and output. Default 60. |
| `-c`, `--cores` | Number of processes of the Monte Carlo runs. 1 by default. |
| `-r`, `--mcruns`, `--densityruns`, `--nodensitymc` | As for the solver; its defaults by default. |
| `--noplots` | Do not save the plots of the solutions and of the summaries. |
| `--noaggregate` | Do not rebuild the summaries. |
| `--logdir` | Folder of the logs. `logs/` under the root folder by default. |
| `--lockdir` | Folder of the lock file. The queue folder by default. |
| `--add` | Put the given trajectory pickles into the queue, and exit. |

**What to expect.** A few objects a week: re-entries, and slow meteors whose straight-line speed is below
the escape velocity. With the defaults an object takes about 15 minutes on one core, a few minutes with
`--cores 4`. The log, `geocentric_queue_<YYYYmmdd_HHMMSS>.log`, has a line for each object with its
interpretation, the time it took and where it was written, and also the progress of the solver. It is
rotated at midnight, compressed, and the logs older than a week are deleted.

Before a solve, the queue processor checks the straight-line heights above mean sea level, including for
objects already in the queue or added by hand. The begin height must be 50-200 km and the end height
10-200 km, inclusive. At least one pair of retained stations must be 5 km or more apart.
Solutions failing either check and solves that exceed `--timelimit` go directly to
`queue/failed/` with the reason in `<name>.error.txt`. The processor continues with the next object.

**Stopping and restarting.** Stop the job with CTRL-C. The object being solved stays in the queue and is
solved again from the beginning at the next start. Each object is solved in its own process, which the job
stops on CTRL-C (REBOUND takes over CTRL-C while it integrates, so the solver itself does not always stop
on it). An object on which the solver raises an error, or whose process dies (e.g. out of memory), is moved
to `queue/failed/`, with the error or the exit code in `<name>.error.txt`. If the whole job is killed during
a solve, the solve is still counted, and an object whose solve was started three times without finishing
is moved there too, so it does not block the queue. To try a failed object again, e.g. after a fix of the
solver, move it back into `queue/`.

Only one job runs on a queue: it takes a lock on `.geocentric_queue.lock` in `--lockdir`, and a second job
waits two minutes for it and then exits. The lock needs file locking, which a network disk may not have, so
on the GMN server, where the data is on NFS, give a folder on the local disk.

**Solving an object by hand.** `--add` puts trajectory pickles of the normal solver into the queue, e.g. a
re-entry which was solved by hand or which the correlator did not route:

```
python -m wmpl.Trajectory.GeocentricCorrelate /srv/meteor/rms/gmn/extracted_data --add /path/to/20261211_235805_trajectory.pickle
```

The running job solves it in its next pass.

**Which objects come in.** The correlator routes on the straight-line solution, the only one it has, while
the geocentric solver decides on its own fit whether the object is bound (see
[Geocentric or heliocentric](#geocentric-or-heliocentric)). A slow meteor near the escape velocity can
therefore come out of the geocentric solver as a heliocentric meteor. It stays in the private tree with that
class, and it is not added back to the public trajectories. A station which uploads after the object was
queued is added to it by the correlator, which queues the object again, and the job solves it again into the
same folder.

---

## Data products and the private view

The geocentric pipeline keeps its results under one root folder, which the web server does not serve
(`/srv/meteor/rms/gmn/extracted_data/geocentric/` on the GMN server; nginx serves only
`extracted_data/auto_output` as `/data`). Each object has a folder with its report, pickle and plots
(`GeocentricTrajectory.saveReport()`):

```
geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<id>/<prefix>_geocentric_report.txt
                                                  <prefix>_geocentric_trajectory.pickle
                                                  <prefix>_geocentric_*.png
```

`wmpl.Trajectory.GeocentricAggregate` scans that tree and writes the products to `geocentric/summary/`:

```
python -m wmpl.Trajectory.GeocentricAggregate /srv/meteor/rms/gmn/extracted_data/geocentric
python -m wmpl.Trajectory.GeocentricAggregate /srv/meteor/rms/gmn/extracted_data/geocentric --auto --autofreq 60
```

| Option | Meaning |
| :--- | :--- |
| `ROOT_DIR` | Root folder of the geocentric pipeline, with the solutions in `trajectories/`. |
| `-o`, `--output` | Output folder. `ROOT_DIR/summary` by default. |
| `--skipplots` | Do not save the plots, and leave those of an earlier rebuild out of the index page. |
| `-a`, `--auto` | Rebuild periodically. |
| `--autofreq` | Minutes between two rebuilds in the auto mode. 60 by default. |

Every file is written to a temporary file and renamed, so a reader never sees it half written. The values of
each object are kept in `summary/geocentric_rows.json` by the time and size of its pickle, so a rebuild loads
only the new and changed pickles.

When the solutions cannot be scanned, e.g. because the disk is not mounted, the files of the previous rebuild are
kept. A single rebuild then exits with status 1, and with `--auto` it tries again at the next interval.

**Summaries**, in the style of the `traj_summary` files of `AggregateAndPlot`: two lines of column titles, a line
of dashes and one line per object, with `;` between the columns:

- `summary/daily/geocentric_summary_daily_YYYYMMDD.txt`, `summary/monthly/geocentric_summary_monthly_YYYYMM.txt`,
  `summary/yearly/geocentric_summary_yearly_YYYY.txt`, `summary/geocentric_summary_all.txt`. When the last object
  of a day, a month or a year is removed from the archive, the next rebuild removes the summary of that period;
- `summary/geocentric_summary_latest_daily.txt` and `summary/geocentric_summary_yesterday.txt`, the two newest
  days with objects.

The columns, in km, km/s, min and rev/day: the identifier, the time and the beginning point (the first observed
point); the speed and the geocentric energy there with their Monte Carlo sigma, and the margin to the escape
speed in km/s and in sigma; the drag model and K at the first observed point; the speed at 122 km with its sigma
from the measurements and from the density model, the bound of the speed it is from (`lower` for a natural
object, `upper` for an artificial one), the lower and the upper bound of that speed, and the energy; the
elements at 122 km and at the previous apogee (a, e, i, node, argument of perigee, perigee and apogee heights,
period, mean motion) with their sigma, and whether the 122 km state is uncertain; the lowest height of the previous perigee
passage; the class and the fraction of the runs of that class; every flag as `A`, `U` or `N` (applies,
undetermined, does not apply) with the percentages of the runs of the measurements and of the density model
which meet it (`A 100/62`); the last close encounter with the Moon, or the closest approach (km, lunar Hill
radii, days before the entry); the stations; and the commit of WMPL which wrote the report.

**Candidates**, `summary/geocentric_candidates.txt`: the number of objects of each class, in total and by month;
the number of objects for which each flag applies or is undetermined, and those of the candidate flags by month;
and the best candidates, one entry each with a pointer to the report. A candidate has one of the flags viable
natural candidate, possible lunar ejecta, close lunar encounter or possible capture which applies or is
undetermined. They are ranked by the strongest of these flags which applies (in that order), then by those which
are undetermined, then by the fraction of the runs, of the runs of the density model, and by the number of
stations.

**Plots**, `summary/plots/`, coloured by class, in the coordinates of the orbits around the Earth:

- `geocentric_speed_apogee.png`: the margin of the speed at 122 km below the escape speed (m/s, and in units of
  its Monte Carlo sigma) against the apogee distance, with the limits of LEO, MEO, HEO/GTO, the reach of a close
  lunar encounter, the orbit of the Moon and the Hill sphere. The margin decides whether an object is bound and
  how far its apogee goes, and the apogee separates the artificial orbits from the natural objects, which come
  from the Moon or beyond. In sigma, it says how certain the bound orbit is. The points are the reported bound of
  the speed (the lower one for a natural object), and grey segments go to the other bound.
- `geocentric_survival.png`: the lowest height of the previous perigee passage against the apogee distance,
  with the survival height of 80 km: real orbiters are above it, meteors with an underestimated speed thousands
  of km below.
- `geocentric_inclination_apogee.png`: the inclination at 122 km against the apogee distance, with the
  inclinations of the ISS, Molniya and sun-synchronous orbits and the range of the orbit of the Moon: artificial
  objects cluster at the inclinations of their launch sites and missions.
- `geocentric_synodic.png`: the paths back of the best candidates in the frame which rotates with the Moon
  (the Earth at the origin, the Moon fixed at one distance of the Moon), from the entry to a few days before the
  last close encounter, so a close encounter or a launch from the Moon shows as a pass by the Moon's point.
- `geocentric_lunar_approach.png`: the last close encounter with the Moon, or the closest approach, in lunar Hill
  radii against the days before the entry, with the limits of 3 and 1 lunar Hill radii and the surface of the
  Moon.
- `geocentric_counts.png`: the objects of each class by month (by day for less than two months of data).
- `geocentric_map.png`: the beginning points on a map of the world.

**The private view**, `summary/index.html`: a static page with the tally of the classes, the best candidates with
links to their reports and folders, the links to the summaries and the candidates file, the plots, and all
objects with links to their reports. The links are relative, so the page works from the folder over NFS
(open `geocentric/summary/index.html` in a browser), or through an SSH tunnel from a web server started on the
GMN server, bound to the local interface only so nothing is exposed to the network:

```
# On the GMN server, from the root folder so the links to the reports work
cd /srv/meteor/rms/gmn/extracted_data/geocentric
python3 -m http.server 8000 --bind 127.0.0.1

# On your computer
ssh -N -L 8000:localhost:8000 gmn@gmn.uwo.ca
# then open http://localhost:8000/summary/index.html
```

The configuration of nginx is not changed, and the page is not on the website.

---

## Limits

- The density changes linearly in log along the track between the profiles at its ends, or between profiles
  every 200 km on long tracks, and MSIS itself has errors of tens of percent at re-entry heights.
- The model of an ablating object is a K changing linearly (in log or not) along the track. It is not a physical
  ablation model, as most re-entries have no photometry.
- The orbit before the atmosphere of a satellite seen only below 95 km after a long grazing decay is not
  recovered reliably: it is extrapolated back over thousands of km through the air. The state at the first
  observed point is the result to use.
- The lines of sight carry the correction for the refraction of the meteor which the straight-line solver
  applied, with distances to its straight line. Light time is not modelled.
- The apogee of an orbit close to the escape velocity is poorly determined. The perigee, inclination and
  node are robust.

---

## References

- Granvik, M., Vaubaillon, J., Jedicke, R. (2012). The population of natural Earth satellites. Icarus 218,
  262-277.
- Kary, D. M., Dones, L. (1996). Capture statistics of short-period comets: implications for comet D/Shoemaker-
  Levy 9. Icarus 121, 207-224.
- Shober, P. M., Jansen-Sturgeon, T., Sansom, E. K., et al. (2019). Identification of a minimoon fireball.
  The Astronomical Journal 158, 183.
