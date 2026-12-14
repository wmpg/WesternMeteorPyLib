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
- [Close encounters with the Moon](#close-encounters-with-the-moon)
- [Uncertainties](#uncertainties)
- [Using it as a library](#using-it-as-a-library)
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
solution as `<date>_<time>_geocentric_trajectory.pickle`. The outputs of the straight-line solver for the same
event are not changed: the geocentric solver starts from them and does not replace them.

REBOUND and REBOUNDx are needed (`pip install rebound reboundx`). They are not available on Windows and on
aarch64 Linux.

---

## The model

The straight-line solution of the normal solver is only the starting point. The fit then works with:

- **The state** (position and velocity in the Earth-centred inertial frame of date) at the time of the
  first point.
- **The ballistic coefficient** K (m^2/kg) of the drag equation dv/dt = -K*rho*v^2, the same coefficient as in
  [the drag fit](DragFit.md). K = C_d*A/(2*m), so a body with a larger K slows down faster.
- **The timing offsets** of all stations but the first one.

The state is propagated with REBOUND (IAS15) under the central gravity of the Earth, its oblateness (J2 and J4
from REBOUNDx) and the drag of the air, which rotates with the Earth. The air density comes from the
NRLMSISE model at the middle of the observed part. A re-entry can cross many degrees of latitude, so the
logarithm of the density also changes linearly with the distance along the ground track, between the MSIS
profiles at the first and the last observed points, and this change is extrapolated before and after the track
(up to 3000 km from its middle). The drag fades out with height, so the same propagation gives both the observed
part and the orbit above the atmosphere. The drag is computed by a compiled force (Cython,
`wmpl/Rebound/GeocentricDragCy.pyx`), which is built on the first use like the other Cython modules of WMPL. If
it cannot be built, the same force in Python is used, which is about five times slower.

The fit minimises the angles between the measured lines of sight and the directions to the propagated path, with
a robust loss, and with the noise of each station estimated from its residuals. All stations are used, including
those the straight-line solver rejected, as a station can look bad on a straight line only because it sees
the curvature of the path. A station whose residuals are more than three times those of the other stations (and
above 60 arcsec) is rejected and the fit is repeated.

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

Above the observed part K is kept at its value at the beginning, which is what matters for the speed and the
orbit before the atmosphere.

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
| `-c`, `--cores` | Number of processes of the Monte Carlo runs. 1 by default. |
| `--noapogee` | Do not propagate back to the previous apogee. |
| `--encounterdays` | Longest time to propagate back to search for close encounters with the Moon (days). 365 by default. |
| `--noencounters` | Do not search for close encounters with the Moon. |
| `-x`, `--exclude` | IDs of stations not to use. |
| `-d`, `--dragmodels` | Drag models to fit: `constant`, `two_values`, `along_track`. All by default. |

A fit of all models takes from tens of seconds to a few minutes, and each Monte Carlo run a few seconds, so
use several cores for the Monte Carlo.

---

## Reading the report

- **Flag.** "possible temporarily captured object (Granvik et al. 2012)" if the capture criterion below is
  met, otherwise "none". It is followed by "Heliocentric solution possible: N% of MC runs unbound", the
  fraction of the Monte Carlo runs which are above the escape velocity. The solver does not decide whether an
  object is natural or artificial.
- **Capture by the Earth.** The numbers of the criterion of a temporary capture of Granvik et al. (2012), after
  Kary & Dones (1996), which Shober et al. (2019) also used for a fireball: a negative geocentric Keplerian
  energy while within three Hill radii of the Earth (R_H is about 1.5 million km, 0.01 AU). The report gives
  the energy at the entry interface and at the previous apogee, the apogee distance in km and in Hill radii,
  whether it is within one and within three Hill radii, and the fraction of the Monte Carlo runs which meet
  the criterion. Any object which has long orbited the Earth also meets it, satellites included. Granvik et al.
  (2012) call a captured object an orbiter (TCO) if it completes at least one revolution around the Earth
  after the capture and a flyby (TCF) otherwise. Telling them apart, and telling either from an object
  launched from the Earth, needs a backward integration of the capture over years (Shober et al. 2019),
  which is not done here.
- **Drag model.** The chosen model, the BIC of all models, and the fitted K values.
- **Observed part.** The beginning and end of the fitted path, with time, location, height and speed.
- **At the entry interface (122 km)** and **at the previous apogee.** The speed and flight path angle in the
  inertial frame and relative to the ground, and the osculating elements around the Earth: the semi-major
  axis, eccentricity, inclination, ascending node, argument of perigee, true anomaly, the perigee and apogee
  heights above the WGS84 ellipsoid, the period and the mean motion (rev/day, as in TLEs). Then the state
  vector in the J2000 inertial frame and in the Earth-fixed frame. The angles are in the equatorial frame of
  date. The perigee of a re-entering object is usually below the surface, as its orbit intersects the Earth.
- **Stations.** The location, number of points, RMS residual and fitted timing offset of each station.

The previous apogee is found by propagating back with the drag and the tides of the Moon and the Sun, so its
elements are those of the orbit before the last revolution.

---

## Close encounters with the Moon

The fitted state at the entry interface is propagated backward with the drag and the tides of the Moon and the
Sun (DE430), past the previous apogee, to find the closest approach to the Moon. The propagation stops when the
object leaves three Hill radii of the Earth (where it was not captured any more, Granvik et al. 2012), when the
path goes back into the atmosphere or reaches the surface of the Moon, or after 365 days (`--encounterdays`).
Temporarily captured objects stay bound to the Earth for about nine months on average (Granvik et al. 2012), and
the chaos of repeated lunar encounters makes the backward path uncertain long before a year. An orbit whose
apogee stays far below the Moon (more than three lunar Hill radii inside its perigee distance) cannot pass close
to it, and is followed over one revolution only, which keeps decaying satellites fast.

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
    Closest approach to the Moon: 18618 km = 10.72 lunar radii = 0.303 lunar Hill radii (R_H = 61485 km)
    At 2024-10-16 17:12:11 UTC, 2.554 days before entry, speed relative to the Moon 1.468 km/s
    MC: closest approach 18707 km (16-84%: 17879 - 19342 km), 20 runs
    MC: the runs stay within 1 lunar Hill radius of the nominal path for 11.75 days before entry (median, 16th percentile 11.26 days)
```

Without an encounter the tag is `CLOSE ENCOUNTER: none, closest approach to the Moon ... lunar Hill radii (MC ...%)`,
and a path to the surface of the Moon adds `INTERSECTS THE MOON: yes, ... lunar radii (MC ...%)`. The Monte Carlo
runs give the fraction of the runs with a close encounter and an intersection, the spread of the closest distance,
and how long the runs stay within one lunar Hill radius of the nominal path, beyond which the backward path is not
determined by the measurements.

In the pickle, `geo_traj.encounter` has the nominal closest approach (`min_distance` in km, `min_lunar_radii`,
`min_lunar_hill`, `jd`, `days_before_entry`, `rel_speed`, `close`, `intersects`, `span_days`, `end_reason`) and
`geo_traj.encounter_mc` the Monte Carlo statistics (`close_fraction`, `intersects_fraction`, `min_distance` as the
16th, 50th and 84th percentiles, `coherent_days`), so a script can select the objects from many pickles:

```python
from wmpl.Utils.Pickling import loadPickle

geo_traj = loadPickle(dir_path, file_name)
if geo_traj.encounter['close'] or (geo_traj.encounter_mc and geo_traj.encounter_mc['close_fraction'] > 0.5):
    print(file_name, geo_traj.encounter['min_lunar_hill'])
```

The backward run uses the drag and the tides in Python, as the compiled force has no tides. It takes about a second
for a decaying satellite and a few seconds per month of propagation for an object far from the Earth, for the
nominal solution and for each Monte Carlo run.

---

## Uncertainties

Two uncertainties are given:

- **Formal**, from the covariance of the fit, for the values at the entry interface.
- **Monte Carlo**, from fitting again measurements resampled around the fitted path with the noise of each
  station, for the values at the entry interface and at the previous apogee.

Both only include the measurement noise. The air density model is not varied, so its errors are not in the
uncertainties. The fitted K absorbs a density which is off by the same factor everywhere, but not a wrong change
of the density with height or along the track, which moves the speed at 122 km.

---

## Using it as a library

```python
from wmpl.Utils.Pickling import loadPickle
from wmpl.Trajectory.GeocentricTrajectory import GeocentricTrajectory

traj = loadPickle("/path/to", "20261211_235805_trajectory.pickle")

geo_traj = GeocentricTrajectory(traj, mc_runs=50, cores=8).run()

print(geo_traj.reportText())

entry = geo_traj.nominal['entry']
print(entry['speed'], entry['perigee_ht'], entry['period'])
```

`geo_traj.reportDict()` has all reported values. The pickle written by the command line loads back with
`loadPickle()` and makes the same report:

```python
geo_traj = loadPickle("/path/to", "20261211_235805_geocentric_trajectory.pickle")
print(geo_traj.reportText())
```

---

## Limits

- The density changes only linearly in log along the track, between the profiles at its ends, and MSIS
  itself has errors of tens of percent at re-entry heights.
- The model of an ablating object is a K changing linearly in log along the track. It is not a physical
  ablation model, as most re-entries have no photometry.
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
