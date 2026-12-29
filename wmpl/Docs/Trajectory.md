# Solving a trajectory

**The trajectory solver** turns multi-station meteor observations into a trajectory and a heliocentric
orbit, and saves the result as a pickle file. That pickle is the input to most of the rest of the
library, including [the REBOUND integrator](REBOUND.md), so this page is mainly about how to produce
one and what is inside it.

## Table of Contents

- [Running the solver](#running-the-solver)
- [The trajectory pickle](#the-trajectory-pickle)
- [Time scale](#time-scale)
- [Loading a pickle in Python](#loading-a-pickle-in-python)
- [How the line is fitted to the lines of sight](#how-the-line-is-fitted-to-the-lines-of-sight)
- [Error of the astrometric calibration in the uncertainties](#error-of-the-astrometric-calibration-in-the-uncertainties)
- [Drag-coupled timing and initial velocity estimation](#drag-coupled-timing-and-initial-velocity-estimation)
- [The deceleration as two parameters](#the-deceleration-as-two-parameters)
- [How the solver takes gravity into account](#how-the-solver-takes-gravity-into-account)

---

## Running the solver

The solver is driven through the input format of your data, not through a single generic entry point.
Each format module under `wmpl/Formats/` has its own command line interface that reads the
observations, runs the solver and writes the results:

```
python -m wmpl.Formats.ECSV /path/to/event/*.ecsv
python -m wmpl.Formats.RMSJSON /path/to/event/*.json
python -m wmpl.Formats.CAMS /path/to/event/
python -m wmpl.Formats.Met /path/to/event.met
```

Run any of them with `--help` for the full list of options. The ones that matter most often:

| Flag | Description |
| :--- | :--- |
| `-s`, `--solver` | Which solver to use. `original` (default) is the Monte Carlo solver; `gural0`–`gural3` are the Gural multi-parameter fits with constant, linear, quadratic and exponential deceleration. |
| `-r`, `--mcruns` | Number of Monte Carlo runs used to estimate the uncertainties. |
| `-d`, `--disablemc` | Only compute the geometric solution, skipping the Monte Carlo step. Fast, but gives no uncertainties. |
| `-t`, `--maxtoffset` | Maximum timing offset allowed between stations, in seconds, 5 s by default. With 3 or more stations, a station whose clock needs a larger offset is ignored. |
| `-v`, `--vinitht` | Estimate the initial velocity as the average above this height, in km. |
| `--disableairrot` | Keep the air at rest when computing the drop across the path (see [The drop](#the-drop)). |
| `--losfit` | Line-of-sight cost function: `huber` (default, signed angles with soft-L1 seed + Huber loss), `least_squares`, or `angles` (legacy Nelder-Mead sum of absolute angles). |
| `--caliberr` | Error of the astrometric calibration (arcsec) for the stations whose file does not give it, e.g. `--caliberr 30 6`. Only in `ECSV`, see [below](#error-of-the-astrometric-calibration-in-the-uncertainties). |
| `-l`, `--plotallspatial` | Save the full set of diagnostic plots. |
| `-w`, `--walk` | Find the input files of the event in the given folder and all its subfolders, and solve them together as one event. Each event still needs its own run. Available in `ECSV`, `RMSJSON` and `Fripon`, not in `CAMS` or `Met`. `ECSV` skips folders whose name contains `REJECT`. |

To see the solver working on a synthetic example without any data of your own:

```
python -m wmpl.Trajectory.Trajectory
```

To run this over a whole archive instead of one event at a time, pairing observations across stations
automatically, continuously, and optionally across several servers, see
[the correlator manual](Correlator.md).

### Additional fragments in ECSV files

ECSV files can describe more fragments than the main one, as in Appendix 4 of the GFE standard: one row
per frame, with the columns of each additional fragment carrying its number as a suffix (`datetime1`,
`ra1`, `dec1`, `azimuth1`, `altitude1`, ...), empty or `nan` on the frames where it was not measured. Only
the azimuth and the altitude of a fragment are needed: without a time of its own it takes that of the row, and
without `x_image1`, `y_image1` or `mag_data1` it has no image coordinates or magnitudes. The main fragment,
fragment 0, is always solved from the columns without a suffix (or with the optional suffix 0). Its points
with `trajectory_use` = False (e.g. saturated flares kept in the file) are ignored in the trajectory, but
their magnitudes stay in its light curve. A station with fewer than 4 points to use only gives its light
curve. Its points with `flare` = True are reported as [flares](#flares-in-ecsv-files).

```
python -m wmpl.Formats.ECSV /path/to/event/*.ecsv --fragments
```

| Flag | Description |
| :--- | :--- |
| `--fragments` | After the main fragment, solve every additional fragment seen from at least 2 stations with the same options (Monte Carlo included), save each one in a `fragment_k` folder of the output directory, and print how it differs from the main one: convergence angle of its stations, radiant, velocities, heights, distance from the main path and how far ahead of the main fragment it is at the same time. |
| `--fragtimefit` | Estimate the station time offsets for every fragment, instead of reusing those of the main trajectory, which its larger number of points constrains better. Without the timing estimation (`-e`), the fragments take the same fixed offsets as the main fragment. |
| `--fragnosys` | Leave out of the Monte Carlo uncertainties of the fragments the systematic errors of the stations, which are otherwise included when the main trajectory has 3 stations or more (see below). |
| `--fragerr POINT STATION` | Errors along the path (m) of every point of the fragments and shared by all points of a station, used to fit their flights from their separation (see below) instead of the estimated ones, the drift of the picks included. |
| `--fragsigma SIGMA` | Ablation coefficient of the fragments (s^2/km^2) in their flights from their separation, 0.005 by default. A short track does not give it, so the report says the one assumed. |

Two solutions differ slightly even for identical data, as each goes through its own iterations of the
timing and velocity estimation: in tests, by about 0.001 deg and tens of metres with well spread stations,
and up to about 0.1 deg and a few hundred metres with nearly parallel ones. With the Monte Carlo runs, the
solutions compared are still those with the original picks (not the best Monte Carlo runs, which differ by
about 1 sigma even for identical data), and the differences are also given in units of the combined
uncertainty. The time offsets reused by the fragments are also those of the main solution with the original
picks, the ones in its report.

The comparison notes a fragment more than 1.5 km off the main path at its first or last point. No fragment
of the main went further in fireballs simulated with MetSim (2 to 7 fragments, with the lateral speeds of
real fragmentations, stations converging by 20 deg), while fragments of another body 2 km away did in 97 %
of the cases. Such a fragment may come from another body, the stations may have measured different fragments
under the same number, or its trajectory may be poorly constrained: with stations converging by 8 deg, 8 to
14 % of the fragments of the main went further. Two stations measuring different fragments mostly give a line
close to the main path anyway, and often no trajectory at all.

With the Monte Carlo runs, the distance off the main path is also given in units of the uncertainty of both
paths there, from the scatter of their runs across it (the Mahalanobis distance), and a fragment more than
1.5 km off but within 3 sigma is noted as poorly constrained instead. On 24 simulated fireballs seen by 3
stations, each with 4 fragments of the main and 4 of another body flying 2 km away, with a noise and pointing
errors of 30 arcsec, all the fragments of the other body were noted with stations converging by 20 deg, and
98 % by 8 deg, and none of the main. With pointing errors of 3 arcmin and stations converging by 8 deg, 11 %
of the fragments of the main were more than 1.5 km off, but only 1 % were noted, against 91 % of those of the
other body. A fragment of the main is often more than 3 sigma off, as it truly separates from it, so the
sigma alone is not a note.

With the time offsets of the main trajectory, the comparison also gives how far apart along the path of the
fragment every two of its stations see it at the same times, from their points on its line, as a constant
difference in a joint fit of their positions in time, and notes more than 1 km. Two stations measuring
different fragments see them where the line passes closest to their lines of sight, at different places
along it. In the simulated fireballs, 0.2 to 0.3 % of the fragments of the main went further, against 70 %
of the fragments whose 2 stations measured different fragments, and 56 % with 3 stations, one of which did.
Time offsets estimated for the fragment (`--fragtimefit`) would absorb the difference, so it is then not
given.

The comparison also gives the convergence angle of the stations of every fragment, against that of the main
trajectory, and notes one below 3 deg, the least the trajectory correlator of WMPL takes. Two stations that
hardly converge for a fragment, e.g. close to each other and looking the same way, still give a line, but one
which the small errors of their picks can turn far from the true path.

How far ahead of the main fragment a fragment is comes from the drag fit of the main trajectory
(`wmpl.Utils.DragFit`), which also follows the main fragment past its last point, with the drag it had at its
end. The comparison says for how long the fragment was seen outside the main one, as the distance is less
certain there. On 192 fragments of 24 simulated fireballs seen by 2 or 3 stations with a noise of 30 arcsec,
the rms error at the last point of a fragment was 30 m while the main one was still seen, 60 m up to 0.5 s
after its last point and 330 m later (1.4 s at most).

The pointing of a station can be off by the same amount at all its points (its calibration, or the centroid
of a saturated meteor), which does not average out with their number, so the Monte Carlo runs do not include
it. With 3 or more stations in the main trajectory, the others constrain its path, and the residuals of each
station across it, from its lines of sight to the points the solver keeps for them on the path, show its own
error, as a constant and a slope along the trajectory. Their typical size is added to the Monte Carlo runs
of every fragment, as a random constant and slope of each station in every run. The solution of the fragment
is the one with the original picks, as without them, and only its uncertainties change. On 192 fragments of
24 simulated fireballs seen by 3 stations, with a noise of 30 arcsec and pointing errors of 60 arcsec (1
sigma), the true direction of a fragment was within the 95 % region of its uncertainties in 64 % of the
cases, against 46 % without the errors of the stations. The path absorbs two of the errors of the 3
stations, so their size rests on a single residual and is often too small. If the errors of the calibration
are known, give them with `--caliberr`. With 2 stations in the main trajectory there is nothing to measure,
and the solver says so.

A fragment seen with enough points (4 or more) from only one station cannot be solved, as one station gives a
plane and not a line, and the trajectory of a fragment seen from more can still fail, or say little: its
stations can converge by less than 3 deg, or it can be more than 1.5 km off the main path (see above). The
points of such a fragment are projected on the main trajectory, each station on its own, at the times of their
frames corrected by the time offset of the station, as the flares are (see below), and the report says why
(`wmpl.Trajectory.FragmentProjections`). It gives the height and time of every point, how far off the main
path it is and how fast it moves away from it, and how far ahead of the main fragment it is at the same time.
This assumes that the fragment is on the main path, which one station cannot test. Only the part of a
separation across the line of sight is seen, so the distances off the path and the speeds are lower limits.
The rest moves the point along the line of sight, which the report gives as the error of the height, and of
how far ahead it is, per 100 m off the path. The uncertainties come from the Monte Carlo runs of the main
trajectory, with the scatter of the points of the fragment as their noise, and the slow drift of the picks of
the main one along the path (see below). On 160 fragments of 40 simulated fireballs whose picks drifted by 60
arcsec (1 sigma) over 0.25 s, 94 % of the true heights were in the 95 % intervals, against 61 % if the drift
is left out. How far ahead the fragment is also has the two errors which all points of a station share in the
flights below: how far its points of the main fragment are from the motion of that one, and 7 ms in its time
offset. None of them includes a separation from the main path. A station which is not in the main trajectory
is skipped, as its time offset is unknown.

When several fragments are close together, two stations can measure them under crossed numbers, which their
trajectory hardly shows (see above). So the fragments of every two stations are also matched by where they
are along the main path at the same times, whatever their numbers in the files. The points of every station
are projected on the main trajectory on their own, as above, and the distance of two fragments is how far
apart along the path their projections are, as a constant difference in a joint fit of their positions in
time. Pairs more than 1.5 km apart are not matched, and the pairs are chosen by the least total distance
(Hungarian algorithm). The report lists the matches of every two stations with the distance of the closest
other candidate of either fragment (which can be closer than the match, as the pairs are chosen together),
calls a match ambiguous when it is less than 0.5 km closer than that one, and notes a match of different
numbers, and a fragment more than 1.5 km from the one with its number at the other station. The numbers in
the files are not changed. On fireballs simulated with MetSim (2 or 3 stations, 2 to 7 fragments, noise and
saturation, 100 events per case), 96 to 99 % of the true pairs were matched. The 1 to 3 % of the matches
which joined different fragments were all ambiguous, and 0.2 % of the true pairs were more than 1.5 km
apart. As the matching does not use the numbers, crossed numbers are noted without ambiguity about two times
out of three, and as ambiguous in most of the rest.

Finally, every fragment is flown from the main one, to get where it separated and its mass from how far it
lags behind (`wmpl.Utils.FragmentFlight`). Only its lines of sight are used, not its own trajectory, so it
also works with stations which hardly converge for the fragment. The fragment leaves the main one at a height
with its position and velocity there, from the drag fit of the main trajectory, and flies in 3D with the drag
against the air rotating with the Earth, gravity and ablation, in the MSIS atmosphere and without wind. The
heights of separation and the ballistic coefficients are weighted by how well the fragment arrives to where
every line of sight passes closest to it, along its motion. The report gives the medians and the 95 %
intervals of the height of separation, the ballistic coefficient, the masses at the separation and at the last
point, for a density of 3500 kg/m^3 and a Gamma*A of 0.78, and the speed at the last point.

The errors of the points are taken from the main fragment. How far its points are from its drag fit shows, for
every station, a noise which is different in every point, and a slow drift of the picks along the path, e.g.
as they follow the wake or as the image saturates. The points which are close in time share the drift, so many
of them do not give a better position than a few. All points of a station share the error of its time offset
and its mismatch with the main trajectory too. A break-up also pushes the fragments sideways, by an unknown
velocity (60 m/s, 1 sigma, in each of the two directions across the motion). A station sees it as a distance
ahead or behind which grows from the separation, so it is part of the errors too. The report gives the errors
of the points, with the size of the drift and the time over which it changes.

On 240 fragments of a simulated fireball seen by 1 or 2 stations, with a noise of 30 to 120 arcsec, an error
of the clocks of 7 ms (1 sigma) and sideways speeds between 0 and 150 m/s, the true height of separation and
the true ballistic coefficient were within the 95 % intervals in 92 % of the cases, and in 96 and 97 % without
sideways speeds. On 192 fragments of 24 simulated fireballs seen by 2 or 3 stations, with a noise of 30 arcsec
and picks which also drift by 60 arcsec along the path over 0.25 s, they were in 92 and 95 % of the cases,
against 64 and 61 % if the drift is left out of the errors.

The intervals do not include the errors of the air density, to which the ballistic coefficient is inversely
proportional, nor of the ablation coefficient. The picks of a fragment can drift more than those of the main
one, e.g. along its wake. If they do, give larger errors with `--fragerr`.

If the points are further from the best flight than their errors allow (a probability of the chi-square under
0.001), the report notes that the fragment does not move as one body released from the main one. It can be
another body, different fragments under one number, a fragment which broke up again, or one which ablates more
than assumed. Its height of separation, ballistic coefficient and mass should not be used then. None of 1920
simulated fragments which are one body with the assumed ablation coefficient got the note, and 52 % of 640
which broke up again while they were seen did, so a fragment without it may have broken up again too.

A heavier fragment which separated higher arrives at the same place as a lighter one which separated lower, so
the height and the mass are correlated, and both are poorly known for a short track. If the height is known,
`FragmentFit.summary(ht_min, ht_max)` gives the values for a separation in that range, and
`FragmentFit.deltaChi2(ht)` how much worse a height fits than the best one. The fragments without a trajectory
of their own, seen from one station or not solved, are flown to their lines of sight in the same way. If the
files flag flares, the report also gives the ballistic coefficient and the masses of every fragment for a
separation at each flare, between the heights of its first and last points at any station, and how much worse
it fits there than at the best height (dchi2). A flare below the first point of the fragment cannot be where
it separated. The saved solution keeps the fits in `traj.fragment_flights`:

```python
fit = traj.fragment_flights[1]
summary = fit.summary(ht_min=44800.0, ht_max=45200.0)

# Median and 95 % interval of the mass at the separation (kg)
print(summary['mass_sep'][2], summary['mass_sep'][0], summary['mass_sep'][-1])
```

The ballistic coefficient and the masses depend on the ablation coefficient. Solve the event again with other
values of `--fragsigma` to see how much, and whether one of them fits the points of a long track worse. All
masses scale with (Gamma*A)^3/density^2.

`wmpl.Trajectory.FragmentTrajectories` solves the fragments and compares them with the main one
(`processFragments()`), `wmpl.Trajectory.FragmentProjections` projects them on its path, flies them and
matches them between the stations (`processProjections()`), and `wmpl.Formats.ECSV` only reads the files.

### Flares in ECSV files

Points of the main fragment flagged with `flare` = True are used in the trajectory like the others, unless
they are also flagged with `trajectory_use` = False. Either way, the time, height, speed and dynamic pressure
of every flare point are given in the terminal and at the end of the saved report
(`wmpl.Trajectory.FlareHeights`). A point used in the trajectory is projected on it. A point not used is only
a time, as where it was clicked is not a measurement (e.g. a saturated flare in which the meteor cannot be
seen). It is put where the main fragment was at that time, from the drag fit of the trajectory
(`wmpl.Utils.DragFit`), which also follows it past its last point.

The flares of a station are its flare points in consecutive rows of its file, among the points of the main
fragment: to separate two flares, leave a point between them that is not flagged. This works in the same way
for any frame rate, and when only every second frame or fewer were picked.

The uncertainties come from the Monte Carlo runs, with the noise and the slow drift of the picks along the
path (see above), and from the duration of the frame the flare was seen in, as it happened at any time within
it. The frame gives most of the uncertainty of the height, e.g. 160 m at 25 fps against 23 m from the runs in
the simulated fireballs. Its duration comes from the frame numbers of the file, if it gives them, so it is
that of one frame also when not every frame was picked. The times are relative to the clock of the reference
station, whose time offset is not estimated, so the runs give it no uncertainty in time, but the frame does.

The speed is relative to the ground, from the drag fit, and the dynamic pressure is p = rho*v^2 with the
NRLMSISE air density at the height of the flare, whose own error is not included. On fireballs simulated with
MetSim, the drag fit gave the dynamic pressure at the fragmentations within 0.7 % in 90 % of the cases. The
noise of the Monte Carlo runs only moves the radiant, so every run also shifts the speed within its
uncertainty from the covariance of the drag fit (`DragFit.motionStdAtTime()`), about 30 m/s in these
fireballs. It is somewhat small, as it held the real error within 1 sigma in 50 to 55 % of the cases: the bias
of the fit where the meteor fragments is not included. Its share of the uncertainty of the pressure is small
next to that of the frame.

Two cameras can see a fireball flaring at different times, so the report compares the flares of every two
stations. They can also mark the same flare a frame apart, e.g. as it lasts longer than a frame, so one frame
of the slower camera is taken off the time between two flares before it is weighed against its uncertainty.
When the solver estimated the time offsets, that uncertainty also includes their real error, 7 ms (1 sigma,
measured in the same simulations), which the fit and the Monte Carlo runs do not predict. About 3 % of the
same flares of a 25 and a 13 fps camera were then further apart than 3 sigma, and 1 % with two 25 fps cameras.

With the Monte Carlo runs, the report then proposes the flares of the event. Two flares of different stations
are taken as the same flare when they are consistent and each one is the only consistent flare of its station
for the other. A flare consistent with two or more flares of another station is left alone as ambiguous, and
so are the flares of a group that would hold two flares of one station. When two of the flares it could be are
flares of one station with a single point not flagged between them, the report says so, as a frame left
unflagged inside a flare splits it in two. In the simulated fireballs this joined no flares of different
fragmentations. Of the fragmentations seen by two or more stations whose flares held only that fragmentation,
92 % were joined and 8 % left ambiguous. A third of the fragmentations had a flare that already held another
one, a median 85 ms apart, which no comparison of stations can split.

Every flare of the event takes the values of its first point in time among its stations. A camera flags a
flare once the light it integrates over a frame stands out, on average after the fragmentation, so the
earliest camera is the least late. In the simulated fireballs, with the frames flagged when the light of the
dust exceeds the rest by 0.25 mag:

| Time of the joined flare | Bias in time | Bias in pressure | Error of the pressure, median / 90th pct. |
|---|---|---|---|
| first point of any camera (used) | -2 ms | -0.3 % | 1.5 % / 4.3 % |
| mean of the beginnings of the stations | +10 ms | +1.7 % | 1.8 % / 5.1 % |
| one station | +10 ms | +1.7 % | 2.0 % / 5.8 % |
| mean of the centres of the flares | +35 ms | +6.4 % | 6.4 % / 31 % |

The first point also does better with a threshold of 0.5 mag. With 0.1 mag, which flags almost any
brightening, the mean of the beginnings does slightly better, as the first point is then early.

The drag fit of the solver lets the ballistic coefficient K jump at the flares, as at a fragmentation: it
gets a knot of K at the first point of every flare, used in the trajectory or not, with the penalty of the
other steps of K. Each station places its flares with its own used points around them, in its own time, so the
knots need no time offsets, and a flare after the last used point of its station gives none. The flares of
different stations closer than two frames along the path give one knot, at their median position. Other input
formats can give the flares to `Trajectory.infillTrajectory()` as `flare_times`. `--noflareknots` leaves the
knots out.

On 120 deep fireballs simulated with MetSim (2 or 3 fragmentations, the last one 1.5 to 9 km above the end),
with every camera flagging the frame nearest to each fragmentation give or take one frame, the knots lowered
the error of the speed at the last point from 128 to 57 m/s RMS, and the median error of the dynamic mass
there from 18 to 7 %, and left the initial velocity as it was. Flares where the meteor did not fragment did
not change the speed at the end beyond the noise. After the last iteration the fit is done again without the
knots. They are dropped with a warning, and the trajectory solved again without them, if the fit with them
ends with a cost more than 1 % higher or moves the initial velocity by more than its standard deviation. The
report lists the knots with their stations, and what the fit without them gives.

## The trajectory pickle

A successful run writes `<event>_trajectory.pickle` (plus plots and a text report) into the output
directory. The pickled object is a `wmpl.Trajectory.Trajectory.Trajectory`. The attributes used by the
other tools are:

| Attribute | Meaning |
| :--- | :--- |
| `traj.jdt_ref` | Reference epoch of the trajectory, as a Julian date in TDB. |
| `traj.traj_id` | Identifier of the event, e.g. `20191023_091225`. Used as the object name downstream. |
| `traj.orbit` | The computed heliocentric orbit, including the geocentric radiant and velocity. |
| `traj.state_vect_mini`, `traj.v_init`, `traj.radiant_eci_mini` | Position, speed and radiant direction at the reference point. Together these are the state vector REBOUND starts from. |
| `traj.uncertainties` | One-sigma uncertainties from the Monte Carlo runs, used to draw clones. |
| `traj.observations` | The per-station observations that went into the fit. |
| `traj.gravity_t0`, `traj.gravity_vel` | Time from which the gravity drop is computed, and the speeds of the meteor against time with which it is computed (see below). Pickles from before they were added have neither. |

## Time scale

The solver takes the times of the measurements as UTC and computes the rotation of the Earth (the sidereal
time) from them, without the difference UT1 - UTC, which stays below 0.9 s. RMS and CAMS reduce their
observations the same way. The R.A./Dec. of star-calibrated measurements are right in the inertial frame, so
for them the Earth-fixed frame of the solution is turned by the rotation of the Earth during UT1 - UTC, up to
13.5 arcsec. On the straight synthetic meteor of the tests (3 stations, 2.5 s at 30 km/s), with UT1 - UTC of
0.5 s and 0.9 s the trajectory is 3.7 m and 6.6 m off the true line in the Earth-fixed frame and the radiant
2.7 and 4.9 arcsec off in it, while the inertial radiant moves by 0.16 and 0.28 arcsec.

## Loading a pickle in Python

```python
import os
from wmpl.Utils.Pickling import loadPickle

pickle_path = "/path/to/20191023_091225_trajectory.pickle"
traj = loadPickle(*os.path.split(pickle_path))

print(traj.traj_id, traj.jdt_ref)
print("a = {:.4f} AU, e = {:.4f}".format(traj.orbit.a, traj.orbit.e))
```

Once you have the pickle, see [the REBOUND manual](REBOUND.md) for integrating the orbit backwards or
forwards in time.



## How the line is fitted to the lines of sight

The solver starts from the line where the planes of the lines of sight of two stations intersect, and then
fits the line to all stations at once over the four degrees of freedom of a local line frame (two turns and
two cross-track shifts, `lineFrame()`). Each station is weighted by `sin^2(incident_angle)` when more than
two stations are active.

By default (`los_fit='huber'`, `--losfit huber`), the solver minimizes the **signed across-track angles**
between each line of sight and the plane through its station holding the (gravity- and air-dropped) trajectory
line (`angleResidualsMeasurements2Line()`, `leastSquaresLine()`). Because the signed angle varies smoothly
across the line, trust-region reflective least squares (`scipy.optimize.least_squares`) converges in ~120
evaluations instead of ~2000 for Nelder-Mead — running **3.8-4.9x faster** without Monte Carlo and
**2.8-3.7x faster** with Monte Carlo. To prevent a badly miscalibrated station from pulling the fit or
inflating the residual scale, Stage 1 runs with a smooth-L1 (`soft_l1`, 1 arcsec scale) loss, and Stage 2
refits with a Huber loss scaled to `1.345 * MAD` (Huber 1964). A per-station Huber M-estimator sandwich
covariance gives the formal 1-sigma radiant and cross-track position uncertainties from the scatter of the
lines of sight (`traj.losFormalUncertainty()`, printed in the text report; note that systematic station
calibration offsets are not captured by formal scatter alone, see
[Error of the astrometric calibration in the uncertainties](#error-of-the-astrometric-calibration-in-the-uncertainties)).

Benchmarking across 345 real fireballs (1,377 held-out station evaluations across 264 multi-station events)
shows zero new failures, a 3.9x speedup without Monte Carlo, and better out-of-sample prediction of held-out
stations than the legacy L1 angle fit (beating `angles` on 53.4% of stations and cutting 90th-percentile
held-out median residuals by 12% and leave-one-out radiant shifts by 16%).

`los_fit='least_squares'` (`--losfit least_squares`) fits the signed angles by plain linear least squares.
The legacy L1 fit (`los_fit='angles'`, `--losfit angles`) minimizes the weighted sum of unsigned angles with
Nelder-Mead (`angleSumMeasurements2Line()`, `nelderMeadLine()`), preceded by smoothing continuation
(`LOS_SMOOTHING` = 10, 1, 0.1, 0.01 arcsec) to avoid stopping at L1 kinks.

![How far the radiants of 344 fireballs were from the best line, before and after the smoothing](figures/Trajectory_los_smoothing.png)

### Refraction of the meteor

The astrometry of a star-calibrated camera removes the refraction of a star from every pick: RMS by Bennett's
formula scaled for the station height, or, for a plate fitted to the stars without a refraction model, because
the plate absorbs it in its distortion. The light of a meteor crosses only the air below it and is bent less,
so its lines of sight come out too low. For a meteor at 100 km the error at the meteor is about 30 m at 15 deg
elevation, 70 m at 10 deg and 220 m at 5 deg, and much larger for a fireball low in the atmosphere. No input
can have corrected for this already, as the distance to the meteor is not known at the calibration.

The solver therefore corrects every station by default (`meteor_refraction=True`). The least squares
line-of-sight fit takes the distance along each line of sight to its first line (the soft-L1 seed), raises the
elevation by the part of the star's refraction that the meteor does not get (`meteorRefraction()`), and fits
the corrected lines of sight. The fraction is integrated to first order along the line of sight over a
spherical Earth in the ISA atmosphere. Against an exact ray trace it is within 0.5 m at the meteor above 10
deg elevation and 4 m at 5 deg. It costs about 16 ms per 1000 points.

The refraction of a star is Bennett's formula times the scale which an ECSV file written by RMS gives
(`refraction_scale`, CroatianMeteorNetwork/RMS#1239), otherwise times the ISA scale of the station height. The
correction is applied once to each station: each observation remembers it (`meteor_refraction_applied`), so
the rebuilt observations, the Monte Carlo runs and a saved trajectory solved again are not corrected twice,
while a station added later and the observations of a pickle from an older version of WMPL are corrected.
`meteor_refraction=False` turns it off. The `angles` fit and the Gural solver do not apply it.



## Error of the astrometric calibration in the uncertainties

The Monte Carlo runs add random noise to every point, with the scatter of the residuals of its station. This
is right for the errors which are different in every point, such as the noise of the centroids. But an error
of the astrometric calibration (the plate) moves all points of a station together. For example, if the plate
is off by 30 arcsec in the part of the image where the meteor is, all points are off by 30 arcsec, which is
15 m at 100 km. The residuals do not show it, as the line moves with the points, and more points do not make it
smaller. So without it the uncertainties are too small, mostly the ones of the position.

If the error of the calibration of a station is known, the solver adds it to the uncertainties. It is given
with two numbers, both in arcsec and 1 sigma along one direction on the sky:

- **offset** - the error common to all points, at the middle of the track;
- **tilt** - the change of the error from the middle to either end of the track.

### Where it comes from

- **ECSV files.** SkyFit2 and `ApplyAstrometryECSV` in RMS write `calib_error_offset_arcsec` and
  `calib_error_tilt_arcsec` in the header. RMS computes them from the residuals of the calibration stars near
  the meteor and from the uncertainty of the fitted plate. The offset is usually 20 to 90 arcsec for a 4 mm
  lens on a 720p camera and 5 to 20 arcsec for a 6 or 8 mm lens. The files of older versions of RMS do not
  have them: apply the astrometry again with the new version. A plate which was fitted before June 2024 has to
  be fitted again on its stars first, as the new version reads its pointing wrong by a few tenths of a degree.
- **The command line.** `--caliberr OFFSET TILT` of `wmpl.Formats.ECSV` gives the error for the stations whose
  file does not have it. The tilt can be left out.
- **Python.** Set `obs.calib_error = calibrationErrorFromArcsec(30.0, 6.0)` (from
  `wmpl.Trajectory.Trajectory`) for every `obs` in `traj.observations` before `traj.run()`.

```
python -m wmpl.Formats.ECSV /path/to/event/*.ecsv --caliberr 30 6
```

A station without the error is solved as before, with the noise of the points only. If no station has it,
nothing changes and the results are the same to the last digit.

### What it does

Every Monte Carlo run is solved twice. The first time it only has the noise of the points, as before. The
second time all points of every station are also moved by a random offset and tilt, across and along the
track, drawn from the given error. The first solution decides if the run is kept and which run is the best, so
the trajectory and the orbit are the same with and without the error, and a run is not thrown away because its
stations agree less with each other. The second solution gives the uncertainties, the confidence intervals,
the covariance matrices and the fraction of the runs below the escape velocity. The Monte Carlo runs take
about twice as long with `--uncertgeom`, and about 1.4 times as long otherwise.

The report has the errors which were used:

```
Astrometric calibration errors in the uncertainties (1 sigma along one direction):
        US0001: offset 28.5 arcsec, change to the ends of the track 4.6 arcsec
        US0002: not known
```

### How much it changes

The figure shows how often the true value is inside the 68% and the 95% interval, for 106 to 107 random
synthetic meteors for each number of stations. Their stations have 30 arcsec of noise per point, and random
calibration errors with a sigma of 30 arcsec (offset) and 10 arcsec (tilt). The intervals should have the
truth in 68% and 95% of the cases (dashed lines). The position is the one of the line across itself, at the
beginning of the meteor.

![How often the truth is inside the intervals, without and with the calibration error](figures/Trajectory_calibration_error.png)

| 95% interval, truth inside | Radiant | Position | Speed |
| :--- | :--- | :--- | :--- |
| 2 stations, noise only -> with the calibration error | 92% -> 98% | 50% -> 94% | 90% -> 94% |
| 3 stations | 93% -> 98% | 60% -> 94% | 90% -> 95% |
| 5 stations | 90% -> 99% | 69% -> 96% | 91% -> 95% |

More stations help little, as every station has its own error and there are only a few of them. If the error
is given but the stations have none, the intervals are too wide (the 68% interval of the position then has the
truth in 99-100% of the cases), so do not give an error which is larger than the real one.

How much the uncertainties grow depends on the number of points and on their noise. In short and faint meteors
the noise of the points is larger than the error of the calibration, and in long meteors with many good points
it is the other way around. The uncertainties become larger by these factors:

| Meteors | Radiant | Position | Speed |
| :--- | :--- | :--- | :--- |
| 20 real meteors of 4 GMN cameras (4 mm lens, about 9 points per station, median over the meteors) | 1.04 | 1.2 | 1.01 |
| Synthetic meteors of the figure, 2 stations (median) | 1.3 | 2.6 | 1.3 |
| Synthetic fireball, 4.5 s and 110 points per station, 2 stations, 30 arcsec of noise | 2.5 | 5.5 | 1.7 |
| The same with 15 arcsec of noise | 4.7 | 11 | 2.9 |

### Limits

- The error is only as good as what RMS knows from the stars. It does not have a move of the camera between
  the image with the stars and the meteor, a wrong clock, and an error in the coordinates of the station.
- The formal sigma of the line-of-sight fit in the report has only the scatter of the points.
- The pre-atmospheric velocity correction is not applied if the drag is too uncertain, and the error of the
  calibration counts there too. In rare cases this changes the orbit.
- The weights of the stations do not depend on the error, so a station with a bad calibration has the same
  weight as the others.
- The correlator does not use it, as its Monte Carlo stage would take twice as long and the uncertainties of
  most of its meteors would hardly change (first row of the table). The solver of
  [objects bound to the Earth](GeocentricTrajectory.md) and the Gural solver do not use it either.



## Drag-coupled timing and initial velocity estimation

By default (`drag_fit_timing=True`), the solver couples the 3D line-of-sight fit with a physical drag-timing
model (`DragTimingFit`) that solves `dv/dt = -K(L)*rho(h)*v_air^2 + g_along` with a non-decreasing ballistic
coefficient `K(L)` jointly with free station clock offsets. Unlike the legacy pairwise-overlap timing solver
(`drag_fit_timing=False`), this handles non-overlapping stations and unobserved gaps smoothly and runs more
than 2x faster in bulk correlation.

With 3 or more used stations, the solver also computes the clock offsets which the stations would need without
the limit of `--maxtoffset`. If one of them is beyond the limit and a fit with a wider limit confirms it by more
than 10%, the station without which the times of the others agree best is ignored.

### Choosing `drag_initial_velocity_method`

On short, faint meteors observed at high altitudes where air density is tiny, fitting a completely free initial
ballistic coefficient `K_0` from the very first frame makes `v_init` and `K_0` strongly collinear: astrometric
and timing noise can inflate `K_0`, biasing `v_init` high and creating spurious hyperbolic orbits. Conversely,
forcing zero drag over the first 40 % removes the noise blow-up but underestimates `v_init` by the true early
deceleration (~70-100 m/s).

The `drag_initial_velocity_method` parameter on `Trajectory` (and `--drag-initial-velocity-method` on
`wmpl.Trajectory.CorrelateRMS`) lets you choose how the drag-coupled solver handles deceleration in the first
40 % of the trajectory:

| Method | What it does | When to use |
| :--- | :--- | :--- |
| `early_decel_from_late_drag` *(default)* | Fits with zero drag (`K = 0`) over the first 40 % of track length for stability, then analytically reconstructs `v_beg` over that prefix using `K_early = clip(0.55 * K(0.80), 0, 1.3) m^2/kg` measured from the meteor's own second half. **Does not use photometry.** | **Default for faint meteors when photometry is uncalibrated, saturated, or unavailable (e.g. GMN).** |
| `early_decel_from_photometric_mass` | Same stable zero-early-drag fit over the first 40 %, then reconstructs `v_beg` using the single-body ballistic coefficient `K_body = clip(0.022 / m_phot^(1/3), 0.03, 2.0) m^2/kg` from the meteor's absolute magnitudes. Automatically falls back to `early_decel_from_late_drag` if magnitudes are missing. | **Opt-in for faint meteors from instruments with reliable, well-calibrated photometry (e.g. EMCCD, CAMO).** |
| `constant_early_velocity` | Fits with zero drag (`K = 0`) over the first 40 % and free monotonic drag afterward, with **no** early-deceleration back-correction. | When you want the simplest assumption-free initial speed (the drag-coupled equivalent of the legacy 40 % linear fit). |
| `full_drag_fit` | Fits full monotonic atmospheric drag `K(L)` starting from the very first observed point. | Fireballs, deeply penetrating meteors, shallow/low-entry-angle meteors (<= 10 deg), and trajectories with unobserved gaps. |

### Automatic upgrade to `full_drag_fit`

Whenever a meteor has significant observable deceleration right from the start or needs full drag propagation
across a gap, `dragFitNeeded()` automatically upgrades the fit to `full_drag_fit` (even when one of the
faint-meteor methods is configured):

- stations lack enough pairwise length overlap to form a single connected graph;
- an unobserved gap spans more than 10 % of the observed track length with at least 3 points on each side;
- the entry angle is shallow (`< 10 deg`); or
- the meteor is both long (`> 2 s`) and penetrates deeply (`< 50 km` end height).

The solver also checks this in the data. A meteor can already decelerate strongly at its first measured point,
e.g. a fragment of a fireball, or a meteor which enters the field of view late. Assuming no drag over the first
40 % then gives an initial speed which is too low by 0.5 km/s or more. For the faint-meteor methods, the first pass
therefore fits the drag both ways, and `full_drag_fit` is used from then on if:

- the full drag fit follows the measured lengths significantly better (the chi-square is smaller by more than 4,
  which is 2 sigma, `DRAG_EARLY_MIN_DCHI2`); and
- its ballistic coefficient at the first point is at most 1.3 m^2/kg (`DRAG_LATE_K_MAX`). Small errors of the first
  points of a faint meteor also look like a deceleration, but only an unrealistically large drag explains them at
  90-100 km.

![Initial speed of meteors which decelerate from their first point](figures/Trajectory_early_deceleration.png)

*(a) A simulated meteor which is first seen at 68 km. (b) Errors of the initial speed of 318 simulated meteors which
are first seen after they lost 5, 10 or 20 % of their speed.*

The method actually used for a solved trajectory is stored on `traj.drag_initial_velocity_method_used` (along
with `traj.drag_k_early` and `traj.drag_dv_early`) and printed as `Early v_init` in the Drag fit section of
the text report. Monte Carlo runs preserve the nominal method choice and propagate the early-deceleration
reconstruction on every MC trial.

### Usage examples

```python
# Faint meteor without trusted photometry (default, e.g. GMN)
traj = Trajectory(jdt_ref, drag_fit_timing=True,
    drag_initial_velocity_method='early_decel_from_late_drag')

# Faint meteor with well-calibrated photometry (e.g. EMCCD / CAMO)
traj = Trajectory(jdt_ref, drag_fit_timing=True,
    drag_initial_velocity_method='early_decel_from_photometric_mass')

# Force full unconstrained drag from the first observed point
traj = Trajectory(jdt_ref, drag_fit_timing=True,
    drag_initial_velocity_method='full_drag_fit')
```

In bulk RMS correlation (`wmpl.Trajectory.CorrelateRMS`):

```bash
# Default GMN mode: fast drag-coupled solver on all meteors, photometry-free early decel on faint meteors,
#   and automatic full_drag_fit on gaps, shallow (<= 10 deg), and long deep meteors
python -m wmpl.Trajectory.CorrelateRMS /path/to/rms_data

# Calibrated-photometry archive (e.g. EMCCD)
python -m wmpl.Trajectory.CorrelateRMS /path/to/data --drag-initial-velocity-method early_decel_from_photometric_mass

# Legacy pairwise timing on faint meteors, drag fit only on gated events (PR #269 behavior)
python -m wmpl.Trajectory.CorrelateRMS /path/to/rms_data --dragfit auto
```

### Validation summary

- **Synthetic MetSim erosion faint meteors (`N = 333`, 15-72 km/s, coupled LoS + 20 MC runs):**
  `early_decel_from_late_drag` achieves `-33 +/- 199 m/s` vs true `v_beg` (2.4 % `> 1 km/s` outliers,
  2.4x faster than legacy's `-54 +/- 304 m/s` and 8.4 % `> 1 km/s` outliers) with calibrated MC uncertainties
  (`MAD(z) = 1.02` vs `5.24` for legacy). `early_decel_from_photometric_mass` further tightens this to
  `-27 +/- 191 m/s` (`MAD(z) = 1.01`).
- **Dedicated low-entry-angle faint MetSim test (`N = 80`, 5-20 deg, 15-60 km/s):** confirms the 10 deg
  upgrade gate to `full_drag_fit`, with 0 % `> 500 m/s` errors across all 80 cases.
- **Real GMN data (2026-11-28, `N = 2,777` quality-filtered meteors, coupled LoS + MC):** 100 % solved,
  >2.5x faster than legacy, hyperbolic fraction `6.23 %` (vs `6.09 %` gated legacy and `9.69 %` unmodified
  `full_drag_fit`), and tighter shower `V_g` dispersion on 8 of 11 showers (`mean MAD ratio = 0.944`).
- **Meteors which decelerate from their first point (`N = 318`, simulated, first seen after they lost 5, 10 or 20 %
  of their speed):** the initial speed is off by more than 500 m/s in 13 % of the cases, against 26 % without the
  check. The check changes 3 % of 666 simulated faint meteors, with the same errors as before, and 1 of 1,309 real
  Geminids of 2026.



## The deceleration as two parameters

The report of every trajectory has the parameters `a1` (m) and `a2` (1/s) of the Jacchia (1955) equation, and the
pickle has them in `traj.jacchia_fit`. With them and the initial velocity you can compute the velocity at any
time during the meteor:

```
v(t) = v_init - a1*a2*exp(a2*t)
```

`t` is the time in the table of the points in the report. For the velocity at the end, use the largest one. In
Python:

```python
from wmpl.Trajectory.Trajectory import jacchiaVelocityFunc

t_end = max([np.max(obs.time_data[obs.ignore_list == 0]) for obs in traj.observations if not obs.ignore_station])
v_end = jacchiaVelocityFunc(t_end, traj.jacchia_fit[0], traj.jacchia_fit[1], traj.v_init)
```

If the meteor does not slow down, both parameters are zero.

The parameters describe the velocity of the [drag fit](#drag-coupled-timing-and-initial-velocity-estimation).
The velocity at the end is the same as in the drag fit, and before it is as close as the equation allows. For
3509 GMN meteors, the largest difference along the track is under 0.4 km/s for 68 % of them and under 1.0 km/s
for 95 %. For a fireball which slows down very strongly it can be a few km/s in the middle of the track, as an
exponential function cannot follow a deceleration which gets weaker again. Use the drag fit in
`traj.drag_timing_fit` (`time_grid` and `vel_grid`) if you need the exact velocity there.

![Velocity from a1 and a2](figures/Trajectory_jacchia_velocity.png)

*Left: the velocity of the asteroid 2022 WJ1 from the drag fit, and from `a1` and `a2`. Right: the velocity at
the end of 3509 GMN meteors from `a1` and `a2` against the one of the drag fit. Before, `a1` and `a2` were fitted
to the measured lag, where the noise of the last points often made the deceleration much too strong (16 values
under -20 km/s are not shown).*

Without the drag fit (the legacy solver), the parameters are fitted to the lag of all stations. The parameters of
the single stations are always fitted to the lag of the station.

## How the solver takes gravity into account

A meteor does not fly in a straight line: gravity bends its path down. The solver fits a straight line to
the lines of sight of all stations, so it fits the line the meteor would have followed without gravity,
the line along its direction of flight at the beginning, and moves every point of the model down from that
line by how far gravity has pulled the meteor at that time (the gravity drop). The line, and so the
radiant, is only right if the drop is right.

### The drop

Gravity pulls the meteor towards the centre of the Earth. Only the part of the pull across the path moves
the meteor off the line. The part along the path speeds it up, which is already in the lengths measured
along the line.

The pull across the path gives the meteor a small speed across the path, which grows by `g_across` every
second, and the air slows that speed in the same way as it slows the meteor: if the meteor loses 20 % of its
speed in a second, it also loses 20 % of its speed across the path. So the speed across the path `w`
follows

```
dw/dt = g_across - (a_drag/v)*w
```

where `v` is the speed of the meteor and `a_drag` its deceleration by the air (the change of its speed
without gravity along the path). The drop is the integral of `w` over time. Gravity is taken from the
centre of the Earth at every point along the line, so it also turns with the curvature of the Earth along
long, shallow paths (`gravityDropTable()` in `Trajectory.py`).

The air rotates with the Earth, eastwards at up to 465 m/s at the equator, so the drag acts against the
velocity of the meteor relative to the air, not against its velocity in ECI. The drag pulls the speed
across the path towards the speed of the air across the path, so the equation is

```
dw/dt = g_across + a_drag/(v - u_along)*(u_across - w)
```

where `u = omega x r` is the velocity of the air at the points of the line. This moves a decelerating
fireball across its line even without gravity. On a fireball which slows from 13 to 3.3 km/s at 45 deg N,
integrated with the rotating air, the radiant is within 2.1 arcsec and the positions within 0.8 m, against
525 arcsec and 284 m with the air at rest in the solver. The rotating air is used by default.
`Trajectory(air_rotation=False)`, or `--disableairrot` on the command line, keeps the air at rest in ECI.

340 fireballs of the GMN and UWO databases were solved without the Monte Carlo, with and without the
rotating air. The radiants moved by 161 arcsec (median) and by 916 arcsec at the 90th percentile,
depending on how much the fireball slows:

| Speed lost (1 - v_avg/v_init) | Events | Radiant moved (median) | Change of the angular residuals (median) |
| :--- | ---: | ---: | ---: |
| below 5 % | 100 | 17 arcsec | 0 % |
| 5 - 15 % | 120 | 247 arcsec | -1.6 % |
| 15 - 30 % | 79 | 374 arcsec | -2.9 % |
| above 30 % | 11 | 1747 arcsec | -30 % |

The residuals of all 11 fireballs which lost more than 30 % of their speed went down. In some events the
residuals of single stations at the slow end went up, mostly of uncalibrated casual videos whose picks
could have been adjusted to the old solution. Solving takes 12 % more CPU time, as the minimisation
needs more steps.

Before, every point was dropped by the free fall `g*t^2/2` along its own vertical. That is right for a
short, fast meteor, but a decelerating fireball drops much less than a free fall, and the vertical is not
the direction across the path. The figure shows the drop of two fireballs below the line of their beginning,
integrated exactly with gravity and drag (dotted), with the free fall (orange) and with the drop across the
path slowed by the drag (blue). The fireball which slows from 13 to 3.3 km/s drops by 74 m, not by 102 m.

![The drop below the line of the beginning of two fireballs](figures/Trajectory_gravity_drop.png)

### The speeds

The drop needs the speed of the meteor at every time. The solver takes it from the pass before the gravity
pass, by fitting the drag equation

```
dv/dt = -K*rho*v^2 + g_along
```

to the lengths and times of the used points of all stations, with the air density of the NRLMSIS model
along the line and a ballistic coefficient `K` which can only grow, as in [DragFit](DragFit.md), but only
over the observed part (`wmpl.Utils.DragVelocity`). This takes about 30 ms. If there are fewer than 12
points or the fit fails, the Jacchia (1955) model of the length is fitted instead. The speeds are kept in the
trajectory as `traj.gravity_vel`.

Gravity along the path speeds the meteor up, and the lengths keep the length it gained from it,
`g_along*t^2/2`, as they are the real distances along the path (DragFit and MetSim model it). It is taken off
before the initial velocity is fitted to the lengths, so the initial velocity is the speed at the beginning,
and off the lag, so the lag is the deceleration by the air only.

The drop starts at the first time of the used stations (`traj.gravity_t0`), so a station which the solver
does not use does not change the solution.

### Checks

The tests in `wmpl/Trajectory/Tests/test_GravityDropAcrossPath.py` integrate fireballs exactly, with the
central gravity of the Earth, the drag and the mass loss, observe them from three stations and solve them.
Without noise, the radiant was off by 4 to 26 arcsec with the free fall and the lengths by 25 to 215 m.
With the drop across the path slowed by the drag, the radiant is within 0.2 arcsec and the lengths within
3 m. With 30 arcsec of noise on the measurements, the median error of the radiant over 20 runs of the
decelerating fireball goes from 56 to 12 arcsec. For the fireball at 15 km/s it stays at 9-10 arcsec, which
is the noise.

![Radiant errors on exact synthetic fireballs](figures/Trajectory_gravity_synthetic.png)

344 fireballs of the GMN and UWO databases were solved again without the Monte Carlo. Their radiants moved
by 21 arcsec (median), more for longer events: about 1 arcsec for events shorter than 2 s, 12 arcsec for
2-5 s, 25 arcsec for 5-10 s and 29 arcsec for longer ones (3 or more stations). The residuals did not change
(median ratio 1.000), and solving takes 9 % longer. The largest moves are events seen from 2 stations, whose
line is weakly constrained, and events where the minimisation stopped early before.

![How far the radiants of 344 fireballs moved](figures/Trajectory_gravity_database.png)

### Older solutions

Pickles solved before the speeds were added have no `traj.gravity_vel`. DragFit and DynamicMassFit drop
their points vertically, as the solver did when it solved them, so they stay consistent with their line.
Solve them again to use the new drop.

Pickles solved before the rotating air was added are solved again with it, so their radiants move as in the
table above. Use `--disableairrot` to solve them again with the air at rest.

### Limits

- The drop is computed from the line of the current solution, so it assumes that the drop is small next to
  the path, as it is (hundreds of metres against tens to hundreds of kilometres).
- The Earth's gravity is that of a point mass. The flattening of the Earth changes it by about 0.1 %.
- The speeds come from one drag fit to all stations. If the timing of a station is wrong, so are the speeds
  at its times, but the drop changes slowly with the speed.
