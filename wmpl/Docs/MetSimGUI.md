# Fitting a meteor by hand with the MetSim GUI

**`wmpl.MetSim.GUI`** shows the light curve, the velocity and the lag of an observed meteor together with a
simulation of the [erosion model](MetSim.md). You change the parameters until the simulation follows the
observations. The [fit window](#fitting-in-the-fit-window) then finds the best values of the parameters you choose
and their uncertainties.

This page describes the input files, the options, and the way from opening an event to the final fit. What the
simulation computes is explained in [the MetSim ablation model](MetSim.md).

## Table of Contents

- [Quick start](#quick-start)
- [Options](#options)
- [Input files](#input-files)
  - [Light curve file](#light-curve-file)
  - [USG/CNEOS input file](#usgcneos-input-file)
- [Making the fit](#making-the-fit)
  - [Drag of faint meteors and fireballs](#drag-of-faint-meteors-and-fireballs)
  - [Fragmentation file](#fragmentation-file)
  - [Stations used in the fits](#stations-used-in-the-fits)
  - [Going back to an earlier solution](#going-back-to-an-earlier-solution)
  - [Loading a saved fit](#loading-a-saved-fit)
- [Saved files](#saved-files)
- [Fitting in the fit window](#fitting-in-the-fit-window)
  - [Step 1: the data](#step-1-the-data)
  - [Step 2: the parameters and the priors](#step-2-the-parameters-and-the-priors)
  - [Improving the start in seconds](#improving-the-start-in-seconds)
  - [Step 3: the settings](#step-3-the-settings)
  - [Step 4: the fit](#step-4-the-fit)
  - [Stopping and resuming a run](#stopping-and-resuming-a-run)
  - [The result of a run](#the-result-of-a-run)
  - [The files of a run](#the-files-of-a-run)
- [Fitting from the command line](#fitting-from-the-command-line)

---

## Quick start

Open the trajectory file of the solver:

```
python -m wmpl.MetSim.GUI 20240313_080411_trajectory.pickle
```

Open it again later with the saved fit:

```
python -m wmpl.MetSim.GUI 20240313_080411_trajectory.pickle --load .
```

A fireball often has a separate light curve, as the cameras used for the trajectory are saturated:

```
python -m wmpl.MetSim.GUI 20240313_080411_trajectory.pickle --lc light_curve.csv --load .
```

## Options

| Option | What it does |
|---|---|
| `TRAJ_PICKLE` | The trajectory file. With `--usg` it is the USG input file, and with `--all` the beginning of the names of the folders. |
| `-l`, `--load` | Loads a saved fit (JSON). `--load .` takes the file ending with `sim_fit.json` next to the trajectory. |
| `-c`, `--lc` | Adds a light curve from a CSV file, see [below](#light-curve-file). |
| `-e`, `--ecsv` | Adds observations from ECSV files. Wildcards can be used, e.g. `/path/*.ecsv`. |
| `-m`, `--met` | Adds the magnitudes or the lag from a METAL or mirfit `.met` file. |
| `-w`, `--wid` | Loads mirfit `wid` files with the wake. Wildcards can be used, e.g. `/path/wid*.txt`. The file `wid_01_<frame>.txt` belongs to the station `1` or `01T`, also with an ending such as `01T'-Mirfit`. |
| `-a`, `--all` | Finds the trajectory, ECSV, METAL `.met` and `wid` files by itself. For data in `20200526_012345_mir` and `20200526_012345_met`, give `/path/20200526_012345 --all`. |
| `--usg` | Opens a [USG/CNEOS input file](#usgcneos-input-file) instead of a trajectory. |
| `--refitatm` | Fits the air density of an old saved fit again, instead of using the saved one. |

Run `python -m wmpl.MetSim.GUI --help` for the options of the atmosphere model.

## Input files

### Light curve file

A CSV file with the time (s), the height (km) and the absolute magnitude of every point. Every station starts
with a `# Station:` line, and the other lines which start with `#` are comments:

```
# Station: XX0001
# Time (s), Height (km), Abs Magnitude
0.5672, 102.400, -8.021
0.6006, 101.217, -8.036
0.6339, 100.035, -8.142
# Station: XX0002
0.7007,  97.670, -8.703
0.7340,  96.488, -8.788
0.7674,  95.305, -9.084
```

All three values are needed in every line. The heights are used to compare the points with the simulation. The same file is used by the nested sampling with its `--lc`
option.

### USG/CNEOS input file

Fireballs seen by US government sensors have a light curve, but only one speed and one reference point. They
are given in a text file, which is read as a Python module (the intensities here are only an example):

```python
# Time (UTC) and location of the peak brightness
time = "2019-06-22 21:25:47"
lat = 14.9
lon = -66.2

# Height at the peak brightness (km)
ht = 25.0

# Radiant: azimuth (+E of due N, deg) and entry angle (above the horizon, deg)
azimuth = 109.7
entry_angle = 27.9

# Speed (km/s)
v = 16.5

# Power of a zero-magnitude meteor (W)
P_0m_bolo = 3030

# Time (s), intensity (W/ster)
usg_intensity_data = [
(-0.033, 1.25e+12),
( 0.000, 1.48e+12),
( 0.033, 1.31e+12)]

# Other light curves with the same time base (optional): time (s), absolute magnitude
additional_lcs = {}
additional_lcs["GLM"] = [
(-0.033, -23.9),
( 0.000, -24.3)]
```

The magnitude is computed from the intensity `I` as `-2.5*log10(I/248)`, and the time is counted from the peak.
**The heights of the points are not measured.** They are computed from the height at the peak with a constant
speed, so they are too low after the fireball starts to slow down. The lag and the deceleration are not known
either, and the GUI shows them as zero.

The [nested sampling](../Dynesty/README.md#usgcneos-fireballs) reads the same file with its `--usg` option. It
compares the light curve in time and not at these heights, so it is not affected by the constant speed.

As the file is run as Python code, only open files you trust.

## Making the fit

1. Set the mass, the speed, the bulk density and the ablation coefficient, and click `Run simulation`.
   For a fireball, also choose `Fireballs` in the menu `ΓA`, see [Drag of faint meteors and fireballs](#drag-of-faint-meteors-and-fireballs).
2. Compare the light curve, the velocity and the lag with the observations. `Fit time offset t0` fits the time
   at which the simulation passes the first observed point.
3. Turn on the erosion if the meteoroid sheds grains, and add a fragmentation file if it breaks up. The types
   of its entries are listed in [Fragmentation entries](MetSim.md#fragmentation-entries).
   The erosion and the fragmentation happen exactly at the given heights, so also small changes of a height
   change the simulation.
4. Click `Fit` when the simulation is close to the observations. The [fit window](#fitting-in-the-fit-window) finds the
   best values of the parameters you choose and their uncertainties. The state of a running fit is shown next to the
   button.
5. Click `Save fit parameters`.

### Drag of faint meteors and fireballs

![The menu with the drag for faint meteors, for fireballs and a custom value](figures/MetSimGUI_drag_menu.png)

The menu `ΓA` sets the product of the drag coefficient `Γ` and the shape factor `A`, which decides how strongly a body of a
given mass and density slows down:

- `Faint meteors`: 1.21, the default.
- `Fireballs`: 0.78, for bodies larger than a few cm.
- `Custom`: the value typed in the box below the menu.

The box shows the value which is used. [The MetSim guide](MetSim.md#the-drag-coefficient-078-for-fireballs-121-for-faint-meteors) explains where the values come from
and which one to use for the sizes in between.

- **Saved fits** are loaded with their own `Γ` and `A`, and the menu shows `Custom` if their product is another value.
- **Fragmentation file:** the `Gamma` of an entry is relative to the one in the `INIT` line. An entry with the same `Gamma`
  has the `ΓA` of the menu, and one with half of it has half of the `ΓA`.
- **Fit window:** the drag coefficient in the table is `Γ` alone, which is 1 at the start of a new fit. A fitted value of
  1.1 means that `ΓA` is 10% larger than the one in the menu, and the menu shows the new product after `Accept`.

### Fragmentation file

The entries are edited in a text editor, and the file is read again on every run. The file shows rounded values,
e.g. the height to 1 m. The GUI keeps the exact values of an entry, such as those of a loaded fit, as long as you
do not change its line. If you change anything in a line, all values of that line are taken as they are written.

### Stations used in the fits

The fit window, `Fit time offset t0` and the RMS in the history use the points which are shown in the plots:

- **Light curve:** the magnitudes of all files, or those of the separate light curve instead of the ones in the
  trajectory file if it is given with `--lc`. Magnitudes of +8 and fainter in the trajectory file are not used, as
  cameras without photometry often have such values.
- **Length:** the points of the trajectory and of the ECSV files, and those of a `.met` file if they were
  measured with mirfit.
- Points which were ignored in the trajectory solution only give their magnitudes, at the height at which the
  meteor was at their times. A station with all points ignored is not used.

A station can be left out in the [first step of the fit window](#step-1-the-data), separately for its light curve and its
length. A station which is in the trajectory more than once has a row for each of its observations. The choice is not
saved, and all stations are used when the GUI is opened again.

### Going back to an earlier solution

Hold `Show previous` to see the simulation before the last one. The values you typed since then are kept. If one
of them cannot be read, you get a message about it instead.

Click `History` for a list of all solutions which were simulated since the GUI was opened:

![Window with the simulated solutions](figures/MetSimGUI_history.png)

*Six solutions of the example meteor. The fifth one was restored, as the last change made the fit worse.*

- **RMS mag** and **RMS length** are the root mean squares of the differences between the observed points and the
  simulation, as they are plotted, with the number of points in brackets. `25 of 36` means that the simulation
  only gives light at the heights of 25 of the 36 points. The points of the chosen
  [stations](#stations-used-in-the-fits) are used, so do not compare the values of solutions which were simulated
  with different stations. Simulate a solution again to update its values.
- **Changed** lists the parameters which differ from the solution simulated before it, with their names in the
  saved file.

Select a solution and click `Restore`, or double-click it. All parameters are set back, also those without an input
box, and the solution is simulated again, which gives exactly the same result. **Its fragmentation entries are
written to the fragmentation file**, so open the file again if you have it in a text editor. Values which you typed
or wrote to the file but did not simulate are lost. The chosen stations stay as they are.

The same solution is only listed once. The options of the plots and of the wake do not make a new solution. The
list is not saved when the GUI is closed, so click `Save fit parameters` to keep a solution.

### Loading a saved fit

Click `Load fit parameters` and choose a JSON file. This gives the same result as starting the GUI with
`--load`: all input boxes are set to the values in the file, also the time step, the heights at which the simulation
begins and ends, and the power of a zero-magnitude meteor. The fragmentation entries replace those in the
fragmentation file. The fit is then simulated and added to the history, from which you can go back to your
earlier solution. Values which you typed but did not simulate are lost.

You are asked before the fit is loaded if the fragmentation file has entries which were not simulated since the
GUI was opened, as they would be replaced and lost. Cancel and copy the file first if you need them.

You are also asked if the fit can give another simulation than when it was saved:

- **It is of another event**, i.e. the time of its atmosphere differs by more than a minute from the time of this
  event. The speed, the zenith angle and the heights are taken from the file, so change them for this event. The
  atmosphere and the rotation of the Earth are always those of this event.
- **It was made with another atmosphere model, or with another solar and geomagnetic activity**, e.g. because the
  measured activity was not available yet. The model and the activity with which the GUI was started are used.
- **It was saved by an older version**, which used a polynomial for the air density or included the rotation of the
  Earth in the speed. The polynomial is taken from the file, unless the GUI was started with `--refitatm`, and the
  speed is converted.
- **The file does not say for which event it was made**, as in older versions.
- **The file is a simulation on another planet**, made by
  [PlanetMeteor](MetSim.md#simulating-a-meteor-on-another-planet), and not a fit of this event. The GUI keeps the
  atmosphere, the gravity and the radius of the planet.

## Saved files

The files are saved in the folder of the trajectory:

| File | Content |
|---|---|
| `*_sim_fit.json` | The parameters, saved by `Save fit parameters`. The same file is overwritten every time, so copy it to keep more than one fit. |
| `*_sim_fit_latest.json` | The parameters of the last simulation, saved by itself after every run. `--load .` does not take this file. |
| `metsim_fragmentation.txt` | The fragmentation entries. The lines after `#` are comments and results of the last run. |
| `metsim_results.csv` | The last simulation: time, height, length, velocity, magnitudes and masses. |

## Fitting in the fit window

The fit window finds the values of the parameters you choose with which the simulation follows the observed points,
and the range of every parameter which agrees with them. All other parameters stay fixed at the values in the GUI. The
fit is a [nested-sampling run](../Dynesty/README.md) (Nautilus), which simulates the meteor with tens of thousands of
different values. It takes minutes to many hours, and **it is a separate program: you can go on with the GUI, close it,
or stop the run and resume it another day.**

The packages for it are installed once with `pip install --upgrade nautilus-sampler h5py dynesty`. Everything else in
the GUI works without them.

**The whole way in short:**

1. [Open the event](#quick-start) in the GUI, and change the parameters by hand until the simulation is close to the
   observations.
2. Click `Fit`, and go through the four steps with `Next >`: the data, the parameters and their priors, the settings,
   and the fit. All steps are filled with usual choices, with which only the mass and the speed are fitted. A step which
   is not complete has a warning sign, and says what is missing.
3. Click `Start` in the last step, and watch how the ranges of the parameters become narrower.
4. Click `Show the result` when the run has finished, compare the magenta line with the observations in the plots of the
   GUI, and click `Accept` to take the best solution.
5. Save it with `Save fit parameters`. The files of the run with the uncertainties are already in a new folder next to
   the event.

The steps can also be clicked at the top of the window. The green button is the one with which the fit goes on.

### Step 1: the data

![First step of the fit window with the stations](figures/MetSimGUI_fit_data.png)

*The Winchcombe fireball. The lag of Cardiff is left out, as it does not agree with the other stations.*

- **Choose the light curve, the lag or both.** Fit only the lag if the magnitudes cannot be trusted. The speed and the
  zenith angle are only known from the lag.
- **Remove the tick of a station** to leave out its light curve or its lag, for example if it was saturated or its clock
  is wrong. Its points stay in the plots of the GUI, but they are faint. The table gives the RMS of the points from the
  simulation in the GUI. A station whose RMS is more than 3 times larger than the usual one is named below the table.
- **`Lowest height` and `Highest height`** leave out all points below and above them. These heights are grey in the
  plots.
- **`Frames/s`** is needed because the simulated light is averaged over every frame. The rate is computed from the times
  of the points, so **type it if not every frame was measured**.

The choice of the stations is also used for `Fit time offset t0` and for the RMS in the
[history](#going-back-to-an-earlier-solution), see [which points are used](#stations-used-in-the-fits).

### Step 2: the parameters and the priors

![Second step of the fit window with the priors](figures/MetSimGUI_fit_priors.png)

*Three parameters of the main fragment are ticked, and three of the fragment EF8 further down. The prior of the mass is
logarithmic: 5 to 10 kg are as likely as 10 to 20 kg.*

**Tick the parameters which are fitted.** Fit the mass and the speed first, then a few others such as the ablation
coefficient or the start of the erosion, and the fragments at the end. A tick at a group chooses all of its parameters.
The buttons above the table choose the usual sets, e.g. `This fragment only` for the selected fragment. The
fragmentation entries are numbered from the highest one, separately for every type, e.g. `EF0`.

**The prior of a parameter says which values are possible before the observations are used**, and how likely they are.
Select a row to see its prior in the box on the right, with the value in the GUI as a black line. The default priors are
good for most fits, so only change what you know better:

| Type | What it means | Use it for |
|---|---|---|
| `uniform` | All values between the lowest and the highest one are equally likely. | Heights, and values which are known roughly |
| `logarithmic` | The same for the logarithm of the value. | Values for which only the order of magnitude is known, such as the masses, the grain masses and the erosion coefficients |
| `normal` | Values close to the centre are more likely, with the given sigma. The table shows +/-3 sigma, which are not strict limits. | Values which were measured in another way, such as the speed and the zenith angle from the trajectory |

- **The value in the GUI should be well inside of the range.** There is a red note if it is outside of the prior or close
  to its end.
- **Make the ranges wide enough.** A range which is too narrow gives uncertainties which are too small, while a wide one
  only makes the run a little longer. Think of what is physically possible and not of what you expect to find.
- The limits can also be typed in the table, which makes a normal prior uniform. Changed priors are bold, and `Reset` or
  deleting the text of a limit takes the usual one again. A prior which cannot be used is pink, and the reason is given
  below the table.
- Very small values are typed as in the table (`1.8x10^-8`) or as `1.8e-8`.
- A parameter with `(equal)` has the same value as another one, e.g. the ablation coefficient after the erosion change,
  and it changes together with it. Tick it only if it should get its own value.
- The zenith angle can change a little, e.g. by 0.01 deg, although it is not fitted. The angle before the effect of the
  rotation of the Earth is kept, and the one relative to the ground depends on the speed.

### Improving the start in seconds

`Improve the start (seconds)` in step 2 finds the best values of the ticked parameters **without their uncertainties**, in
seconds to a few minutes. It is useful

- **before a run**, if the manual fit is still rough, as the usual priors are made around the values in the GUI,
- **while you fit by hand**: tick one fragment, improve it, accept, and go on with the next one.

It does not replace the run, as it only finds the best solution close to the start, which can be one of many which fit
equally well. How it works is explained in [Quick Fit](../Dynesty/README.md#quick-fit).

1. Click the button. The ranges of the table are the limits, and `Stop` keeps the best values so far.
2. Compare the result, the magenta line in the plots of the GUI, with the observations.
3. Click `Accept` to take it into the GUI and the [history](#going-back-to-an-earlier-solution), or `Revert` to go back
   to the solution from before the fit, which also works after `Accept`.

A result at a limit is **red**, as better values can be outside of the range. `Improve again` makes new ranges around the
result. If a value moves to the limit again and again, the observations probably do not tell its value, or another
parameter is wrong.

### Step 3: the settings

- **Live points:** 2000 for a final result, and 500 for a first look. The mass and the speed of a simulated meteor
  needed 23 000 simulations with 300 live points and 79 000 with 2000, and the ranges were the same. With more parameters
  there can be other groups of good solutions, which a run with few live points can miss. The state of the run says so if
  its effective samples do not grow because of this. Start a new run with more live points then
  ([details](../Dynesty/README.md#if-the-effective-samples-do-not-grow)).
- **Processes:** the number of simulations which run at the same time. Choose fewer to go on working on the computer.
- **More settings:** the noise of the light curve which is relative to the brightness, and where in the frame the meteor
  was measured. The defaults are right for most meteors.

**The summary lists all choices in words**, with the time which the run will probably take and the folder of its files.
The time is computed from the measured time of one simulation, and it is a wide range because the number of simulations
depends on how well the observations limit the parameters. One simulation takes a few milliseconds for a faint meteor
and up to a few seconds for a fireball with many fragments. A larger time step (`dt`) makes it faster.

### Step 4: the fit

![Fit window during a run](figures/MetSimGUI_run_live.png)

*A run of six parameters of the Winchcombe fireball with 400 live points, 3 processes and a time step of 0.02 s, during
the search. The speed, the mass and the bulk density are already narrow, while the largest grain mass of the fragment
still has the whole range of its prior.*

`Start` starts the run and saves its files in a new folder. The line above the bar gives its state, and the bar how far it
is. The state is also shown next to the `Fit` button in the main window. A run has two phases:

1. **Search:** the simulations move from the whole prior to the best solutions.
2. **Final sampling:** more solutions are taken where the good ones are, until there are 10 000 effective samples, from
   which the ranges are computed.

After that the plots and the tables are made, which takes some more minutes, but the result can already be shown.

**The live plots** show how the run learns the parameters. The vertical axis is the range of the prior and the horizontal
one the time:

- The dark line is the median, the darker band has 68% and the lighter band 95% of the values. They begin with the ones
  of the prior and become narrower. The axis of a normal prior is +/-3 sigma, so its 95% band begins at +/-2 sigma. A
  band which stays as wide as at the beginning means that the observations say little about this parameter.
- The orange line is the best solution so far. It jumps between equally good solutions, mostly for parameters which are
  not well known. The dotted line is the value from which the run was started.
- `Zoom in` shows the last ranges instead of the whole prior.
- **During the search the ranges are preliminary.** They are the values which the search has not excluded yet, and not
  yet uncertainties. They are usually too wide, as the bad solutions are only removed step by step, and they can also
  move if a better solution is found somewhere else. Do not stop the run and use these numbers. After the search (the
  grey part of the plots) the ranges are computed from the final samples, and they only become more exact.

`Show the best so far` shows the best solution in the plots of the GUI without stopping the run. Use it to see early if
the model can follow the observations. If it cannot, stop the run and change the model.

**The time left is a range**, as nobody knows how many simulations are needed until the best solutions are found, and how
many of the last ones will be good enough to count. At the beginning, and for about half a minute after `Resume`, it is
not known yet. It was tested on 271 recorded runs:

| Part of the run which is done | Real time left was in the range | Up to 8 parameters | More than 8 parameters |
|---|---|---|---|
| 10% | 88% of the runs | 91% | 68% |
| 25% | 93% | 94% | 91% |
| 50% | 97% | 98% | 88% |
| 90% | 98% | 98% | 94% |

- The noise of the light curve and of the lag count as two parameters.
- **With more than 8 parameters it is less reliable**, and the range is wider, as some of these runs need many times more
  final samples than others. When the time was not in the range, the run mostly took longer.
- The highest value is usually about 3 times the lowest one, and more with few live points.
- It was tested in numbers of simulations. The real time also depends on what else the computer does. On Windows, the
  time for which a computer sleeps counts as time of the run, so the time left is too long after it.

### Stopping and resuming a run

- **`Stop`** saves the run and ends it, which can take until the simulations which are running have finished. Nothing is
  lost.
- **`Resume`** goes on from there, also after the GUI was closed or the computer was turned off. Open the same event, click
  `Fit`, and choose the run in the list of step 4. The number of processes can be changed in step 3 before. The time so far
  is the one of all parts of the run.
- **Closing the window or the GUI does not stop a run.** It is shown again when you open the event.
- **`New run`** starts another run with the choices of the steps 1 to 3. The run which is going on is not changed by
  anything you do in these steps. Two runs at the same time slow each other down.
- A run whose process has ended without a reason, e.g. as the computer was turned off, is shown as stopped. If a run has
  failed, e.g. as the disk was full, the last line of the error is shown, and all of it is in `run_output.txt`. Click
  `Resume` when the reason is gone. If the checkpoint is damaged, the run goes on from its copy, which is usually not more
  than 10 minutes older.

### The result of a run

![Fit window with the result of a run](figures/MetSimGUI_run.png)

*The same run after 37 800 simulations in 55 minutes, with its best solution in the plots of the GUI (magenta) next to
the manual fit (grey). The points of the lag of Cardiff are faint, as they were left out. The largest grain mass has the
note `(prior)`, so the observations say nothing about it. **The ranges are only a demonstration**, as they are for few
live points and with all other parameters fixed.*

`Show the result` shows the best solution as a magenta line in the plots of the GUI. `Accept` takes it into the GUI and
the history, and `Revert` goes back. The table gives for every parameter the best value, the median, and the range with
95% of the solutions.

**How to read the ranges:**

- **Look at the plots first.** If the best solution does not follow the points, the ranges mean nothing, as an entry is
  missing or a fixed parameter is wrong.
- **The ranges do not include the errors of the fixed parameters**, such as the luminous efficiency, or of the model.
- **A range with `(prior)` is not a measurement.** It is about as wide as 95% of the values which were allowed, so the
  observations say little or nothing about this parameter. This happens e.g. for the speed if only the light curve is
  fitted.
- **A red range reaches a limit of its prior**, so the observations do not limit the parameter there. Use a wider range,
  or accept that they cannot tell its value.
- The best solution has the highest likelihood of the light curve and the lag together, so one of the two can fit less
  well than before.
- The best solution can differ a little from the end of the orange line, as the result only uses the simulations after
  the search. Both fit equally well.
- The bands in the final plots are made from 2000 solutions which are chosen at random, so the edges of the 3 sigma band
  are only approximate. The values in the window and in the tables are computed from all solutions.

**Messages which you can get:**

- **The run is not started** if it would not simulate exactly the solution in the GUI, or if this solution does not cover
  all points. The message says why. You are asked first if a run with the same parameters, priors and points is still
  running.
- **The plots of the GUI still show an earlier solution, or the one of another run.** The table has the values of the run
  which is chosen in the list, so `Accept` is off until you show its solution or choose the shown run again.
- **The height or the speed at which the simulation ends (`h_kill`, `v_kill`) was lowered.** This is done if they would
  end the simulation above the last point or close to it. `Accept` takes the lower values into the GUI, too.
- **Differences from the GUI:** the parameters, points and stations in the GUI are not the ones of the run any more.
  `Accept` asks first, as the ranges are only valid for what was fitted.
- **The light curves of some stations do not follow the simulation**, for example as their magnitudes were not measured.
  Leave them out in step 1, or fit only the lag.

Fireballs seen by US government sensors (`--usg`) cannot be fitted here, as the heights of their points are not measured.
Use the [nested sampling](../Dynesty/README.md#usgcneos-fireballs) from the command line.

### The files of a run

The files are in a new folder next to the trajectory, e.g. `20210228_215416_nautilus_1`. The next run of the event gets
the next number, and no run is ever overwritten. Delete the folder of a run which you do not need any more.

| File | Content |
|---|---|
| `command.txt` | The command which starts, resumes or plots this run without the GUI. |
| `*_fit_problem.json` | Everything the run needs: the points, the ranges, the fixed values and the settings of the simulation. Copy it to another computer to run it there. |
| `*_manual_fit.json` | The solution in the GUI from which the run was started, which can be opened with `--load`. |
| `run_status.json`, `run_output.txt` | The state of the run with the values in the table of the GUI, and everything it has printed. |
| `run_history.json` | The ranges of the parameters during the run, which are shown in the live plots. |
| `*_nautilus.h5` and the files which begin with its name | The checkpoint from which the run is resumed, and `*_nautilus.h5.copy`, an earlier copy of it which is deleted when the run has finished. |
| `*.prior`, `*.extraprior` | The ranges in the form of the [prior files](../Dynesty/README.md#the-prior-file). |
| all others | The usual [plots and tables](../Dynesty/README.md#output-description) of the nested sampling. The speed and the zenith angle in them are the ones before the effect of the rotation of the Earth, so they differ from the ones in the GUI, which are relative to the ground. |

To repeat the same run by hand, add another output folder to the command in `command.txt`:

```
python -m wmpl.Dynesty.DynestyMetSim 20210228_215416_nautilus_1/20210228_215416_fit_problem.json --fit_problem \
    --cores 8 --nlive 2000 --output_dir repeated_run
```

## Fitting from the command line

A rough manual fit which was saved with `Save fit parameters` can be improved without the GUI by the
[quick fit](../Dynesty/README.md#quick-fit). It writes a new JSON file, which is opened with `--load`:

```
python -m wmpl.Dynesty.QuickFit 20240313_080411_trajectory.pickle --metsim_json 20240313_080411_sim_fit.json \
    --lc light_curve.csv --fit_params m_init,v_init
```

The nested sampling can also be started from a saved fit. This has more options, such as the
measured wake or the mass of a recovered meteorite, see the
[guide of the nested sampling](../Dynesty/README.md#step-by-step-from-a-manual-fit-to-the-uncertainties):

```
python -m wmpl.Dynesty.DynestyMetSim 20240313_080411_trajectory.pickle --output_dir results \
    --metsim_json 20240313_080411_sim_fit.json --lc light_curve.csv --fit_params m_init,v_init,sigma
```

The results of all runs are saved as JSON files too, which can be opened in the GUI with `--load`.
