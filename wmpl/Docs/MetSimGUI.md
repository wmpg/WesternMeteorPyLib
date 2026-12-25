# Fitting a meteor by hand with the MetSim GUI

**`wmpl.MetSim.GUI`** shows the light curve, the velocity and the lag of an observed meteor together with a
simulation of the [erosion model](MetSim.md). You change the parameters until the simulation follows the
observations. The saved fit can then be the start of a [nested-sampling fit](../Dynesty/README.md), which
gives the uncertainties.

This page lists the input files and the options, and how to go on from a manual fit. What the simulation
computes is explained in [the MetSim ablation model](MetSim.md).

## Table of Contents

- [Quick start](#quick-start)
- [Options](#options)
- [Input files](#input-files)
  - [Light curve file](#light-curve-file)
  - [USG/CNEOS input file](#usgcneos-input-file)
- [Making the fit](#making-the-fit)
  - [Fitting parameters in the fit window](#fitting-parameters-in-the-fit-window)
  - [Fragmentation file](#fragmentation-file)
  - [Stations used in the fits](#stations-used-in-the-fits)
  - [Going back to an earlier solution](#going-back-to-an-earlier-solution)
  - [Loading a saved fit](#loading-a-saved-fit)
- [Saved files](#saved-files)
- [From the manual fit to the uncertainties](#from-the-manual-fit-to-the-uncertainties)
  - [Starting a run from the fit window](#starting-a-run-from-the-fit-window)
  - [Starting a run from the command line](#starting-a-run-from-the-command-line)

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
| `-w`, `--wid` | Loads mirfit `wid` files with the wake. Wildcards can be used, e.g. `/path/wid*.txt`. |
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
2. Compare the light curve, the velocity and the lag with the observations. `Fit time offset t0` fits the time
   at which the simulation passes the first observed point.
3. Turn on the erosion if the meteoroid sheds grains, and add a fragmentation file if it breaks up. The types
   of its entries are listed in [Fragmentation entries](MetSim.md#fragmentation-entries).
   The erosion and the fragmentation happen exactly at the given heights, so also small changes of a height
   change the simulation.
4. Click `Fit window` when the simulation is close to the observations. The window finds the best values of the
   parameters you choose, see [below](#fitting-parameters-in-the-fit-window). It can also start a long run
   which finds their [uncertainties](#starting-a-run-from-the-fit-window).
5. `Auto fit refinement` is the older fit of all parameters at the same time.

### Fitting parameters in the fit window

The fit window finds the values of a few parameters with which the simulation follows the observed points best,
while all other parameters stay fixed. It uses the [quick fit](../Dynesty/README.md#quick-fit), where you can read
how it works and how well. You can use the GUI while a fit is running.

![Fit window after a fit, with the result in the plots](figures/MetSimGUI_fit_window.png)

*The Winchcombe fireball, starting from a rough fit with a too low mass and one fragment released too high (grey).
The magenta lines are the result after 63 simulations, which was not accepted yet. The mass of 12.6 kg is close
to the 12.5 kg of the careful manual fit.*

1. **Simulate a rough fit by hand**, and leave out bad stations with `Stations`.
2. **Click `Fit window`.** The mass and the speed are ticked at first.
3. **Choose the parameters.** Fit the mass and the speed first, then a few others such as the ablation coefficient
   or the start of the erosion, and the heights of the fragments at the end. A tick at a group chooses all of its
   parameters. To fit one fragment, select its row and click `This fragment only`.
4. **Click `Fit`.** Values which you typed in the GUI are simulated first. The number of simulations and the best
   values so far are updated during the fit, which takes seconds to a few minutes. `Stop` ends the fit and keeps
   the best values so far.
5. **Look at the result in the plots of the GUI.** It is the magenta line called `Fit, not accepted`. The solution
   in the GUI is not changed yet.
6. **Click `Accept` or `Revert`.** `Accept` takes the result into the GUI and adds it to the
   [history](#going-back-to-an-earlier-solution). `Revert` goes back to the solution from before the fit, and it
   also works after `Accept`. `Fit again` starts another fit from the result.
7. **Save the fit** with `Save fit parameters`.

**The table of the parameters:**

- The values have the units of the GUI. The fragmentation entries are numbered from the highest one, separately for
  every type, e.g. `EF0`. They have the same names in the [nested sampling](../Dynesty/README.md).
- `Now` is the value from which the fit starts. Move the mouse over it to see all digits, or over the name to see the
  name in the saved file.
- `Lowest` and `Highest` are the limits of the result. The default ones are those of the nested sampling. Click twice
  to type another limit, which is then bold. Delete the text to get the default one back. A range which cannot be
  used is pink, and the reason is given below the table.
- A result at a limit is **red**. Better values can be outside of the range, so click `Fit again`. It makes new
  ranges around the result, also in place of a typed limit which was reached. If a value moves to the limit again
  and again, the observations probably do not tell its value, or another parameter is wrong.
- A parameter with `(equal)` has the same value as another one, e.g. the ablation coefficient after the erosion
  change, and it changes together with it. Tick it only if it should get its own value.
- The zenith angle can change a little, e.g. by 0.01 deg, although it is not fitted. The angle before the
  effect of the rotation of the Earth is kept, and the one relative to the ground depends on the speed.

**The fitted points:**

- Choose the light curve, the lag or both. Fit only the lag if the magnitudes cannot be trusted.
- The points of the [chosen stations](#stations-used-in-the-fits) are used. `Lowest height` and `Highest height` leave
  out the points below and above them.
- `Frames/s` is needed because the simulated light is averaged over every frame. The rate is computed from the times
  of the points, so **type it if not every frame was measured**.

**What you should know:**

- **A fit cannot tell you that the model is wrong.** If the RMS stays much larger than the errors of the points, an
  entry is missing or a fixed parameter is wrong.
- **There can be a better fit which was not found.** Start again from other values, especially if you fit heights.
- The best values are the ones with the highest likelihood of the light curve and the lag together, so one of the two
  can fit less well than before.
- **If the fit does not start**, the message says why. This happens if no simulation in the ranges covers all points.
- **`h_kill` and `v_kill` are lowered by the fit** if they would end the simulation above the last point or close to
  it. The message tells you, and `Accept` takes the lower values into the GUI, too. The name of the solution in the
  history says so.
- **There is a warning with the names of the stations whose light curves do not follow the simulation**, for example
  as their magnitudes were not measured. Leave them out with `Stations`, or fit only the lag.
- If you change parameters, stations or points after the start of a fit, `Accept` tells you what was changed and asks
  you first, as the result belongs to the old ones.
- Closing the window stops a running fit without a result. A finished result which was not accepted is shown again
  when you open the window again.
- `Processes` is the number of simulations which run at the same time. The processes are started with the first fit
  and are used again by the next ones, so the first fit takes a few seconds longer.
- Fireballs seen by US government sensors (`--usg`) cannot be fitted here, as the heights of their points are not
  measured. Use the [nested sampling](../Dynesty/README.md#usgcneos-fireballs).

### Fragmentation file

The entries are edited in a text editor, and the file is read again on every run. The file shows rounded values,
e.g. the height to 1 m. The GUI keeps the exact values of an entry, such as those of a loaded fit, as long as you
do not change its line. If you change anything in a line, all values of that line are taken as they are written.

### Stations used in the fits

The fit window, `Auto fit refinement` and `Fit time offset t0` use the points which are shown in the plots:

- **Light curve:** the magnitudes of all files, or those of the separate light curve instead of the ones in the
  trajectory file if it is given with `--lc`. Magnitudes of +8 and fainter in the trajectory file are not used, as
  cameras without photometry often have such values.
- **Length:** the points of the trajectory and of the ECSV files, and those of a `.met` file if they were
  measured with mirfit.
- Points which were ignored in the trajectory solution are not used.

Click `Stations` to leave out a station, separately for its light curve and its length, for example one whose
light curve is saturated or whose clock is wrong. Its points stay in the plots, but they are faint. A station which
is in the trajectory more than once has a row for each of its observations. The choice is not saved, and all
stations are used when the GUI is opened again.

![Lag plot with one station left out, and the window with the checkboxes](figures/MetSimGUI_stations.png)

*The length of the station 01G is not used, so its points are faint.*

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
or wrote to the file but did not simulate are lost. The chosen stations and the settings of the auto fit stay as
they are.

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

## Saved files

The files are saved in the folder of the trajectory:

| File | Content |
|---|---|
| `*_sim_fit.json` | The parameters, saved by `Save fit parameters`. The same file is overwritten every time, so copy it to keep more than one fit. |
| `*_sim_fit_latest.json` | The parameters of the last simulation, saved by itself after every run. `--load .` does not take this file. |
| `metsim_fragmentation.txt` | The fragmentation entries. The lines after `#` are comments and results of the last run. |
| `metsim_results.csv` | The last simulation: time, height, length, velocity, magnitudes and masses. |

## From the manual fit to the uncertainties

A rough manual fit can be improved in seconds to a few minutes in the
[fit window](#fitting-parameters-in-the-fit-window). The same [quick fit](../Dynesty/README.md#quick-fit) can also be
run on a saved fit without the GUI. It writes a new JSON file, which is opened with `--load`:

```
python -m wmpl.Dynesty.QuickFit 20240313_080411_trajectory.pickle --metsim_json 20240313_080411_sim_fit.json \
    --lc light_curve.csv --fit_params m_init,v_init
```

A fit gives one solution, but not how well the parameters are known. The
[nested sampling](../Dynesty/README.md) (Nautilus) simulates the meteor with tens of thousands of different values and
finds the range of every parameter which agrees with the observations. It takes minutes to many hours, and it can be
started from the fit window or from the command line.

### Starting a run from the fit window

![Fit window with the result of a run](figures/MetSimGUI_run.png)

*The Winchcombe fireball, with a run of the mass, the speed and the height of one fragment, which was started from the
manual fit. It needed 21 900 simulations with 150 live points, which took 20 minutes with 4 processes and a time step of
0.02 s, and 3 minutes for the plots. **The ranges are only a demonstration**, as they are for few live points and with
all other parameters fixed.*

1. **Install the packages** once with `pip install --upgrade nautilus-sampler h5py dynesty`. The rest of the GUI
   works without them. If a package is missing or too old, the button gives the command for it.
2. **Improve the manual fit first** with the [quick fit](#fitting-parameters-in-the-fit-window), and click `Accept`.
   The run starts from the solution in the GUI.
3. **Tick the parameters** whose uncertainties you want to know, e.g. the mass and the speed, or one fragment with
   `This fragment only`. All others stay fixed at the values in the GUI.
4. **Check `Lowest` and `Highest`.** The run only tries values between them, and all of them are equally probable at
   the start, on a logarithmic scale for most parameters, e.g. the mass. The speed and the zenith angle are different
   if you do not type their limits: the values close to the manual fit are more probable, with a normal distribution
   of 500 m/s and 0.6 deg. The table shows +/-3 sigma of it, which are not strict limits.
5. **Choose the number of processes and click `Start a run`.** The run has the same data as a quick fit: the chosen
   stations, the light curve, the lag or both, the heights and the frame rates.
6. **Follow the run in the lines below the button**, which are updated every few seconds. They also say what the run
   fits: the stations, the light curve or the lag, the heights, the live points, and the frame rates and ranges you
   typed. **You can go on with the GUI, start another run or close the GUI, as the run is a separate program.** It is
   shown again when you open the fit window of the same event. The list has the start time and the parameters of all
   runs of the event.
   `Stop` saves the run and ends it, and `Resume` goes on from there, also with another number of processes or after
   the computer was turned off.
7. **Click `Show the result`** when the run has finished. The table shows the best value, the median and the 95%
   range of every parameter, and the magenta line in the plots of the GUI is the best solution. Hold the mouse over a
   range to see what the run allowed. `Accept` and `Revert` work as for a quick fit. The medians and the ranges belong
   to this solution and the fitted points, so they are hidden when you simulate another solution or leave out a
   station, and shown again when you go back.

**What you should know:**

- **The time** is the number of simulations times the time of one simulation, divided by the number of processes. One
  simulation takes a few milliseconds for a faint meteor and up to a few seconds for a fireball with many fragments,
  and its time is written in the terminal after `Run simulation`. A larger time step makes it faster. The final plots
  take more time, which is given separately, but the result can be shown before they are finished.
- **The bands in the final plots are made from 2000 solutions** of the run, which are chosen at random in proportion to
  their probability. The edges of the 3 sigma band are therefore only approximate. The values in the window and in the
  table of the results are computed from all solutions.
- **Use fewer `Live points`, e.g. 300, for a first look**, and 2000 for the final result. The mass and the speed of a
  simulated meteor needed 23 000 simulations with 300 live points and 79 000 with 2000, and the ranges were the same.
  With more parameters there can be other groups of good solutions, which a run with few live points can miss.
- **The ranges do not include the errors of the fixed parameters**, such as the luminous efficiency or the heights of
  the other fragments, or the error of the model itself. If the best solution does not follow the points, the ranges
  mean nothing.
- **A range with `(prior)` is not a measurement.** It is about as wide as 95% of the values which were allowed before
  the fit, so the observations say little or nothing about this parameter. This happens e.g. for the speed and the
  zenith angle if only the light curve is fitted.
- **A red range reaches `Lowest` or `Highest`.** The observations do not limit the parameter there. Use a wider range,
  or accept that they cannot tell its value.
- The noise of the light curve and of the lag is always fitted, too. It is only given in the files of the run.
- **The run is not started** if it would not simulate exactly the solution in the GUI, or if this solution does not
  cover all points. You are asked first if a run with the same parameters, ranges and points is still running.
- **`h_kill` and `v_kill` are lowered for the run** if they end the simulation too close to the last point, as in a
  quick fit. The message gives the new values, and `Accept` takes them into the GUI together with the best solution.
- If you change the GUI after the start of a run, the run is not affected. `Show the result` names the values, points
  and stations which are different now, and `Accept` asks first, as the ranges are only valid for what was fitted.
- A run whose process has ended without a reason, e.g. as the computer was turned off, is shown as stopped. If a run
  has failed, e.g. as the disk was full, the last line of the error is shown, and all of it is in `run_output.txt`.
  Click `Resume` when the reason is gone. If the checkpoint is damaged, the run goes on from its copy, which is usually
  not more than 10 minutes older.

**The files** are in a new folder next to the trajectory, e.g. `20210228_215416_nautilus_1`. The next run of the event
gets the next number, and no run is ever overwritten. Delete the folder of a run which you do not need any more.

| File | Content |
|---|---|
| `command.txt` | The command which starts, resumes or plots this run without the GUI. |
| `*_fit_problem.json` | Everything the run needs: the points, the ranges, the fixed values and the settings of the simulation. Copy it to another computer to run it there. |
| `*_manual_fit.json` | The solution in the GUI from which the run was started, which can be opened with `--load`. |
| `run_status.json`, `run_output.txt` | The state of the run with the values in the table of the GUI, and everything it has printed. |
| `*_nautilus.h5` and the files which begin with its name | The checkpoint from which the run is resumed, and `*_nautilus.h5.copy`, an earlier copy of it which is deleted when the run has finished. |
| `*.prior`, `*.extraprior` | The ranges in the form of the [prior files](../Dynesty/README.md#the-prior-file). |
| all others | The usual [plots and tables](../Dynesty/README.md#output-description) of the nested sampling. The speed and the zenith angle in them are the ones before the effect of the rotation of the Earth, so they differ from the ones in the GUI, which are relative to the ground. |

To repeat the same run by hand, add another output folder to the command in `command.txt`:

```
python -m wmpl.Dynesty.DynestyMetSim 20210228_215416_nautilus_1/20210228_215416_fit_problem.json --fit_problem \
    --cores 8 --nlive 2000 --output_dir repeated_run
```

USG/CNEOS light curves cannot be run from the window. Use the command line with the option `--usg`.

### Starting a run from the command line

A run can also be made from a fit which was saved with `Save fit parameters`. This has more options, such as the
measured wake or the mass of a recovered meteorite, see the
[guide of the nested sampling](../Dynesty/README.md#step-by-step-from-a-manual-fit-to-the-uncertainties):

```
python -m wmpl.Dynesty.DynestyMetSim 20240313_080411_trajectory.pickle --output_dir results \
    --metsim_json 20240313_080411_sim_fit.json --lc light_curve.csv --fit_params m_init,v_init,sigma
```

The results of all runs are saved as JSON files too, which can be opened in the GUI with `--load`.
