

## Cloning

Because this repository contains submodules, you will have to clone it by running:

```
git clone --recursive https://github.com/wmpg/WesternMeteorPyLib.git
```

Running a normal git clone **will not work.**



## Features

A library of common functions used for meteor physics, developed by the [Western Meteor Physics Group](http://meteor.uwo.ca/).

List of features:

 * I/O functions for common formats of meteor data
 * Trajectory estimation methods
   * Gural at al. (2012) Multi-parameter fit method with PSO
   * Monte Carlo method
 * Orbit computation
 * Meteor shower/trajectory simulaton
 * Obtaining atmosphere densities using the NRL MSIS models (NRLMSISE-00 and NRLMSIS 2.x, through `pymsis`)
 * D criteria functions
 * Parent body search
 * Coordinate system transforms
 * Solar longitude calculation (forward and inverse)
 * Orbit visualizations
 * Python 2 and 3 compatible



## Documentation

Individual functions are documented in their docstrings, and every module can be run directly, so
```python -m wmpl.<Package>.<Module> --help``` is usually the quickest answer. Task-oriented manuals for
the larger tools live in [wmpl/Docs](wmpl/Docs):

 * [Solving a trajectory](wmpl/Docs/Trajectory.md) - turning multi-station observations into a trajectory pickle, which is the input to the other tools
 * [Drag fit of the motion along a trajectory](wmpl/Docs/DragFit.md) - the drag model of the motion along a solved trajectory, sampling it by height or time for dark flight, and interpreting the ballistic coefficient
 * [Correlating RMS data](wmpl/Docs/Correlator.md) - finding and solving the trajectories in a whole archive of RMS observations, and keeping it up to date
 * [Distributed processing of RMS data](wmpl/Docs/CorrelatorDistributed.md) - spreading the work of the correlator over a parent and several child computers
 * [REBOUND orbital integration](wmpl/Docs/REBOUND.md) - integrating a meteoroid orbit back or forward in time, close encounters and impacts, Monte Carlo clones, radiation forces and chaos indicators
 * [DynestyMetSim](wmpl/Dynesty/README.md) - nested-sampling fits of the erosion ablation model to a meteor light curve and dynamics
 * [MetSim GUI](wmpl/Docs/MetSimGUI.md) - fitting the light curve and dynamics of a meteor by hand with the erosion ablation model
 * [Orbit dissimilarity criteria](wmpl/Docs/OrbitSimilarity.md) - measuring how similar two orbits are, which criterion to pick, and why their thresholds are not interchangeable
 * [Classifying a single orbit](wmpl/Docs/OrbitClassification.md) - the Tisserand parameter, the cometary tests, and the Tancredi scheme for asteroids in cometary orbits
 * [Simulating a meteor on another planet](wmpl/Docs/MetSim.md#simulating-a-meteor-on-another-planet) - how a meteor fitted on the Earth with MetSim would look on Mars
 * [Entry speed at another planet](wmpl/Docs/PlanetEncounter.md) - how fast a meteoroid on a known orbit would enter the atmosphere of Venus, the Earth or Mars
 * [Choosing a D-criterion threshold](wmpl/Docs/DThresholds.md) - the other half of a stream search, and why the traditional threshold is too permissive to use



## Installation

The two sections below describe how to install the library on both Linux and Windows.

### Linux

These are installation instructions for Linux, assuming you have [Anaconda](https://www.anaconda.com/distribution/) installed. You might want to install this in a separate [virtual environment](https://conda.io/docs/user-guide/tasks/manage-environments.html) in Anaconda. I recommend creating a separate environment called ```wmpl``` for this code:

```
conda create -y --name wmpl python=3.11
```

Every time you run the code, you **will have to activate the environment by typing:**

```
conda activate wmpl
```

on some systems this may not work, so you will have to write ```source activate wmpl``` instead.

We will now install all needed libraries. With the environment activated as described above, run this in the terminal:

```
conda install -y -c conda-forge "numpy<2.0" scipy matplotlib cython pytz pyqt pandas
conda install -y -c conda-forge jplephem ephem
conda install -y -c conda-forge watchdog h5py
conda install -y -c conda-forge numba
conda install -y -c conda-forge basemap basemap-data-hires
conda install -y -c conda-forge cartopy paramiko
```

The atmosphere mass density is computed with the MSIS models through `pymsis`, which is only
available on PyPI (it replaces the bundled `PythonNRLMSISE00` submodule, which is no longer used):

```
pip install "pymsis>=0.13"
```

Optionally, if you want to use the REBOUND orbital integrator, install:

```
conda install -y -c conda-forge astropy
conda install -y -c conda-forge rebound
pip install --no-build-isolation reboundx
```

`reboundx` has no prebuilt wheels, so `pip` always compiles it. `--no-build-isolation` makes it
compile against the `rebound` you just installed (it needs `setuptools`; run
`pip install setuptools` if it is missing). Without it, `pip` compiles against the newest
`rebound` on PyPI instead. The same mismatch happens if `rebound` is upgraded after `reboundx` was
compiled. `reboundx` then fails to import, or fails to attach to the simulation (with
`rebound` 4.3.0 this shows up as
`Need to attach reboundx.Extras instance to simulation before setting params`).
To repair it, recompile `reboundx` against the installed `rebound`:

```
pip install --force-reinstall --no-deps --no-build-isolation --no-binary reboundx reboundx
```

This installs the latest `reboundx`, which needs `rebound` 5 or newer, so update `rebound` first
with the tool you installed it with. To keep an older `rebound`, pin the `reboundx` released with
it instead (e.g. `reboundx==4.3.0` for `rebound==4.3.0`); a newer `reboundx` does not compile
against an older `rebound`. The code works with both REBOUND 4 and 5.

Both are also listed in `requirements.txt`, deliberately without version pins: `pip` resolves the
build dependency and the runtime dependency to the same newest `rebound`, which is the one case
where the default build isolation produces a working `reboundx`. Pinning `rebound` there does not
work, because `reboundx` still builds against the newest one.

**Platform note:** this works on **Linux and macOS**. It does **not** work on native
Windows: `reboundx` has no Windows wheel and no conda-forge build, so `pip` compiles it
from source with MSVC, which fails (`gr_full.c: error C2057: expected constant expression`)
because `reboundx` uses C99 variable-length arrays that MSVC does not support. On Windows,
use the **Windows Subsystem for Linux (WSL2)** — install an Ubuntu distribution, set up the
`wmpl` conda environment inside it, and run the above there; `reboundx` then builds cleanly
with `gcc`. Installing only `rebound` is not enough — `reboundx` must import too. Verify with:

```
python -c "import rebound, reboundx; s = rebound.Simulation(); reboundx.Extras(s); print('ok' if s.extras else 'reboundx not attached: reinstall it as described above')"
```


Next, navigate to a folder where you will be keeping the code, e.g. ```~/source/```. Create this folder if it doesn't exist.


Then clone this repository:

```
git clone --recursive https://github.com/wmpg/WesternMeteorPyLib.git
```

After cloning/downloading this library, navigate into it with a terminal and run:

```
python setup.py install
```

this step might take a while because it will download the DE430 ephemerids.

Note that every time after closing the terminal or Anaconda prompt window, you will have to activate the ```wmpl``` environment by:
```
conda activate wmpl
```

If you experience any issues, please see the "Troubleshooting" section below.



### Windows

The installation might differ on Windows. I recommend installing Anaconda, which should install most of the packages you will need. Contact me for more details about Windows installation if you are stuck.


1) Install [Anaconda Python 3.*](https://www.anaconda.com/download/), IMPORTANT: during the installation, make sure to select the following:

	a) Check the checkbox which tells you to add anaconda path to system path: "Add Anaconda to my PATH envorinment variable."

	b) Install only for "me" (single user)


2) Open the Anaconda powershell and run:
	```
	conda update anaconda
	conda create -y --name wmpl python=3.11
	conda activate wmpl
	conda install -y -c conda-forge numpy scipy matplotlib cython pytz pyqt'<6.0' pandas
	conda install -y -c conda-forge jplephem ephem
	conda install -y -c conda-forge watchdog h5py
	conda install -y -c conda-forge numba
	conda install -y -c conda-forge basemap basemap-data-hires
 	conda install -y -c conda-forge cartopy paramiko
	conda install -y -c astropy astropy
	pip install "pymsis>=0.13"
	```

3) Download and install git: [https://git-scm.com/downloads](https://git-scm.com/downloads)


4) Open git bash, navigate to where you want to pull the code and run:
	```
	git clone --recursive https://github.com/wmpg/WesternMeteorPyLib.git
	```
	


5) From the Anaconda powershell prompt navigate to the the cloned WesternMeteorPyLib directory and inside run:
	```
	python setup.py install
	```

Note that every time after closing the terminal or Anaconda prompt window, you will have to activate the ```wmpl``` environment by:
```
conda activate wmpl
```

If you experience any issues, please see the "Troubleshooting" section below.


#### Troubleshooting

If you are getting the following error on Windows: ```Unable to find vcvarsall.bat```, that means you need to install [Visual C++ Build Tools 2015](http://go.microsoft.com/fwlink/?LinkId=691126) or 2022. 

If you are getting this error: ```ModuleNotFoundError: No module named 'wmpl.PythonNRLMSISE00.nrlmsise_00_header'```, it means that you haven't cloned the repository as per instructions. Please read this README file more carefully (hint: the answer is at the top of the file). The library itself no longer uses that submodule - the atmosphere densities come from `pymsis` - but the atmosphere regression test still compares against it.

##### ```KeyError: 'PROJ_LIB'```
The basemap conda package is terribly broken and no one seems to care to fix it, so we have to do a little bit of "hacking". 

First, find where your anaconda is installed. Under Windows, it is probably in ```C:\Users\<YOUR_USERNAME>\AppData\Local\Continuum\anaconda3\``` or ```C:\Users\<YOUR_USERNAME>\Anaconda3\```, where you should replace <YOUR_USERNAME> with your username (duh!). From now on I will refer to this path as ```<ANACONDA_DIR>```. 

In this folder, look in the ```pkgs``` folder. You should find a folder named something like ```proj-9.5.1-h4f671f6_0```. The exact details vary and you may have more than one version installed. Make a note of the name of the newest one. I will refer to this as ```<PROJDIR>```

Now, create a new Environment Variable. Note the differences between Windows and Linux.

Windows: ```<ANACONDA_DIR>\pkgs\<PROJDIR>\Library\share\proj\```
Linux:   ```<ANACONDA_DIR>/pkgs/<PROJDIR>/share/proj/```

For example on my Windows PC, the location is 
```C:\Users\Mark\miniconda3\pkgs\proj-9.5.1-h4f671f6_0\Library\share\proj\```
and on my Linux server it is 
```$HOME/miniconda3/pkgs/proj-9.3.1-he5811b7_0/share/proj```

Restart any terminal, CMD or Powershell windows, and you should find that the error has been resolved.  If not, try one of the other versions of proj that's probably in your pkgs folder. 

##### Missing epsg file
If you get this error:

```FileNotFoundError: [Errno 2] No such file or directory: '<ANACONDA_DIR>/envs/wmpl/Library/share\\epsg'```

then you have to manually download the ```epsg``` file ([LINK](https://raw.githubusercontent.com/matplotlib/basemap/master/lib/mpl_toolkits/basemap/data/epsg), choose "Save as...", remove the ".txt" extension if necessary) into the ```<ANACONDA_DIR>/envs/wmpl/Library/share``` directory. Please don't hesitate to contact us if you have trouble getting this to work, as we share the same frustrations with the ```basemap``` library and the lack of any real alternative.


#### ```ImportError: cannot import name 'dedent' from 'matplotlib.cbook'``` error

In the recent matplotlib versions, the maintainers really dropped the ball and started shipping buggy versions. Fortunately, we can revert to an old matplotlib version to fix this:

```
conda install -c conda-forge matplotlib=3.1.2
conda upgrade matplotlib
```

If it's still not working, try this:
```
conda install -c conda-forge matplotlib=2.2.4
```

#### ```ImportError: No module named PyQt5.QtWidgets``` error

Run:
```
pip install PyQt5
```

PyQt5 is only needed by the GUIs (also the one of MetSim), the Dynesty fits and `wmpl.Utils.DynamicMassFit`. The
trajectory solver and the correlator work without it, e.g. on a server or in a container where it cannot be
installed.

### Manually downloading data files

JPL DE430 ephemerids are not a part of the library, but they **will** be downloaded automatically on install. The file can be downloaded separately and put into the **`shared`** directory:

 * [JPL DE430 ephemerids](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de430.bsp)


If you want to use the most recent lists of comets and asteroids, download these as well, or run the ```UpdateOrbitFiles.py``` script:

 * [JPL comets elements](https://ssd.jpl.nasa.gov/dat/ELEMENTS.COMET)
 * [MPC Amors](http://cgi.minorplanetcenter.net/cgi-bin/textversion.cgi?f=lists/Amors.html)
 * [MPC Apollos](http://cgi.minorplanetcenter.net/cgi-bin/textversion.cgi?f=lists/Apollos.html)
 * [MPC Atens](http://cgi.minorplanetcenter.net/cgi-bin/textversion.cgi?f=lists/Atens.html)

The list of meteorites with photographic orbits (```wmpl/share/Meteorites_with_Orbits.csv```) is not part of that update, as it holds manual corrections. To check it against [meteoriteorbits.info](https://www.meteoriteorbits.info/), run ```python UpdateOrbitFiles.py --meteorites```: all the new meteorites are added, and for the ones already in the file it shows how each differs from the list and asks whether to update it (default no). The existing file is also kept if the page cannot be read completely.


## Usage

Module interfaces are not 100% complete yet, but individual functions are well documented. To run individual modules, e.g. to demonstrate how the trajectory solver works, run:

```
python -m wmpl.Trajectory.Trajectory
```

Some modules take command line arguments. E.g. to integrate a solved trajectory 100 years back through the solar system, run:

```
python -m wmpl.Rebound.REBOUND /path/to/trajectory.pickle --days 36525 --outputs 5000
```

See [wmpl/Docs](wmpl/Docs) for the manuals covering these in full.

Alternatively, you can use functions from the library in other scripts. E.g. if you want to run a particular function from the library, you can create a new .py file and do:

```
import datetime
import math

# Import modules from WMPL
import wmpl.Utils.TrajConversions as trajconv
import wmpl.Utils.SolarLongitude as sollon

# Compute the Julian date of the current time
jd_now = trajconv.datetime2JD(datetime.datetime.now(datetime.timezone.utc))

# Get the solar longitude of the current time (in radians)
lasun = sollon.jd2SolLonJPL(jd_now)

print(math.degrees(lasun), ' deg')
```

Every module is imported when it is first used, so `import wmpl` is quick, and a missing package only affects the
modules which need it.


## Contributing

New code has to follow the [WMPL coding standard](CODING_STANDARD.md), so that it reads like the code around it.
Pull requests that do not follow it will be asked to change before they are merged.


## Citations

For academic use, please cite the paper:
>[Vida, D., Gural, P. S., Brown, P. G., Campbell-Brown, M., & Wiegert, P. (2019). Estimating trajectories of meteors: an observational Monte Carlo approach–I. Theory. Monthly Notices of the Royal Astronomical Society, 491(2), 2688-2705.](https://academic.oup.com/mnras/article-abstract/491/2/2688/5626361)
