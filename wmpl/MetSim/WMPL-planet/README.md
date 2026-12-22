# PlanetaryMeteor_detection

**PlanetaryMeteor_detection** (`PlanetaryMeteor_detection.py`) takes one meteor fitted with MetSim on Earth and
re-simulates it in the atmosphere of another planet (Mars by default). It predicts the light curve the same meteoroid
would produce there and, optionally, whether a camera on the ground or in orbit would detect it.

Only `--json` is normally needed. The script finds the matching trajectory pickle, `planet_parameters.txt` and the
atmosphere CSV on its own.

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Files in this Folder](#files-in-this-folder)
- [Usage](#usage)
  - [Basic Command](#basic-command)
  - [Command Line Arguments](#command-line-arguments)
  - [How Input Files Are Found](#how-input-files-are-found)
  - [Trigger Mapping](#trigger-mapping)
  - [Light-Curve Integration Mode](#light-curve-integration-mode)
  - [Detection by an Observer](#detection-by-an-observer)
  - [Reprocessing a Saved Result](#reprocessing-a-saved-result)
  - [Cache and Reruns](#cache-and-reruns)
- [The Planet Parameter File](#the-planet-parameter-file)
- [The Atmosphere CSV](#the-atmosphere-csv)
- [Output Description](#output-description)
- [Known Quirks](#known-quirks)

---

## Overview

For a fitted MetSim JSON, a physical run does the following:

1. Reads `planet_parameters.txt` and the height–density CSV it names, and fits the WMPL/MetSim atmosphere polynomial
   (`dens_co`) to that table.
2. Sets the new start height so the atmospheric density matches the density at the original `h_init`, unless
   `--start-height-km` is given.
3. Loads the trajectory pickle and, from the heliocentric orbit, computes the entry speed at the target planet
   (the orbit must cross the planet's orbital radius) and the zenith angle at the new start height.
4. Moves the erosion start/change heights and every fragmentation entry to new heights, using the chosen trigger
   (`dynamic_pressure`, `energy` or `density`).
5. Runs MetSim in the new atmosphere, with the planet's radius, gravity and `P_0m`. The target run always uses the
   fitted density polynomial: any Earth density table copied from the input JSON is dropped. MetSim reads gravity
   from its module constant `G0`, so that constant is set to the planet's surface gravity for each run and restored
   afterwards.
6. Compares the original simulation with every camera light curve in the pickle to decide whether finite-FPS
   luminosity integration fits better than the raw light curve, and applies the same choice on the target planet.
7. Saves all simulation arrays and metadata to `<base>_planet_run.json` and draws the Earth-vs-planet light-curve
   figure.
8. If `--limiting-mag` is given, computes apparent magnitudes for an observer at a given altitude, samples them at the
   camera frame rate, and writes a detection figure.

The result JSON can be fed back as `--json` to change the observer, limiting magnitude, camera FPS or plot format
without running MetSim again.

---

## Requirements

* Python 3.9+ with `numpy` and `matplotlib`.
* **WMPL** with the MetSim/Dynesty API (`wmpl.Dynesty.DynestyMetSim`) in the active environment.
* `Planet_Vel.py` (in this folder) is used for Mars orbit-intercept speeds when it can be imported. If it can't, or
  the planet is not Mars, an internal generic calculation is used.

Run the script from this folder, or keep `Planet_Vel.py` on the Python path.

---

## Files in this Folder

| File | Purpose |
|------|---------|
| `PlanetaryMeteor_detection.py` | The program. |
| `planet_parameters.txt` | Mars configuration (template for other bodies). |
| `Mars_density_0_180_km__1_km.csv` | Mars density profile, 0–180 km, from the Mars Climate Database. |
| `Planet_Vel.py` | Mars 3D orbit-intercept speeds. |

---

## Usage

### Basic Command

```bash
python PlanetaryMeteor_detection.py --json 20230811_082648_sim_fit_latest.json
```

Other examples:

```bash
# Use the energy trigger instead of dynamic pressure
python PlanetaryMeteor_detection.py --json EVENT_sim_fit_latest.json --trigger energy

# Give the pickle explicitly and force finite-FPS integration
python PlanetaryMeteor_detection.py --json EVENT_sim_fit_latest.json \
    --pickle EVENT_trajectory.pickle --integration-mode integfps

# Physical run + detection test for an orbiter at 5720 km, LM 4, 15 FPS
python PlanetaryMeteor_detection.py --json EVENT_sim_fit_latest.json \
    --limiting-mag 4 --observer-altitude-km 5720 --camera-fps 15

# Reprocess a saved result with a different limiting magnitude (no MetSim rerun)
python PlanetaryMeteor_detection.py --json EVENT_sim_fit_latest_planet_run.json \
    --limiting-mag 3 --observer-altitude-km 5720 --camera-fps 15
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--json` | *required* | Fitted MetSim JSON, or a `*_planet_run.json` written by this program. |
| `--pickle` | auto | Trajectory pickle. Required for a physical run; normally found automatically. |
| `--planet-params` | auto | Planet parameter file. |
| `--trigger` | from parameter file | `dynamic_pressure`, `energy` or `density`. |
| `--start-height-km` | density match | Target start height. Clamped to the atmosphere table range. |
| `--integration-mode` | `auto` | `auto`, `integfps` or `nointegfps`. |
| `--integration-fps` | from pickle | FPS used for `integfps` when no valid FPS comes from the observations. |
| `--limiting-mag` | none | Apparent limiting magnitude. Turns on the detection calculation. |
| `--observer-altitude-km` | `0` | Observer altitude above the surface (alias: `--observer-position-km`). |
| `--camera-fps` | `10` | Frame rate used to sample apparent magnitudes. |
| `--minimum-frames` | `4` | Frames above the limit needed for the detection flag. |
| `--sampling-seed` | `0` | Seed for the random sub-frame phase of the first frame. |
| `--output-dir` | input JSON folder | Output folder. |
| `--base-name` | input JSON stem | Prefix for output files. |
| `--plot-format` | `png` | `png`, `pdf` or `both`. |
| `--force-rerun` | off | Ignore the simulation cache. |

### How Input Files Are Found

**Trajectory pickle** (physical runs only), in order:
1. `--pickle`;
2. `EVENT_trajectory.pickle` / `.pkl` or `EVENT.pickle` / `.pkl` next to the JSON, or one level up if the JSON is in
   a `fit_plots` folder. `EVENT` is the JSON name without `_sim_fit_latest`, `_sim_fit_dynesty_BestGuess`, `_sim_fit`
   or `_planet_run`;
3. a single `*EVENT*trajectory*.pickle` in those folders (several matches is an error: pass `--pickle`);
4. the only `.pickle` next to the JSON (with a warning).

**Planet parameter file**: `--planet-params`, otherwise `planet_parameters.txt` or `Mars_planet_parameters.txt` next
to the JSON, one level up from `fit_plots`, next to the script, then in the current folder.

**Atmosphere CSV**: the `atmosphere_csv` path from the parameter file, looked up relative to the parameter file, the
JSON, the script folder and the current folder.

### Trigger Mapping

The erosion start height, erosion change height and every fragmentation height are triggers. Each one is moved to the
height in the new atmosphere where a chosen physical quantity has the same value as at the original height:

* **`dynamic_pressure`** (default): matches ρv² from the original run. A `dyn_pressure` saved on a fragmentation
  entry is used when present. Fast.
* **`energy`**: matches the cumulative energy received per unit mass along the path. Slower, especially for long or
  fragmentation-rich events.
* **`density`**: matches atmospheric density only. Fast, but ignores the speed change.

On the Earth side, densities are taken the way MetSim computes them for the input JSON: from its tabulated
atmosphere when `atm_density_model` is `table`, otherwise from its `dens_co` polynomial.

For `dynamic_pressure` and `energy`, a reference run in the new atmosphere with density-mapped triggers is made first.
The highest-altitude crossing of the matched value is used. The mapping for each trigger is printed and saved in the
result JSON.

### Light-Curve Integration Mode

* **`auto`**: every usable camera in the pickle is compared, at its own FPS estimated from its time stamps, against the
  raw and the FPS-integrated original simulation. Cameras get equal weight in the combined RMSD, so a camera with many
  frames does not dominate. The mode with the lower RMSD is used on the target planet.
* **`integfps`** / **`nointegfps`**: force one or the other.

The FPS applied on the target planet is `--integration-fps` if given, otherwise the median camera FPS, otherwise the
pickle's `fps_lum`.

### Detection by an Observer

With `--limiting-mag`, the program:

* builds a local 3D track from the simulated height and path length (entry point on +X), and places the observer at
  `[radius + altitude, 0, 0]`;
* computes apparent magnitude as `m = M + 5 log10(R / 100 km)`;
* for a ground observer (altitude ≤ `ground_observer_max_altitude_km`), hides points below the horizon and applies
  extinction `transmission_zenith ^ airmass` (airmass = 1/sin(elevation), capped at `ground_max_airmass`) and the
  `ground_seeing_sensitivity_factor`. With both factors at 1.0, there is no penalty;
* samples the light curve at `--camera-fps` from a random first-frame phase (`--sampling-seed`) and counts frames
  brighter than the limit. The detection flag requires `--minimum-frames` frames;
* prints how many magnitudes the event is from the limit, so a non-detection still tells you how close it was.

The detection figure is written whenever `--limiting-mag` is given, including non-detections.

### Reprocessing a Saved Result

If `--json` is a `*_planet_run.json`, MetSim is not run again. The saved arrays are replotted and, if a limiting
magnitude is given (or was saved before), detection is recomputed. If `--observer-altitude-km` or `--limiting-mag` is
left out, the values saved in the previous detection are reused.

### Cache and Reruns

Intermediate MetSim runs (original atmosphere, density reference, final run, trigger mapping) are stored in
`<base>_planet_run_cache.pkl`. The cache is used only if the input JSON, atmosphere CSV, parameter file, pickle, trigger
and start height are unchanged. `--force-rerun` ignores it.

---

## The Planet Parameter File

A plain `key = value` file; `#` starts a comment. To model another body, copy it next to the event JSON and edit it.

| Key | Meaning |
|-----|---------|
| `planet_name` | Name; `Mars` enables `Planet_Vel.py`. **Required.** |
| `radius_km` | Planet radius. **Required.** |
| `mu_m3_s2` | Gravitational parameter GM. **Required.** |
| `surface_gravity_m_s2` | Gravity used by MetSim. **Required.** |
| `orbit_radius_au` | Circular orbit radius of the planet. **Required.** |
| `orbit_crossing_tolerance_au` | Tolerance for the orbit-crossing check. |
| `atmosphere_csv` | Height–density table. **Required.** |
| `atmosphere_polynomial_degree` | Degree of the density polynomial fit (default 6). |
| `h_kill_km` | Height at which the simulation stops. |
| `meteor_zero_magnitude_power_W` | `P_0m` on the target planet. |
| `simulation_dt_s` | MetSim time step. |
| `v_kill_kms` | Stop speed; `auto` = min(original, v_init − 10 km/s), at least 2.5 km/s. |
| `entry_speed_kms` | `auto` = from the pickle's orbit, or a number to override. |
| `zenith_angle_deg` | `auto` = from the pickle, or a number to override. |
| `entry_speed_selection` | With two intersections: `mean`, `min`, `max`, `outbound` or `inbound`. |
| `default_trigger` | `dynamic_pressure`, `energy` or `density`. |
| `ground_atmospheric_transmission_zenith` | Zenith transmission for ground observers (1 = none). |
| `ground_seeing_sensitivity_factor` | Extra sensitivity factor (1 = none). |
| `ground_max_airmass` | Airmass cap near the horizon. |
| `ground_observer_max_altitude_km` | Observers below this altitude count as ground observers. |

Unknown keys are kept in the output JSON but otherwise ignored.

---

## The Atmosphere CSV

Height and density are the two main numeric columns. Column names containing `alt`/`height` and `rho`/`dens` are
preferred; extra columns (such as the source URL in the Mars file) are ignored. Height is in km and density in kg/m³.

The Mars table was taken from the [Mars Climate Database](http://www-mars.lmd.jussieu.fr/mcd_python/) at latitude 0°,
longitude 0°, Ls = 160.3°.

---

## Output Description

All files go to the output folder, prefixed with `<base>` (the input JSON name unless `--base-name` is given).

| File | Content |
|------|---------|
| `<base>_planet_run.json` | Full result: configuration, planet parameters, file hashes, start-height and kinematics choices, trigger mapping, integration diagnostic, observed camera light curves, all arrays of the target run, and detection results. Can be used as `--json` again. |
| `<base>_Lightcurve_Earth_vs_Mars.png` | Absolute magnitude vs height: observed cameras, Earth fit and the target-planet simulation coloured by speed. |
| `<base>_observer_visible_frames.png` | Apparent magnitude of the sampled frames, the limiting magnitude and the frames above it. Only with `--limiting-mag`. |
| `<base>_planet_run_cache.pkl` | Simulation cache for reruns. |

At the end, a summary is printed with the peak absolute magnitude and height, initial speed, integration mode and
RMSDs, and the number of visible frames.

---

## Known Quirks

* **Polynomial vs table**: the start height and density-mapped triggers are matched on the CSV table, but MetSim
  runs on the degree-6 polynomial fitted to it. For the Mars table the two differ by up to about 20% (for example
  2.5e-6 vs 3.0e-6 kg/m³ at 80 km). Raise `atmosphere_polynomial_degree` if this matters.
* The local 3D track used for detection is reconstructed from height, path length and zenith angle, not from the real
  trajectory geometry. The observer is always directly above the entry point.
