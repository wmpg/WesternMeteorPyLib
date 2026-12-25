# Košice fall, 28 February 2010

The fragmentation model of the Košice fall by Borovička et al. (2013) as a MetSim example. Copy the folder and open
it with the GUI, which writes its files into the folder of the trajectory:

```
python -m wmpl.MetSim.GUI 20100228_222447_trajectory.pickle --lc 20100228_222447_lc.csv --load .
```

All the data come from the paper and its supplementary Data S1. If you use them, please cite the paper:

Borovička J. et al. (2013), The Košice meteorite fall: Atmospheric trajectory, fragmentation, and orbit, Meteoritics &
Planetary Science 48, 1757-1779, [doi:10.1111/maps.12078](https://doi.org/10.1111/maps.12078).

## Files

| File | From the paper | Made for this example |
|---|---|---|
| `metsim_fragmentation.txt` | Heights, masses, erosion coefficients and grain masses of Table 5 | Masses converted to percentages of the parent mass left at each entry. The columns after the entries are results of MetSim |
| `20100228_222447_sim_fit.json` | Initial mass, density, ablation coefficient, drag and luminous efficiency (see below) | Start at 180 km, atmosphere, time step |
| `20100228_222447_lc.csv` | Times and magnitudes of the Kunžak radiometer (Data S1) | Heights, from a smooth fit of the published lengths against time |
| `20100228_222447_published_positions.csv` | Lengths and heights measured on the videos (Data S1), unchanged | |
| `20100228_222447_trajectory.pickle` | Lengths of the main body (Data S1), line of Table 4, sites of Table 1 | Directions from the sites, solution with WMPL |

## Parameters of the model

| Parameter | Value | Source |
|---|---|---|
| Initial mass | 3496 kg | Table 5 |
| Speed | 15.0 km/s at the first point of the videos (68.3 km) | Table 4. The speed at 180 km is set to give this value |
| Zenith angle | 29.3 deg at 180 km | Computed from the two points of Table 4 |
| Density of the body and the grains | 3400 kg/m^3 | Paper |
| Ablation coefficient | 0.005 s^2/km^2 | Paper |
| Drag times shape factor | 1.0, then 0.8 from 56.8 km and 0.7 from 29.3 km | Paper. The shape factor is 1.0 here, so `Gamma` has the whole product |
| Luminous efficiency | Type 4 in MetSim | Equation 1 of the paper |
| Zero magnitude power | 1500 W | Paper |
| Atmosphere | NRLMSIS 2.1 for the date and the place | Computed with WMPL. The paper used CIRA72 |
| Rotation speed of the Earth | 151 m/s | Computed with WMPL from the trajectory |
| End of the ablation | 2.5 km/s | Paper |
| Mass index of the grains | 2.0 | Paper |

## Limits

- The trajectory is not a solution of the original measurements, which are not published. The directions were computed
  from the published lengths, placed on the line of Table 4 and seen from the approximate coordinates of Table 1,
  with an elevation of 150 m taken for all the sites. It gives back the published line, so it is not an independent
  check of it, and its residuals do not show the precision of the videos.
- The model was fitted by the authors of the paper, not with MetSim. It is only repeated here.

## Comparison with the paper

| | MetSim | Paper |
|---|---|---|
| Largest fragments at the end | 6.46, 1.94 and 0.34 kg | 6.5, 2.0 and 0.34 kg (Table 5) |
| Geocentric speed | 10.31 km/s | 10.3 km/s (Table 7) |
| Semi-major axis | 2.74 AU | 2.71 AU |
| Eccentricity | 0.651 | 0.647 |
| Inclination | 1.95 deg | 2.0 deg |

The dynamic pressures are within 6% of Table 5 and the masses of the parents within 2%. The light curve is on average
0.17 mag fainter than the radiometer where the fireball is brighter than magnitude -11, with an rms of 0.34 mag.
