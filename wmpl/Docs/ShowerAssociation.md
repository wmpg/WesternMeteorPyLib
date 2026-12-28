# Associating meteors with showers

**`wmpl.Utils.ShowerAssociation`** finds the shower of a meteor from its solar longitude, geocentric radiant and
geocentric velocity. The showers come from the GMN shower table in `wmpl/share`, which was measured from the
orbits of the Global Meteor Network.

## The table

The table has one line for every shower and every 0.2 deg of solar longitude:

| Column | Meaning |
| :--- | :--- |
| `Sol` | solar longitude (deg) |
| `SCE lon`, `SCE lat` | Sun-centered ecliptic radiant (deg), the longitude is the ecliptic longitude minus the solar longitude |
| `Vg` | geocentric velocity (km/s) |
| `Disp` | largest distance of a member from the radiant (deg) |
| `IAU No`, `IAU cd` | number and code in the list of the IAU Meteor Data Center |

The begin and the end of the lines of a shower are the period in which it is detected, and the lines follow the
drift of its radiant. There is a gap where the radiant of a shower crosses the one of another shower. The Southern
Taurids have two lines at the same solar longitude, one for the annual shower and one for the resonant swarm.
Numbers above 9000 are provisional designations without a final number, e.g. `M24U1` is M2024-U1. The header of
the file lists the codes which are the same stream as another shower of the table, and the ones which the GMN data
do not confirm.

A meteor is associated with a shower if, for at least one line of the table, it is

- within 1 deg of its solar longitude,
- within the listed distance from its radiant,
- and within 10% of its geocentric velocity.

If this is the case for several lines, the one with the smallest sum of the three differences, each relative to
its limit, is used.

## Using it

One trajectory, or one radiant:

```python
import numpy as np
from wmpl.Utils.ShowerAssociation import associateShower, associateShowerTraj

shower = associateShowerTraj(traj)

# Angles in radians, the velocity in m/s, and the ecliptic longitude is not Sun-centered
shower = associateShower(np.radians(262.0), np.radians(110.1), np.radians(10.5), 33900.0)

print(shower.IAU_no, shower.IAU_code)    # 4 GEM
```

Both return `None` for a sporadic meteor. `matchShowers` takes arrays instead and returns the index of the line in
`gmn_shower_list` for every meteor, or -1. Four thousand meteors take about 0.1 s.

## Updating existing summary files

`AggregateAndPlot` associates the meteors when it writes a summary, so older files keep the showers of the table
from that time. After a change of the table, they are updated with

```bash
python -m wmpl.Trajectory.UpdateSummaryShowers SUMMARY_DIR
```

This replaces the columns with the IAU number and code in all `traj_summary*.txt` files of the folder and its
subfolders, and leaves everything else as it is. The trajectory pickles are not needed. Use `-o OUTPUT_DIR` to
write the new files into another folder first.

Stop `AggregateAndPlot` before the files of a running system are replaced. Only the daily and the monthly files
have to be updated, as it makes the yearly file and the file with all trajectories from the monthly ones.
