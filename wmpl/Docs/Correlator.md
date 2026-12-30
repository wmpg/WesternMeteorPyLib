# Correlating RMS data into trajectories

`wmpl.Trajectory.CorrelateRMS` goes through an archive of RMS station data, finds the observations of
the same meteor from different stations, and solves them into trajectories and orbits. It remembers
what it has already done, so it can be left running on a live archive and only the new data is
processed in each pass. It is the bulk counterpart of [solving a single event](Trajectory.md).

This page describes how the correlator works and how to run it on one server. The work can also be
spread over several computers, with one parent and any number of child nodes; that is described in
[distributed processing](CorrelatorDistributed.md), which assumes you have read this page first.

If you are upgrading from a WMPL version from before December 2026, which kept the processed
trajectories in `processed_trajectories.json`, see
[PR #61](https://github.com/wmpg/WesternMeteorPyLib/pull/61) for how to convert the database.

## Table of Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Operation modes](#operation-modes)
- [Input data](#input-data)
- [Output](#output)
- [Objects bound to the Earth](#objects-bound-to-the-earth)
- [The databases](#the-databases)
- [Setting up a server](#setting-up-a-server)
- [What to expect](#what-to-expect)
- [Monitoring](#monitoring)
- [Stopping and restarting](#stopping-and-restarting)
- [Command line reference](#command-line-reference)
- [Inspecting the databases with CorrelateDB](#inspecting-the-databases-with-correlatedb)
- [The history of the trajectory IDs](#the-history-of-the-trajectory-ids)
- [Troubleshooting](#troubleshooting)

---

## Quick start

To solve everything in a data directory once, with every stage in one process, run:

``` bash
python -m wmpl.Trajectory.CorrelateRMS /path/to/rms_data
```

To keep an archive up to date, run it continuously over the last few days of data. This runs a pass
every 60 minutes over the last 5 days:

``` bash
python -m wmpl.Trajectory.CorrelateRMS /path/to/rms_data --auto 5 --autofreq 60
```

The databases are kept in the data directory unless `--dbdir` is given. They must be on a local disk
(see [The databases](#the-databases)), so if the data is on a network disk, always give `--dbdir`.
For a busy archive, use the two-process setup described in [Setting up a server](#setting-up-a-server).

## How it works

### The three stages

Solving a meteor is done in three stages:

1. The candidate stage. The observations of all stations are read and the ones which could be the same
   meteor are grouped. Two observations are paired if they are no more than `--maxtoffset` seconds
   apart, the stations are between 5 km and `--maxstationdist` apart and in the same region (North
   America, South America, Europe, Australia or New Zealand; stations elsewhere can pair with any
   station), and the intersection of the two planes of the lines of sight gives a plausible meteor:
   it begins between 50 and 150 km and ends between 20 and 130 km, below where it began, the
   average velocities measured by the two stations differ by no more than `--maxveldiff` percent, and
   their mean is between 3 and 75 km/s. A group of paired observations is a candidate. Two
   candidates are compared by the mean times of their reference observations (the last observation
   of each candidate). If these are within `--maxtoffset` seconds and the candidates share two or more
   observations, they are merged; if they share only one observation, they are merged only if their
   radiants are within 15 deg of each other.
2. The simple stage. Each candidate is solved with the trajectory solver without the Monte Carlo
   uncertainty estimation. Stations with large fit errors are rejected (`--minerr`, `--maxerr`) and
   the solution is redone. Solutions with a convergence angle below 3 deg between the stations are
   not kept. A successful solution is saved in `trajectories/` and its observations are marked as
   paired, so they are not used again. With `--geocentric`, a solution slower than the escape velocity,
   an object bound to the Earth, is not saved there but queued for the geocentric pipeline (see
   [Objects bound to the Earth](#objects-bound-to-the-earth)).
3. The Monte Carlo stage. Each simple solution is solved again with the full Monte Carlo procedure, which
   gives the uncertainties. This is by far the most expensive stage.

The stages can run in one process, or each in its own process, possibly on different computers. The
stages hand the work to each other through files: candidates are written to `candidates/` and simple
solutions waiting for the Monte Carlo stage to `phase1/`. The `--mcmode` option selects which stages
a process runs (see [Operation modes](#operation-modes)).

### Passes and time bins

The correlator works in passes. Without `--auto` it makes one pass and stops. With `--auto N` it
makes a pass over the last `N` days, waits until `--autofreq` minutes have passed since the start of
the pass, and starts the next one. If a pass took longer than the lookback window, the next pass
starts two days before the beginning of the previous one, so no data is skipped.

Within a pass, the time range is split into bins of one day (six hours when only candidates are
produced). The bins are processed in order, oldest first. Each bin is loaded with a margin on both
sides, so meteors at the edges of a bin are paired with observations from the next bin.

A pass of a process which finds candidates does the following:

1. It lists the station folders and their night folders in the time range, and selects the night
   folders which have the needed files.
2. For each bin, it checks that the trajectories in the database still exist on disk and adds any
   trajectory folder which is on disk but not in the database (see [Disk checks](#disk-checks)).
3. It loads the unpaired observations of the bin, either from the night folders or from the ingest
   cache (see [The ingest cache](#the-ingest-cache)).
4. It checks whether any of the new observations belong to trajectories which are already solved
   (step 1b in the log). Such a trajectory is rebuilt with the new observations, and if the new
   solution fails the old one is kept. A failed attempt is recorded, so it is not tried again with the
   same observations.
5. It pairs the remaining observations into new candidates (step 2) and merges candidates which
   share observations (step 3).
6. It solves the candidates (step 7), or writes them to `candidates/` if this process only finds
   candidates.

A process which only solves candidates or only runs the Monte Carlo stage loads the waiting files
from `candidates/` or `phase1/` and solves them, in `--auto` mode at most `--maxtrajs` per pass.

### Publishing the solutions

Several processes can write to the same output tree and databases at the same time: for example one
process which finds and solves candidates and one which runs the Monte Carlo stage, or a parent
which imports the results of its child nodes. To keep them from getting in each other's way, every
change which must stay consistent between the files on disk and the databases (saving a solution,
replacing an old trajectory with a rebuilt one, importing results from a child) is done while
holding a lock, the file `.import.lock` in `--dbdir`. Only one process holds it at a time, and the
others wait.

Before such a change begins, it is written down in a journal, the table `publish_journal` in
`trajectories.db`. The files of a new solution are first written to a hidden folder next to the other
solutions of the same day, e.g. `trajectories/2026/202612/20261213/.publishing_3f2a9c1e`. Once they are
complete, the old solution is removed, the folder is moved into its place, and the databases and the Monte
Carlo queue are updated. The entry is removed from the journal at the end. If the process is killed in
between, the change is finished or undone later, see [After a crash](#after-a-crash).

The reports of the trajectories do not read these hidden folders. If your own scripts read or copy
`trajectories/`, let them skip the folders whose names begin with a dot, otherwise they can find a meteor
twice.

A trajectory which is being solved by one process is claimed in the database, so another process
does not rebuild it at the same time. New observations of a trajectory which is in the Monte Carlo
stage are held back and added in a later pass, once the Monte Carlo solution is saved.

### Parallel solving

The simple solutions can be fitted in parallel. With `--solvecores N`, the candidates are fitted by
`N` worker processes, while the main process still pairs the observations and saves the solutions
one after another, in the same order as with one process. The results are the same as with
`--solvecores 1`. This is only used in processes which run the candidate or simple stage without
the Monte Carlo stage. The Monte Carlo stage is parallelised separately, each trajectory over
`--cpucores` cores.

### The ingest cache

Reading the FTPdetectinfo files and the recalibrated plate solutions of thousands of night folders
in every pass is slow when the data is on a network disk. With `--ingestcache`, the observations
read from each night folder are kept in `ingest.db` in `--dbdir`. A night folder is read from the
data disk again only when the name, size or modification time of its FTPdetectinfo file or of its
`platepars_all_recalibrated.json` changes. A folder which could not be read is tried again in the
next pass. Nights older than the lookback window (at least 21 days) are removed from the cache.

The cache only changes how fast the data is read, not the results. It can be deleted at any time
when the correlator is stopped; it is then rebuilt in the next pass.

### Disk checks

The database of trajectories is kept in step with the `trajectories/` folder: a trajectory deleted
from disk is removed from the database, and a trajectory folder which is on disk but not in the
database (e.g. copied in by hand) is added. Listing the trajectory folders of a day on a slow disk
takes time, so each day is checked fully the first time it is seen and again every 7 days, and with
a quicker listing of the day folder once a day in between. When the correlator itself writes or
removes a trajectory, it updates the database at the same time, so the checks only catch changes
made from outside.

## Operation modes

`--mcmode` is a bitmask. The three stages are switched on by adding their values:

| Value | What the process does | Reads | Writes |
| :--- | :--- | :--- | :--- |
| `4` | Finds candidates | The station folders | `candidates/` |
| `1` | Computes the simple solutions of the candidates | `candidates/` | `trajectories/`, `phase1/` |
| `2` | Computes the Monte Carlo solutions | `phase1/` | `trajectories/` |

The combinations which can be used are:

| Value | Stages | Use |
| :--- | :--- | :--- |
| `0` or `7` | All three | One-off analyses and small archives. `0` is the default and means `7`. |
| `5` | Candidates and simple solutions | The usual production setup, together with a `2` process |
| `3` | Simple and Monte Carlo solutions | Candidates are produced by a separate `4` process |
| `4`, `1`, `2` | One stage each | Three separate processes, or child nodes |

In the combined modes the work is handed over in memory, not through files. A `5` process does not
write its candidates to `candidates/`; it solves them right away and writes only the simple solutions
to `phase1/`, where a `2` process picks them up. A `1` process on its own solves only what a `4`
process wrote to `candidates/`.

Only the values 0, 1, 2, 3, 4, 5 and 7 are supported. Other values (e.g. 6) are not changed to a full
run: the stages whose bits are set are run, which may not make sense, and the log file gets no
suffix. Do not use them.

## Input data

The data directory holds one folder per station, each holding one folder per night, as written by
RMS:

``` bash
rms_data/
|-- XX0001/
|   `-- XX0001_20260712_210544_527636/
|       |-- FTPdetectinfo_XX0001_20260712_210544_527636.txt
|       `-- platepars_all_recalibrated.json
`-- XX0002/
    `-- XX0002_20260712_211431_942892/
        |-- FTPdetectinfo_XX0002_20260712_211431_942892.txt
        `-- platepars_all_recalibrated.json
```

A night folder is used only if it has both the FTPdetectinfo file and the recalibrated plate
solutions. The folders are listed again in every pass, so new stations and nights can be added while
the correlator is running. The night is taken from the folder name, which is how the folders in the
lookback window are found without opening them.

## Output

Everything is written to `--outdir`, which is the data directory by default:

``` bash
trajectories/
`-- 2026/
    `-- 202607/
        `-- 20260712/
            `-- 20260712_221506.294_UK/
                |-- 20260712_221506_trajectory.pickle
                |-- 20260712_221506_report.txt
                `-- ... plots
candidates/
`-- processed/
phase1/
`-- processed/
geocentric/
`-- queue/
```

Each trajectory is saved in its own folder, named after its reference time to the millisecond and
the sorted two-letter country codes of its stations, e.g. `20260712_221506.294_UK` or
`20260712_221506.294_BE_FR`. When the Monte Carlo solution is computed, it replaces the simple one.
It is usually saved in the same folder, but if the Monte Carlo run shifts the reference time, the
folder gets the new name and the database is updated to point to it.

`candidates/` and `phase1/` hold the work waiting for the next stage. Once a file is used, it is
moved to `processed/`, where it is kept for a while so the work can be recovered after a crash.
Processed files are kept for the lookback window plus one day (21 days without `--auto` or
`--timerange`), the processed `phase1/` files for twice as long. Each process removes the old files
at most once a day.

The log is written to `--logdir` (by default `--outdir`), in a file named
`correlate_rms_<YYYYmmdd_HHMMSS>.log` after the start time. It is rotated at midnight and the last
seven days are kept. When several processes share a log folder, use `--addlogsuffix`, which appends
the stage to the file name:

| `--mcmode` | Log file suffix |
| :--- | :--- |
| `4` | `_cands` |
| `1` | `_simple` |
| `2` | `_mcphase` |
| `5` | `_candsimple` |
| `3` | `_simplemc` |
| `0` or `7` | `_full` |

## Final trajectory heights, speed and station separation

The correlator checks the heights above mean sea level and the average speed of each simple and Monte Carlo
solution before saving it or sending it to the geocentric pipeline. The begin height must be 50-200 km, the
end height 10-200 km and the average speed 3-75 km/s, including the endpoints. A meteor bound to the Sun can
reach 73.6 km/s in early January, when the Earth is the fastest, and the rest is a margin for the measurement
errors. At least two stations used in the final fit must be 5 km or more apart. Nearby cameras may still
contribute when another retained station provides that separation. If adding observations puts a solution
outside the limits, the previous solution stays in place. If a Monte Carlo result fails the check in mode 2,
the simple solution stays in place.

## Objects bound to the Earth

Re-entering satellites, rocket bodies and debris, and possibly natural objects captured by the Earth,
enter the atmosphere slower than the escape velocity. They have no heliocentric orbit, so they cannot be
published with the meteors, and the straight line of the trajectory solver is often the wrong model for
them. With `--geocentric`, they are solved by a separate geocentric pipeline instead (see
[GeocentricTrajectory.md](GeocentricTrajectory.md#the-geocentric-pipeline)). Without it, the correlator
handles them as it always has: the simple solution is saved in `trajectories/`, and the Monte Carlo stage
rejects it with `The orbit could not be computed!`. Only the GMN main server runs with `--geocentric`.

A simple solution whose speed before the atmosphere (`v_inf`) is below the escape velocity at its
reference point, and whose average speed is in the accepted range of 3-75 km/s, is not saved in
`trajectories/` and not handed to the Monte Carlo stage. The solution is saved into the queue of the
geocentric pipeline instead, as `geocentric/queue/<traj_id>_trajectory.pickle` under `--outdir`, and its
observations are marked as paired, as they belong to this object. It is not in the trajectories
database and never reaches the summaries. The Monte Carlo stage does the same with an object bound to
the Earth which reaches it, e.g. a simple solution queued before the routing was switched on, or one
whose Monte Carlo solution comes out below the escape velocity: it is queued, its folder is removed from
`trajectories/` and its row in the database is marked as removed. The log has the lines

```
Bound to the Earth (v_inf = 8.67 km/s), solved by the geocentric pipeline
queued 20261129192924_4cj29 for the geocentric pipeline: /data/rms_data/geocentric/queue/20261129192924_4cj29_trajectory.pickle
```

Both the `5` and the `2` process must be given `--geocentric`, and the same `--geocentricdir` if it is
not the default `geocentric/` under `--outdir`.

The queue is solved by a separate job, `wmpl.Trajectory.GeocentricCorrelate`, which only runs on the
main server; see [The geocentric job](#the-geocentric-job). On a network with
[child nodes](CorrelatorDistributed.md), a child never routes: it sends its simple solutions back as
usual, and the Monte Carlo stage of the parent routes the bound ones.

### Long passes

The normal pairing takes two observations whose mean times are within `--maxtoffset` (10 s), and whose
fields of view overlap. A re-entry is seen for a minute or two over 500-1,000 km of track, and the stations
which see different parts of it meet neither condition. So with `--geocentric`, a process which finds and
solves the candidates (`--mcmode 5` or `7`) runs a second pairing after it has paired and solved a bin,
step 8 in the log (`PAIRING LONG PASSES FOR THE GEOCENTRIC PIPELINE`), on the observations which are still
unpaired:

- An observation takes part if it lasts at least 4 s, or at least 2 s at an angular velocity of at most
  3 deg/s. Of the 14,433 observations of three nights of GMN data, 99% last less than 1.8 s, 20 last 4 s or
  more and 41 last 2 s or more at up to 3 deg/s. A re-entry at 7-8 km/s is seen for tens of seconds, and the
  RMS detector keeps nothing slower than 2 deg/s, which a re-entry is within about 215 km.
- Two of them are paired if their time spans overlap or are at most 120 s apart, the stations are at most
  `--maxstationdist` apart, and the quick solution passes the usual checks of the heights and the
  velocities. The fields of view need not overlap, and the heights need not decrease along the straight
  line, which over a long shallow pass rises above the curved path at its ends. The 120 s cover two
  stations which see the two ends of a 150 s pass, as each sees about 55 s of a pass at 7.5 km/s within the
  range of its detector. The observations of each bin are loaded within 300 s of it instead of 60 s, so a pass
  across the edge of a bin is complete; the normal pairing still takes only those within 60 s.
- The paired observations are grouped, one per station (the longest), and the group is solved. It is kept
  only if the solution is bound to the Earth, and then queued as above, with only the observations the
  solution uses marked paired. Otherwise nothing is saved, the observations stay unpaired, and the group is
  noted in `geocentric/long_pass_tried.json`, so it is not solved again until another observation joins it
  (the notes are kept for 30 days).
- Before that, the observations of other stations close in time to an object already in the geocentric
  pipeline (in the queue or solved) are checked against it, as in step 1b: long or slow ones within 120 s of
  it, the others within `--maxtoffset`. They are added if the object, solved again with them, is still bound
  and uses them. The object is then queued again under its own ID, so a station which uploads late is not
  lost.

So the meteors and their trajectories cannot change: the second pairing only takes the observations which
the normal one left, and only keeps what goes to the geocentric pipeline. The second pairing does not run on
a child node, nor in a process which only finds the candidates (`--mcmode 4`).

## The databases

The correlator keeps its state in SQLite databases in `--dbdir`:

| Database | What it holds |
| :--- | :--- |
| `observations.db` | The observations which are paired into a trajectory (`paired_obs`) |
| `trajectories.db` | Every trajectory with its observations and the path of its folder (`trajectories`), the trajectories which failed to solve (`failed_trajectories`), the observations which failed to extend an existing trajectory (`rejected_obs`), when each day of `trajectories/` was last checked (`disk_sync`), and the changes which are being made now (`publish_journal`) |
| `candidates.db` | The candidates written to `candidates/` and whether they were solved |
| `ingest.db` | The observations read from the night folders, only with `--ingestcache` |
| `trajectory_ids.db` | All trajectory IDs and which ID replaced which, only if it is [filled separately](#the-history-of-the-trajectory-ids). With `--trialids`, also the [permanent IDs on trial](#the-trial-of-the-permanent-ids) |

The databases are split because SQLite allows only one writer at a time, so the stages block each
other less. They use write-ahead logging, which does not work on network file systems such as NFS
or SMB. **Keep `--dbdir` on a local disk**, even if the data directory is on a network disk.

Every row has a status:

| `status` | Meaning |
| :--- | :--- |
| `1` | Valid |
| `0` | Deleted. The row is kept until it is purged or archived |
| `2` | Being processed |

A trajectory with status `2` also records who claimed it in `claim_owner`. `local` means a process on
this computer. Claims can only be left behind by a process which stopped, so the process which makes
them clears them when it starts: the Monte Carlo process (`--mcmode 2`) clears the `local` claims of
trajectories, and a process which only solves candidates (`--mcmode 1`) clears the flags of the
candidates. The other values of `claim_owner` are used in distributed processing and are described in
[distributed processing](CorrelatorDistributed.md#claims-in-the-database).

Every trajectory also has a version (`traj_version`), which will count the solutions with the same ID. All
trajectories have version 1 now, as a new solution of a meteor still gets a new ID. The version is empty in rows
from before this column was added, which also means 1.

If there are several solutions with the same ID, the one with the highest version is used:

- Files, Monte Carlo results and uploads of an older solution do not replace a newer one, and their end does not
  release the claim of the newer one. Such an upload is discarded.
- The queued input of an older solution is moved to `phase1/processed`.
- An older folder found on the disk is deleted if the folder of the newer solution exists.
- An observation which did not extend one solution is tried again with the next one.

The number of observations only decides between solutions with the same version.

The column is added when the database is first opened by a version of WMPL which has it. The file
also keeps the version of its tables. **A database which was written by a newer version of WMPL is not
opened**, as the older one could damage it.

Old records are removed at the start of every pass of a process which finds candidates (`--mcmode`
`4`, `5` or `7`), so that only one process does it. Records older than 21 days, or older than the
start of the lookback window minus two days if that is earlier, are deleted. With `--archivemonths
N`, records older than `N` months are moved to monthly archive databases instead
(`YYYYMM_observations.db` and `YYYYMM_trajectories.db`), and the archive never cuts into the
lookback window. Candidates are not archived.

After a crash there may be `*.db-wal` and `*.db-shm` files next to a database. Do not delete them.
SQLite finishes or rolls back the last transaction when the database is next opened.

When two solutions share all their observations, they are duplicates; one is kept and the other is
removed from the database, and from the disk if it is in a different folder. When they share only
some observations, which happens e.g. when a station uploads its data late and a better solution is
found for a meteor which was already solved, the solution with more observations is kept, the other
one is removed, and its observations which are not in the kept solution are released to be paired
again.

## Setting up a server

### Choose the folders

Decide where the data, the output, the databases and the logs go. The data and the output can be on
a network disk, the databases cannot. A typical layout is:

``` bash
/data/rms_data       # station folders, written by the upload server
/data/rms_data       # output (trajectories/, candidates/, phase1/), the default --outdir
/home/user/traj_db   # databases, on a local disk
/home/user/traj_logs # logs
```

### One process

For a small archive, or to try the correlator out, one process with every stage is enough:

``` bash
python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db \
    --logdir /home/user/traj_logs --auto 5 --autofreq 60
```

### Two processes

For a large archive, the Monte Carlo stage should run in its own process, so the simple solutions
are not held up by it. We recommend two processes running at the same time: one which finds and
solves the candidates (`--mcmode 5`), and one which computes the Monte Carlo solutions (`--mcmode
2`):

``` bash
python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db \
    --logdir /home/user/traj_logs --addlogsuffix --auto 6 --autofreq 60 \
    --mcmode 5 --ingestcache --solvecores 8

python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db \
    --logdir /home/user/traj_logs --addlogsuffix --auto 6 --autofreq 60 \
    --mcmode 2 --cpucores 8
```

Both processes must use the same data directory, `--outdir` and `--dbdir`. Run each in its own
`screen` or `tmux` session, or as a service, so they keep running after you log out.

Start the `--mcmode 5` process first. It creates the databases if they do not exist, which the
`--mcmode 2` process needs.

`--solvecores` and `--cpucores` share the cores of the computer. The `5` process uses its workers
only while it solves candidates, which is a small part of a pass, so the two numbers can add up to a
bit more than the number of cores. The Monte Carlo stage is usually the bottleneck, so give it most
of the cores. If its queue (`phase1/`) keeps growing from pass to pass, it needs more cores or
[child nodes](CorrelatorDistributed.md).

`--maxtrajs` limits how many simple solutions the `2` process takes in one pass in `--auto` mode. The
default of 1000 is fine on a single server. A lower value makes each Monte Carlo pass shorter, so a
trajectory waiting for new observations is released sooner.

### Three processes

The stages can also run as three processes, `--mcmode 4`, `1` and `2`. This is only needed when the
simple solutions are computed on [child nodes](CorrelatorDistributed.md), because a child can only
take candidates from `candidates/`, which only a `4` process writes:

``` bash
python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db --addlogsuffix \
    --auto 3 --autofreq 15 --mcmode 4
python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db --addlogsuffix \
    --auto 3 --autofreq 30 --mcmode 1 --solvecores 8
python -m wmpl.Trajectory.CorrelateRMS /data/rms_data --dbdir /home/user/traj_db --addlogsuffix \
    --auto 3 --autofreq 30 --mcmode 2 --cpucores 8
```

A `4` process writes candidates every six hours of data, so the solvers can start early.

### The geocentric job

With `--geocentric` given to both correlator processes, the objects bound to the Earth which they queue (see
[Objects bound to the Earth](#objects-bound-to-the-earth)) are solved by their own process, next to them:

``` bash
python -m wmpl.Trajectory.GeocentricCorrelate /data/rms_data --auto --autofreq 10 --cores 4 \
    --logdir /home/user/traj_logs --lockdir /home/user/traj_db
```

Give it the `--outdir` of the correlator (the data directory by default). It takes the queued objects one
by one, oldest first, solves each with the geocentric solver, and writes the report, the pickle and the
plots to `geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/`. After each pass in which something was
solved it rebuilds the private summaries and the index page in `geocentric/summary/`. With the defaults (100
Monte Carlo runs and 30 runs of the density model) an object takes about 15 minutes on one core, so 4
cores are plenty for a few objects a week. See
[GeocentricTrajectory.md](GeocentricTrajectory.md#the-geocentric-pipeline) for the details, and for
what happens to an object on which the solver fails.

## What to expect

### The first run on an empty database

The first pass reads every night folder in the time range and solves everything, so it is by far
the longest one. Without `--auto` or `--timerange` the time range is the whole archive. A good way
to start is to run over a short time range first (`--timerange`) and check the results.

### The first passes on an existing archive

When the correlator is started on an archive which already has trajectories (e.g. after an upgrade),
the first passes are slow for two reasons. The ingest cache is empty, so every night folder is read
from the data disk. And trajectories which were solved by an older version have no observation IDs in
the database, so new observations of them are added with a slower method (step 1b), many of which
fail and are then recorded. Both costs are paid once per day of data: from the second pass over a
day on, the cache is full and the failed attempts are not repeated.

### Steady state

Once the cache is full, a pass spends most of its time on reading the new data and on solving. The
steps take roughly, from the most to the least expensive:

1. Solving the candidates, which is proportional to the number of new meteors and is divided by
   `--solvecores`.
2. Listing the station folders at the start of a pass and reading the new night folders, which
   depends mostly on the speed of the data disk.
3. Checking new observations against existing trajectories (step 1b).
4. Pairing (step 2), which only compares observations close in time and is fast even for a large
   network.

The Monte Carlo stage takes many times longer per trajectory than the simple solution, so on a busy
night its queue grows for some hours before it catches up. With enough cores it catches up within a
day; if it does not, see [Two processes](#two-processes).

## Monitoring

### The log

The log shows each pass and each bin. A normal pass of a `5` process looks like this (the time stamps
at the start of each line are left out):

``` bash
Finding unprocessed data...
  Matching 1 of 3 days to the disk
  Added      0 trajectories in 0 seconds
PROCESSING TIME BIN:
2026-07-12 06:00:00+00:00, 2026-07-13 06:00:00+00:00
  Night folders read from the disk: 35, taken from the cache: 1360
loaded 15203 observations
0)  PAIRING TRAJECTORIES IN TIME BIN:
    1b) CHECKING IF PREVIOUSLY ESTIMATED TRAJECTORIES HAVE NEW OBSERVATIONS
    2) PAIRING OBSERVATIONS INTO NEW TRAJECTORIES
3) MERGING BROKEN OBSERVATIONS
7) SOLVING 1129 TRAJECTORIES candsimple
SOLVED 432 TRAJECTORIES
...
Total run time: 1:12:47.123456
Next run time: 2026-07-13 10:49:26+00:00, waiting 2754 seconds..
```

`SOLVING` counts the candidates and `SOLVED` the new trajectories. Candidates which failed before
with the same observations are skipped, so the two numbers can differ a lot. The `2` process logs
`6) LOADING PHASE1 SOLUTIONS` and `7) SOLVING N TRAJECTORIES mcphase`.

An error which stops the correlator is written to the log with the full traceback, as a `CRITICAL`
entry.

The details of every station pair and check made while pairing (`Processing pair:`, `Candidate
radiant`, `--- NO MATCH ---`, and so on) are logged only with `--verbose`. On a busy night they would
otherwise fill several GB of log per day.

The log is rotated at midnight, and the log of the previous day is compressed with gzip in the
background (`correlate_rms_..._candsimple.log.2026-07-12.gz`). At startup and after every rotation, the
correlator deletes all its logs in the log folder which were last written more than a week ago, also
those of earlier processes. At startup it also compresses the rotated logs of earlier processes which
are not compressed yet. A file written in the last day is never touched, so two processes can share the
log folder.

### The terminal

Some steps work through many folders without writing to the log: removing old processed files,
listing the stations, checking the trajectories on disk, and checking the Monte Carlo queue. They
print their progress to the terminal, not to the log, by rewriting one line at most every 2 s:

``` bash
  Finding unprocessed data: 523/1921 stations (27%), 41 s, XX0523
```

When the output is not a terminal, e.g. redirected to a file, a line is printed at most once a
minute instead.

### Is it working?

While the correlator lists folders or reads data, it waits on the disk, so the CPU looks idle; the
progress line in the terminal shows that it is moving. The workers of `--solvecores` are only busy
during step 7.

Each running process writes its process ID to a file in `--dbdir`, e.g. `.candsimple.pid`, and
removes it when it exits cleanly.

Only one process can run each stage on the same `--dbdir`, as a second one would take the same
candidates. A process started while another one runs the same stage, e.g. another `--mcmode 1` or a
`--mcmode 5` next to a running `--mcmode 1`, waits up to 2 minutes for it to exit, so that a restart
works while the old process is still stopping. If the other one is still running after that, it
prints "Another correlator is already running the simple stage" and exits. The lock belongs to the
main process only, so it is released as soon as that process ends, even if some of its workers are
still finishing. A `--mcmode 5` and a `--mcmode 2` run different stages and can run side by side.

The queues can be checked with `CorrelateDB` (see below) or by counting the files waiting in
`phase1/` and `candidates/`:

``` bash
ls /data/rms_data/phase1/*.pickle | wc -l
```

## Stopping and restarting

Stop a process with CTRL-C, or by sending it `SIGINT`. It logs `CTRL-C pressed, exiting
gracefully....`, stops the worker processes and exits. A process can be stopped at any point:

- A solution is either saved completely, with its files and database records, or not at all, see
  [After a crash](#after-a-crash).
- Claims left by a stopped process are cleared when the correlator starts again, and the candidates
  and simple solutions which were being worked on are picked up again.
- Observations are marked as paired only after their solution is saved, so nothing is lost; at worst
  a few candidates are solved twice.

To restart, start the processes again in the same order, `5` before `2`. To update WMPL, stop the
processes, update the code, and start them again.

If a process is stopped while it solves, the meteors of that bin may be grouped slightly differently
after the restart than they would have been without the interruption, because a part of the bin was
already saved. This is normal and happens in the same way when data arrives late.

### After a crash

If a process is killed while it publishes a solution, start the correlator again. Nothing has to be
repaired by hand. The change which was open is taken from the journal and:

- **finished**, if the files of the new solution were complete. The old solution is removed and the new one
  takes its place.
- **undone**, if they were not. The incomplete files are deleted, the old solution stays, and the meteor is
  solved again in one of the next passes.

This is done when a process starts, and also when another process which is still running publishes its next
solution. The removal of duplicate solutions is always finished. The import of a solution from a child node
is finished if its files can still be read, otherwise it is imported again an hour later.

The log then has a line like one of these:

```
finished the publication of 20261213021949_yyGPp begun at 2026-12-24 06:00:12 UTC, which was interrupted
undid the publication of 20261213021949_yyGPp begun at 2026-12-24 06:00:12 UTC, which was interrupted
```

They are only for information. Other lines may need your attention:

| Line | Meaning |
| :--- | :--- |
| `unable to finish or undo ..., trying again later` | The disk or a database cannot be read or written. It is tried again with every following publication. Correct the reason given in the line, e.g. free some disk space |
| `the trajectory folder in ... was not found` | The disk with the trajectories is not mounted. The changes are finished or undone when it is back |
| `the journal entry N ... is damaged and is set aside` | The entry cannot be used and stays in the journal with the status `0`. The other changes are not affected. The [disk checks](#disk-checks) correct the folders and the rows of the change, but its observations may stay paired |
| `not deleting ..., which is not the folder of a solution` | The path of a removed solution in the database is damaged. Its folder may still be there |

While the correlator runs, one entry in the journal is normal. To see the entries:

``` bash
sqlite3 -readonly /home/user/traj_db/trajectories.db "select * from publish_journal"
```

Do not delete the entries with the status `1` or the hidden folders by hand, the correlator removes both. A
hidden folder which is not in the journal, e.g. if the databases were deleted after a crash, is deleted by
the disk check of its day when it is older than a day.

If the process is killed while it adds a station to an existing solution, that solution stays valid, but its
observations may be solved once more. The result is then discarded, and the observations are marked as paired
again (`pairing [...] again, a valid trajectory uses them`).

After a power failure, the files written in the last seconds may be damaged. If the `.pickle` file of the
open solution cannot be read, its observations are free again and the meteor is solved again. Damaged
reports and plots are not noticed.

A new solution of an object [bound to the Earth](#objects-bound-to-the-earth) is put into the queue of the
geocentric pipeline before the journal is written. If the process is killed just then, the old solution
stays until the meteor is solved again in the next pass.

A version of WMPL without the journal ignores it. Before going back to such a version after a crash, start
the current one once, so nothing is left open.

## Command line reference

``` bash
python -m wmpl.Trajectory.CorrelateRMS --help
```

| Option | Description |
| :--- | :--- |
| `dir_path` | The data directory with the station folders. |
| `-t`, `--maxtoffset` | Largest time difference between the observations of two stations, in seconds. `10` by default. |
| `-s`, `--maxstationdist` | Largest distance between two paired stations, in km. `600` by default. |
| `-m`, `--minerr` | Fit error in arcsec below which a station is never rejected. `30` by default. |
| `-M`, `--maxerr` | Fit error in arcsec above which a station is rejected. `180` by default. |
| `-v`, `--maxveldiff` | Largest difference between the velocities measured by two stations, in percent. `25` by default. |
| `-p`, `--velpart` | Fraction of the points from the beginning of the meteor at which the fit of the initial velocity starts. `0.25` by default. Not used by the drag-coupled solver. |
| `--dragfit` | Use the drag-coupled solver: `on` for all meteors (default), `auto` only for meteors with gaps, shallow or long deep tracks, `off` never. See [Trajectory.md](Trajectory.md#drag-coupled-timing-and-initial-velocity-estimation). |
| `--drag-initial-velocity-method` | How the drag-coupled solver estimates the deceleration at the beginning of faint meteors. `early_decel_from_late_drag` by default, which needs no photometry. |
| `-x`, `--maxstations` | Use only the best N stations in a solution, `-1` for all. `15` by default. |
| `-d`, `--disablemc` | Do not run the Monte Carlo procedure. |
| `-u`, `--uncerttime` | Compute the uncertainties by culling the Monte Carlo solutions with a worse timing fit than the line-of-sight solution. Much slower. |
| `-l`, `--saveplots` | Save the plots of every trajectory. |
| `-o`, `--enableOSM` | Use OpenStreetMap ground plots. Needs an internet connection. |
| `-r`, `--timerange` | Process only a time range, given as `"(YYYYMMDD-HHMMSS,YYYYMMDD-HHMMSS)"`. A Monte Carlo process (`--mcmode 2`) ignores it and solves whatever is waiting in `phase1/`. |
| `-a`, `--auto` | Run continuously over the last `PREV_DAYS` days. `5` if given without a value. |
| `--autofreq` | Minutes from the start of one pass to the start of the next. `360` by default. |
| `--mcmode` | Stages to run, see [Operation modes](#operation-modes). `0` (all) by default. |
| `--cpucores` | Cores used by the Monte Carlo procedure. `-1` (all cores) by default. |
| `--solvecores` | Worker processes which fit the simple solutions in parallel, see [Parallel solving](#parallel-solving). `1` by default. |
| `--ingestcache` | Keep the observations read from the night folders in `ingest.db`, see [The ingest cache](#the-ingest-cache). |
| `--trialids` | Record which permanent ID every published solution would get, without using it, see [The trial of the permanent IDs](#the-trial-of-the-permanent-ids). |
| `--maxtrajs` | Most candidates or simple solutions loaded in one pass by a `1` or `2` process in `--auto` mode. `1000` by default. |
| `--dbdir` | Folder of the databases, on a local disk. The data directory by default. |
| `--outdir` | Folder of the output. The data directory by default. |
| `--logdir` | Folder of the logs. `--outdir` by default. |
| `--remotecfg` | Path of `wmpl_remote.cfg`, or the folder which holds it, see [distributed processing](CorrelatorDistributed.md). |
| `--geocentric` | Queue the objects bound to the Earth for the geocentric pipeline and pair their long passes, see [Objects bound to the Earth](#objects-bound-to-the-earth). Off by default. |
| `--geocentricdir` | With `--geocentric`, the root folder of the geocentric pipeline. `geocentric/` under `--outdir` by default. |
| `--archivemonths` | Months of records kept in the databases before they are archived. `0` by default, which deletes old records instead. |
| `--addlogsuffix` | Append the stage to the log file name. |
| `--verbose` | Write more detail to the log. |
| `--radec_at_ref` | Only to reproduce solutions of old WMPL versions, which converted all points to azimuth and altitude at the reference time. Do not use otherwise. |

## Inspecting the databases with CorrelateDB

`wmpl.Trajectory.CorrelateDB` is the database layer of the correlator, and it can also be run from
the command line to look into the databases.

| Option | Description |
| :--- | :--- |
| `--dir_path` | Folder of the databases (`--dbdir`). |
| `--database` | `observations`, `trajectories`, `candidates` or `trajectory_ids`. |
| `--action` | `status`, `describe`, `purge`, `execute` or `copy`. For `trajectory_ids`, `status`, `fill` or `lookup`, see [The history of the trajectory IDs](#the-history-of-the-trajectory-ids), or `report`, see [The trial of the permanent IDs](#the-trial-of-the-permanent-ids). |
| `--stmt` | SQL statement for `--action execute`. |
| `-r`, `--timerange` | Time range for `purge` and `copy`, as `"(YYYYMMDD-HHMMSS,YYYYMMDD-HHMMSS)"`. |
| `--logdir` | Folder of the log. A `logs` folder next to the databases by default. |

| Action | What it does |
| :--- | :--- |
| `status` | Prints the number of valid records, and of deleted records (failed trajectories for `trajectories`) |
| `describe` | Prints the columns of each table |
| `purge` | Deletes the records in `--timerange` |
| `execute` | Runs the SQL statement in `--stmt` |
| `copy` | Copies the paired observations, the failed trajectories and the successful trajectories in `--timerange` from an old `processed_trajectories.json` in `--dir_path` |

For example, to count the trajectories in each state:

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database trajectories \
    --action execute --stmt "select status, count(*) from trajectories group by status"
```

`execute` and `purge` change a live database, so stop the correlator first unless you only read.

## The history of the trajectory IDs

A trajectory gets a new ID every time it is solved again, e.g. when a station uploads its data late. The
removed rows of `trajectories.db` still show which ID was replaced by which, but they are deleted 21 days
after the meteor, or moved to the monthly archives. `trajectory_ids.db` keeps this record for good. The correlator does
not make this database and never reads it. It is made and filled with a separate command. Once it exists, the
correlator adds every solution which replaces another one, with the link between their IDs, when it publishes
it.

It has the following tables:

| Table | What it holds |
| :--- | :--- |
| `ids` | Every ID, with the status `1` if it is valid and `0` if it was removed |
| `observations` | The observations of every ID, with the station, the mean time as a Julian date, and `ignored` set to `1` if the solver rejected the observation |
| `links` | The old and the new ID, the kind of the change, and the date (UTC) when it was recorded. This is the date of the publication if the correlator recorded it, and otherwise the date of the run which filled the database |

Two solutions are of the same meteor if they used the same observation, or if the new one considered all
the observations which the old one used and rejected them. The kinds are:

| `kind` | Meaning |
| :--- | :--- |
| `replaced` | The meteor was solved again |
| `merged` | The new ID also replaced an ID with other observations, or it existed before and was kept |
| `split` | The observations of the old ID are now in several solutions |

If another solution only rejected some of the observations of a removed ID, it can be of another meteor,
so they are not linked. An ID which was removed and never solved again has no link either, and neither have
old solutions without the IDs of their observations. An object whose published solution was later handed over
to the [geocentric pipeline](#objects-bound-to-the-earth) is also shown as removed and not replaced.

### Filling it every hour

Run this every hour, e.g. with cron, as the same user as the correlator:

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database trajectory_ids \
    --action fill
```

The correlator can keep running, as `trajectories.db` is opened read-only and only for a moment. A run
which was interrupted is completed by the next one. It adds the new meteors, the solutions of the child
nodes and the removed duplicates. It also adds the links which the correlator could not write, e.g. as the
database was locked (the log then says `unable to record that ... replaced ...`).

An ID which is removed and overwritten between two runs is only missing if the correlator could not write its
link, as a new solution with the same reference time overwrites the row of the old one. This is why once a day
is not often enough.

The first time, give the monthly archives too, from the oldest to the newest. Unpacked backups of
`trajectories.db` can be given in the same way:

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database trajectory_ids \
    --action fill --archives /home/user/traj_db/202610_trajectories.db /home/user/traj_db/202611_trajectories.db
```

The archives written before this command was added are not in the order in which the solutions were saved. The
current ID is still right for their IDs, but the kinds and the order of the changes in between may not be, and a
valid ID can rarely be shown as replaced if another solution rejected all its observations.

A database with 160 000 trajectories takes about half a minute the first time and a few seconds
afterwards, and `trajectory_ids.db` needs about 600 bytes for every ID. It is never purged and cannot be
made again from the other databases, so back it up, and keep it when the other databases are deleted to
process everything again.

### Looking up an ID

Give any old or current ID:

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database trajectory_ids \
    --action lookup --traj_id 20261213021949_yyGPp
```

```
Current ID: 20261213021949_snCw0
20261213021949_IX4dO -> 20261213021949_yyGPp  replaced  2026-12-24 06:00:12
20261213021949_yyGPp -> 20261213021949_XA2tC  replaced  2026-12-24 06:00:12
20261213021949_XA2tC -> 20261213021949_mGMWU  replaced  2026-12-24 06:00:12
20261213021949_mGMWU -> 20261213021949_snCw0  replaced  2026-12-24 06:00:12
```

There are two current IDs if the solution was split, and none if it was removed and not replaced.
`--action status` prints the number of the IDs and links.

## The trial of the permanent IDs

One meteor should have one ID which does not change when stations are added. The rules for such permanent IDs
are ready, but the correlator does not use them yet. With `--trialids` it only records which permanent ID
every solution would get, so that the rules can be checked on real data. The IDs in use, the reports, the
folders and `trajectories.db` stay the same as without it.

The rules are:

- A solution which replaces another one keeps its ID, whatever stations were added or rejected.
- It also gets the ID of another solution which is not valid any more, if it uses the first observation of
  that ID, or has more than half of its observations (used or rejected).
- If there are several such IDs, the one with the earliest first observation stays. If two of them have the same
  first observation, the older one stays. The other ones are merged into it.
- If there is none, a new ID is made from the time and a hash of the earliest observation, also if the solver
  rejected it. If some observations had an ID before, the new one is recorded as split from it.
- An ID never goes to a solution while another valid one has it. If the clean-up removes a duplicate or an
  overlapping solution, its ID goes to the kept one by the same rules.

The first observation of an ID is the earliest one when the ID is made. A station with an earlier observation
which is added later does not change it.

### Running the trial

1. [Fill `trajectory_ids.db`](#filling-it-every-hour), if it does not exist yet. The trial does not make it.
2. Stop the correlator, and add `--trialids` to the command of **every** process of the parent, also of the
   Monte Carlo stage, as any of them can finish a publication which was interrupted. Child nodes do not need
   it and ignore it.
3. Let it run for about a week. The hourly filling goes on as before.
4. Print the report (see below). To end the trial, start the correlator without the option.

The log gets a line only for a merge, a split or a solution to look at:

```
trial of the permanent IDs: 20261214084413_cEltF gets 20261214084413_NP2XB; has 2 of the 2 observations of 20261214084418_Ynwqz, which is still valid as 20261214084418_ChNoF
```

If the database is missing, damaged or locked for more than 5 s, the solutions are published as always. The log
then says `unable to record the permanent ID of ... in the trial`, only once for every kind of error, and the
rest of the pass does not wait for the database again. The solutions of that time are listed in the report as
valid solutions without a permanent ID.

Recording takes about 3 ms for every solution on a local disk, or half a minute a day for 10 000 solutions,
and `trajectory_ids.db` grows by about 600 bytes for each. The trial has its own tables in it, which nothing
else reads:

| Table | What it holds |
| :--- | :--- |
| `trial_ids` | Every permanent ID and its first observation |
| `trial_solutions` | The permanent ID of every ID in use, `adopted` set to `1` for a solution from before the trial, which keeps its ID as the permanent one, and a `note` if it has to be looked at |
| `trial_observations` | The permanent ID to which every observation leads |
| `trial_links` | The merged and split permanent IDs |

To begin a new trial, stop the correlator and delete these tables:

``` bash
sqlite3 /home/user/traj_db/trajectory_ids.db "drop table if exists trial_ids; \
    drop table if exists trial_solutions; drop table if exists trial_observations; \
    drop table if exists trial_links"
```

### Reading the report

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database trajectory_ids \
    --action report
```

The correlator can keep running. The report of the solutions which the GMN server published from 1 to 24
December 2026 begins with:

```
    159486 solutions with a permanent ID
    139636 permanent IDs
     17821 permanent IDs whose meteor had several IDs until now
        19 merged permanent IDs
        25 split permanent IDs
        61 solutions to look at
        55 permanent IDs without a valid solution
         1 permanent IDs lost when their solution was replaced
         0 permanent IDs shared by several valid solutions, should be 0
         0 valid solutions since the trial began without a permanent ID, should be 0
         0 valid solutions from before the trial without a permanent ID
```

| Line | Meaning |
| :--- | :--- |
| `permanent IDs whose meteor had several IDs until now` | The meteors for which the permanent ID stayed the same while the ID in use changed |
| `merged permanent IDs` | IDs which were given up for an earlier one, as two solutions became one |
| `split permanent IDs` | New IDs of solutions with observations which had another ID before |
| `solutions to look at` | Solutions with observations of another ID which is still valid, which got an ID without using its first observation, or which use none of the observations of the solution they replaced |
| `permanent IDs without a valid solution` | The solution was removed and not solved again, as for the IDs in use |
| `permanent IDs lost when their solution was replaced` | The solution was removed in favour of another one, which has too few of its observations to get the ID. Check whether it is the same meteor |
| `shared by several valid solutions` | Two meteors with one ID, which is an error in the rules |
| `valid solutions since the trial began without a permanent ID` | The trial was off, or the database could not be written. If there are many, check that every process has the option and look for errors in the log |
| `valid solutions from before the trial` | They get a permanent ID when they are solved again |

All cases behind these lines are listed below the counts, except the solutions from before the trial and the
first and third line. To check a case, look up the stations and the times of its solutions. Two meteors a few
seconds apart, or two detections of one station, should have two permanent IDs, and the same meteor only one:

``` bash
sqlite3 /home/user/traj_db/trajectory_ids.db "select t.traj_id, t.perm_id, o.obs_id, o.ignored \
    from trial_solutions t join observations o on o.traj_id=t.traj_id \
    where t.perm_id in ('20261214084413_NP2XB', '20261214084418_Ynwqz') order by t.traj_id, o.obs_id"
```

## Troubleshooting

### The databases are on a network disk

SQLite does not work reliably there. Stop the correlator, move the `*.db` files (with their `-wal` and
`-shm` files, if any) to a local disk, and give that folder as `--dbdir`.

### "was written by a newer version of WMPL"

`trajectories.db` was already used by a newer WMPL, and this process is an older one. Update WMPL and
start the process again. All processes which use the same `--dbdir` need the same version.

**Always update a parent computer before its child nodes.** It skips a child node with newer tables until it
is updated itself, see [Versions of the children](CorrelatorDistributed.md#versions-of-the-children).

### `database is locked` errors

Another program holds the database, e.g. an open `sqlite3` session. Close it. The correlator retries
for a while before it gives up.

### `candidates/` stays empty

The combined modes do not write candidates, see [Operation modes](#operation-modes). Only a `4` process
writes them.

### A `1` process solves nothing

It only solves what a `4` process writes to `candidates/`. To find and solve candidates in one process,
use `--mcmode 5`.

### The Monte Carlo queue keeps growing

`phase1/` fills faster than the `2` process empties it. Give it more cores (`--cpucores`), or add
[child nodes](CorrelatorDistributed.md) for the Monte Carlo stage.

### A pass takes much longer than usual

Look at the times in the log to see which step is slow. If it is the start of the pass or the reading
of the night folders, the data disk is slow; use `--ingestcache`. If it is step 1b on a day which has
not been processed by this version before, it is the one-time cost described in [What to
expect](#what-to-expect).

### The process is stuck

Look at the progress line in the terminal and at the last lines of the log. If neither changes for a
long time, stop it with CTRL-C and start it again; this is safe, see [Stopping and
restarting](#stopping-and-restarting).

### A meteor was solved twice, or not merged with a late station

The two solutions are merged or the duplicate is removed in a later pass over the same day, see [The
databases](#the-databases). The day must still be in the lookback window.

### A crashed `4` process left stale candidates

Purge the candidates from a little before the last bin in the log onwards and restart it with a
lookback that covers the purged period:

``` bash
python -m wmpl.Trajectory.CorrelateDB --dir_path /home/user/traj_db --database candidates \
    --action purge -r "(20261111-190000,20261113-000000)"
```

This is not needed for `5` and `7` processes, which keep the candidates in memory.

### `*.db-wal` files are left after a crash

Leave them and start the correlator. SQLite finishes the last transaction itself.

### Two processes write to the same log

Give `--addlogsuffix` to every process.
---

Related: [distributed processing](CorrelatorDistributed.md), [solving a single
trajectory](Trajectory.md), and [integrating the resulting orbits](REBOUND.md).
