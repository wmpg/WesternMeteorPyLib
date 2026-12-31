# Distributed processing of RMS data

The [correlator](Correlator.md) can spread its work over several computers. One computer, the
**parent**, holds the data, the output and the databases, and finds the candidates. Any number of
**child** nodes take work from the parent, solve it, and send the results back. A child keeps
nothing for itself: once its results are on the parent, it deletes its local copies.

The Monte Carlo stage takes many times longer per trajectory than the rest of the processing, so it
is usually the stage which is given to child nodes first. A child can be any computer which can log
in to the parent over SSH, e.g. a desktop computer which is idle at night.

This page assumes you have read [Correlator.md](Correlator.md), in particular the stages, the
operation modes and the databases.

## Table of Contents

- [How it works](#how-it-works)
- [Which stages can run on a child](#which-stages-can-run-on-a-child)
- [How the files move](#how-the-files-move)
- [Claims in the database](#claims-in-the-database)
- [Versions of the children](#versions-of-the-children)
- [Setting up a child](#setting-up-a-child)
- [The configuration file](#the-configuration-file)
- [Running the nodes](#running-the-nodes)
- [What to expect](#what-to-expect)
- [Troubleshooting](#troubleshooting)

---

## How it works

The parent never connects to the children. Each child has its own user account on the parent, and
the parent gives it work by writing files into a folder in that account's home directory. The child
logs in to the parent over SFTP, downloads the work, solves it, and uploads the results into the same
folder. In every pass, the parent imports the uploaded results into its own output tree and
databases, and gives the child new work if it has none left.

``` bash
parent  -- writes work to -->  /home/node1/files/phase1/          -- downloaded by -->  child
child   -- uploads results to -->  /home/node1/files/trajectories/  -- imported by -->  parent
```

Because all exchange goes through files in the child's home directory on the parent, the children
need no open ports and no shared disks, only an SSH login to the parent. The SFTP client is
`paramiko`, which is installed with WMPL.

Both the parent and the children run the same program, `wmpl.Trajectory.CorrelateRMS`. A file called
`wmpl_remote.cfg` tells it whether it is a parent or a child, and lists the children on the parent
(see [The configuration file](#the-configuration-file)). Without this file the correlator runs on its
own, as described in [Correlator.md](Correlator.md).

## Which stages can run on a child

A child runs exactly one stage, either the simple solutions (`--mcmode 1`) or the Monte Carlo
solutions (`--mcmode 2`). If the configuration file says `child` and the process runs any other mode,
remote processing is switched off and an error is logged.

What a child can get depends on what the parent writes to files:

- A Monte Carlo child (`--mcmode 2`) takes simple solutions from `phase1/`. Both the usual parent
  setup, `--mcmode 5`, and a separate `--mcmode 1` process write them, so Monte Carlo children work
  with either.
- A simple-solution child (`--mcmode 1`) takes candidates from `candidates/`. Only a parent process
  which only finds candidates (`--mcmode 4`) writes them. A `--mcmode 5` parent keeps its candidates
  in memory, so a simple-solution child gets no work from it. To use simple-solution children, run
  the parent as three processes (`4`, `1` and `2`, see
  [Correlator.md](Correlator.md#three-processes)).

Work which no child takes, e.g. because all children are full or stopped, stays on the parent and is
solved there by the parent's own processes.

With `--geocentric`, objects bound to the Earth (see
[Correlator.md](Correlator.md#objects-bound-to-the-earth)) are routed to the geocentric pipeline only on the
parent, which also runs the pairing of long passes. A simple-solution child saves such an object as a simple
solution and sends it back like any other, and the parent does not give the simple solutions of bound
objects to Monte Carlo children, as they would reject them. They stay in the parent's `phase1/` folder
until the parent's own Monte Carlo stage takes them and queues them for the geocentric pipeline. So when
the routing is on, the parent must run a Monte Carlo process (`--mcmode 2`) as well, even if the children
do most of the Monte Carlo work. Until then such an object is in `trajectories/` as a simple solution,
which the summaries leave out, as they do with every object without a heliocentric orbit.

## How the files move

### Giving out work

The parent gives out work in two ways.

When it writes a new candidate or simple solution, it picks a child at random among those which
run the right stage, have no `stop` file and have room, and writes the file into the child's
`files/candidates/` or `files/phase1/`. A child has room while the number of its files waiting and
in `inprogress/` is below its capacity (1000 if the capacity is unlimited). Only if no child has
room is the file written to the parent's own `candidates/` or `phase1/`, where the parent's own
processes solve it. So while the children have room, they get all the new work.

In addition, after every bin the parent looks at each child in turn. If the child's work folder and
its `inprogress/` folder are both empty, the parent moves work waiting on the parent into the child's
work folder: at most as many files as the child's capacity, at most half of the files waiting on
the parent, and at most 1000 files if the capacity is unlimited. This keeps an idle child busy when
the parent has a backlog.

A simple solution which is given to a child is claimed in the parent's database with the child's
name, so the parent's own processes leave it alone (see [Claims in the
database](#claims-in-the-database)).

If a candidate adds a station to a meteor which already has a trajectory, the parent also writes the ID of that
trajectory into the file. The child returns it unchanged with its solution, so the parent knows which solution
it replaces.

### Working on it

When a child downloads its work, it first downloads each file under a temporary name and renames it
when the download is complete. It then moves the original on the parent into `inprogress/`, so the
parent knows the file has been taken. While it solves, the child updates the file `files/heartbeat`
on the parent, so a long Monte Carlo batch is not mistaken for a child which has died.

Two solutions of the same meteor often have the same folder name, e.g. if a candidate with one more station
arrived before the first one was solved. The child then keeps the first solution and solves the second
candidate again in its next pass, after the first one was uploaded.

### Sending the results back

The child uploads its results in a fixed order, so the parent never sees a result whose files are
not all there yet:

1. The trajectory folders and, for a simple-solution child, the new `phase1/` files. Each trajectory
   folder gets a marker file, `upload_complete`, once all its files are uploaded. Single files are
   uploaded under a temporary name and renamed when complete. A Monte Carlo child uploads each
   trajectory as soon as it is solved, not at the end of the batch.
2. For a simple-solution child, a copy of its trajectory database, `trajectories-<uuid>.db`. The parent
   takes only the failed trajectories from it, so it does not try them again. The name has a random
   `<uuid>`, so a child can leave several copies if the parent has not imported the earlier ones yet. A
   Monte Carlo child does not send a database.
3. Last, the child moves each input it has finished into `processed/` (`files/candidates/processed/`
   or `files/phase1/processed/`). This is the receipt which tells the parent that the work is done.

After a successful upload, the child deletes its local results and empties its databases, so it
starts the next batch clean. If an upload fails, the results are kept and sent in the next pass. The child does
not overwrite a complete trajectory folder which the parent has not imported yet, and tries again in the next
pass. After three days it overwrites it, as a parent with older code can leave a folder there forever.

### Importing the results

At the start of every pass, and after every bin, the parent imports what its children have
uploaded. It does this while holding the publication lock (see
[Correlator.md](Correlator.md#publishing-the-solutions)), so it does not clash with its own processes.

Before it reads an uploaded file or folder, the parent renames it to a name ending in
`.importing_<pid>_<time>_<random>`, which claims it. If two parent processes import at the same time,
only one of them gets each file. If a parent stops in the middle of an import, or an import cannot
rename a file back, the claimed files are renamed back after one hour, going by the time in the name,
and imported again.

A trajectory folder is imported only once it has its `upload_complete` marker. Everything which the parent
needs is in the trajectory pickle in the folder, so it does not wait for the database copy. A simple solution
is published in the same way as one which the parent solved itself (see [Publishing the
solutions](Correlator.md#publishing-the-solutions)): its files are copied into a hidden folder, and only then
the old solution of the meteor is replaced, the database row is added, the observations are marked as
paired, and the solution is queued for the Monte Carlo stage. If the parent is stopped at any point, the import
is finished or undone at the next start. At the start, and then every three hours, the parent also queues the
solutions again which still need the Monte Carlo stage, but are neither in its queue nor on a node.

A solution of the parent therefore stays valid until all files of the one which replaces it are there:

| Files of the new solution | What happens |
| :--- | :--- |
| Arrive and can be read | The new solution replaces the old one, together with its folder and its place in the Monte Carlo queue |
| Late, or not complete | The old solution stays until they arrive |
| Damaged | The old solution stays. The files are moved to `files/rejected/`, and the meteor is solved again, but only once |
| Arrive while the Monte Carlo stage works on the old solution | They wait until it ends |

The new solution replaces the one with the same reference time or folder name, and the one which the child was
told to solve again. A child with older code does not say which one that was. If the reference time also
changed, both solutions are then valid until the parent removes the duplicate in its next pass.

An upload which arrives twice, or a late result with no new observations, is deleted. The files, the
database row and the claim of the present solution do not change.

A file which cannot be read, or a folder without a trajectory pickle, is moved to `files/rejected/`
in the child's folder, so it does not block the rest. If a damaged folder arrives after the database of the
child, e.g. as the connection broke before, its meteor is solved again only when another station is added.

### Taking work back

The parent takes work back from a child in these cases:

- Files which the child has not downloaded within six hours are moved back to the parent.
- Files in `inprogress/` are moved back once both the file and the child's `heartbeat` file are
  older than six hours, which means the child has stopped working on them.
- When a child has a `stop` file, the parent moves back all its work at once, both the files
  waiting and the files in `inprogress/`, even if the child is still solving them.
- When a child's capacity is set to 0 or its line is removed from the configuration file, the
  parent moves back only the files the child has not downloaded, and lets the child finish and
  upload the rest.
- If a simple solution claimed by a child disappears from all the child's folders without a
  receipt, e.g. because it was deleted by hand, the parent releases the claim and queues the solution
  again.

A child may still finish and upload work which was taken back. To avoid wasting time on reclaimed
work, a child checks over SFTP that its input is still in `inprogress/` on the parent before
starting each item, between Monte Carlo batches (at most every 30 s), and before saving a finished
Monte Carlo solution, refreshing the child's `heartbeat` whenever the input is still active. If the
parent has removed the file, the child drops the local input without writing results or a receipt.
Brief connection failures do not cancel active work.

If a child still finishes and uploads work which was taken back (for example, during a network
outage), the parent tells such results apart with a random token given to every simple solution it
sends to a child, which it keeps with the claim in the database (`claim_token`) and writes into the
file. The child carries the token into its Monte Carlo solution and its receipt. The parent uses a
result only if its token is the token of the current claim; otherwise it moves the result into
`files/rejected/stale/`, logs "result of an assignment that was taken back" and leaves the current
claim as it is. The token is cleared when the receipt is installed or the work is taken back.

## Claims in the database

In the parent's `trajectories.db`, a trajectory with status `2` has one of these values in
`claim_owner`:

| `claim_owner` | Meaning |
| :--- | :--- |
| `local` | Claimed by one of the parent's own processes. Cleared when that process starts again. |
| `<node name>` | Given to a Monte Carlo child. Kept when the parent restarts, and released when the child's receipt arrives or when the parent takes the work back. |

Restarting the parent therefore does not disturb the work which is running on the children.

Older versions of WMPL also used the owner `importing`, for solutions whose files had not arrived yet. These
rows are deleted when the parent starts, and the solutions are imported when their files arrive.

## Versions of the children

The parent uses the results of a child only if the child runs the official WMPL code, unmodified,
and not older than a minimum version, so that the same observations give the same solutions on every
computer.

Every time a child connects, it writes its solver version (`SOLVER_VERSION` in
`wmpl/Trajectory/SolverVersion.py`), its git commit, branch and origin, and whether its WMPL has
uncommitted changes into `files/solver_version.json` on the parent. The parent accepts the child if:

1. the version is not older than `MIN_REMOTE_SOLVER_VERSION`;
2. there are no local changes (the child says this about itself);
3. the commit is in the history of the official branch. The parent checks this itself: it fetches the
   official branch into its own WMPL repository, so a fork or another branch is rejected whatever the
   child reports. If the fetch fails, the branch fetched last is used.

The official code is `https://github.com/wmpg/WesternMeteorPyLib.git`, branch `master`, unless the
parent's configuration file gives `official_repo` and `official_branch` in `[mode]`. The parent's WMPL
must be a git clone.

A rejected child gets no work, the parent takes back its pending work as for a `stop` file, and
everything it uploaded goes to `files/rejected/version/`. The candidates it finished go back into the
queue, and its Monte Carlo inputs are queued again from the archive. The parent writes the reason into
`files/VERSION_REJECTED.txt`. The child reads it when it connects, sets its local work aside in
`rejected_version/` in its output folder, prints the reason and stops, e.g.:

```
Rejected due to version mismatch: this node runs WMPL with local modifications. Its results are not
used and it gets no new work. Please run the official WMPL code
(https://github.com/wmpg/WesternMeteorPyLib.git, branch master), update to the latest version and
restart the correlator.
```

**Before updating a child, stop it with CTRL-C so it finishes uploading, then update it.** The parent
judges everything a child has uploaded by the code the child reports now, so results of the old code
which are still waiting to be uploaded or imported would otherwise be taken as results of the new
code.

The child also reports the version of its database tables (`TRAJ_DB_VERSION` in the same file). If it is
newer than the one of the parent, the parent does not know how to use the results, so it leaves the whole
node alone: it imports nothing, moves nothing to `files/rejected/`, and gives the child no new work (work which
the child does not finish is still [taken back](#taking-work-back)). This
includes the Monte Carlo children. The log says once that the node "runs a newer version of WMPL than this
computer". Everything is imported after the parent is updated. Update the parent before the children, then
this never happens.

The solver version is the UTC time of a commit, written as `YYYYMMDDHHMM`. A commit which changes the
solutions sets `SOLVER_VERSION` to its own UTC time. Raising `MIN_REMOTE_SOLVER_VERSION` is a separate,
deliberate decision, taken when the solutions of older code are no longer good enough.

## Setting up a child

Most of the setup is done on the parent. The commands are for Linux. A child can also run on Windows,
directly or under WSL2. On Windows, keep the data and output folders short or enable long paths, as the
names of the files handed out to the children, with the claims added to them on import, are up to about 150
characters, and Windows limits a full path to 260 characters unless long paths are enabled.

### Create a key on the child

On the child, create an SSH key without a passphrase and copy the public part to the parent:

``` bash
ssh-keygen -t ed25519 -f ~/.ssh/wmpl -C "wmpl node1"
scp ~/.ssh/wmpl.pub user@parent:/tmp/node1.pub
```

### Create the account on the parent

Every child gets its own account on the parent, with its own group, so the children cannot see each
other's work. Create the account and the folders, and make the home directory private:

``` bash
sudo useradd -m -U -s /bin/bash node1
sudo mkdir -p ~node1/files/candidates/inprogress ~node1/files/candidates/processed \
    ~node1/files/phase1/inprogress ~node1/files/phase1/processed ~node1/files/trajectories
sudo chown -R node1:node1 ~node1/files
sudo chmod 700 ~node1
sudo chmod -R 770 ~node1/files
```

Do not put the children in a shared group, or they can change each other's work.

The folders are used like this:

``` bash
/home/node1/
`-- files/
    |-- candidates/        candidates given to this child
    |   |-- inprogress/    candidates the child has downloaded
    |   `-- processed/     receipts of the candidates the child has solved
    |-- phase1/            simple solutions, for a Monte Carlo child or from a simple-solution child
    |   |-- inprogress/    simple solutions the child has downloaded
    |   `-- processed/     receipts of the simple solutions the child has solved
    |-- trajectories/      solved trajectories uploaded by the child
    |-- rejected/          uploads the parent could not read
    |-- heartbeat          updated by the child while it solves
    `-- stop               if present, the child gets no new work
```

### Give the parent's account access

The account which runs the correlator on the parent must be able to read and write in the child's
`files/` folder, inside a home directory which is private to the child's account. Give access with
ACLs, replacing `user` with the account which runs the correlator:

``` bash
sudo setfacl -m u:user:rx ~node1
sudo setfacl -R -m u:user:rwx ~node1/files
sudo setfacl -R -d -m u:user:rwx ~node1/files
```

The first command only lets the parent's account enter the home directory. Do not give it write
access to the home directory itself: SSH refuses logins into a home directory which others can write
to, so the child could not connect. The last command makes the access apply to files created later
too. The correlator sets the permissions of the files it creates itself; do not change them.

### Allow the child to log in, and hold it back

Install the child's public key, and create the `stop` file so the parent does not give the child
work before it is ready:

``` bash
sudo -u node1 mkdir -p ~node1/.ssh
sudo -u node1 sh -c 'cat /tmp/node1.pub >> ~/.ssh/authorized_keys'
sudo -u node1 chmod 700 ~node1/.ssh
sudo -u node1 chmod 600 ~node1/.ssh/authorized_keys
sudo -u node1 touch ~node1/files/stop
```

Check from the child that the login works:

``` bash
ssh -i ~/.ssh/wmpl node1@parent
```

### Install WMPL on the child

Install WMPL on the child as a git clone of the official repository, as described in the [main
README](../../README.md), on the official branch and without local changes, see [Versions of the
children](#versions-of-the-children). Create a working folder for the child, e.g. `~/wmpl_work`, and
put the child's configuration file in it.

## The configuration file

The configuration file is called `wmpl_remote.cfg`. The correlator looks for it in this order: the
path given with `--remotecfg` (a file, or a folder which holds it), the data directory, and
`--dbdir`. Every node needs its own copy. The file is read again at the start of every pass, so the
children and their capacities can be changed without restarting the parent.

A commented example is in `wmpl/Trajectory/wmpl_remote.cfg.sample`.

### On the parent

``` ini
[mode]
mode = parent

[children]
# name = home directory on the parent, capacity, stage
node1 = /home/node1,500,1
node2 = /home/node2,200,2
node3 = /home/node3,200,2
```

Each line in `[children]` describes one child: the name (any name, used in the log and in the
claims), and three values separated by commas:

| Value | Meaning |
| :--- | :--- |
| Home directory | The child's home directory on the parent. The parent writes into its `files/` folder. |
| Capacity | How many files the child may hold at a time, waiting and in progress together. `0` stops giving it work, `-1` means no limit (up to 1000). |
| Stage | `1` for simple solutions, `2` for Monte Carlo. `0` stops giving it work. |

If a child's `files/` folder does not exist or cannot be read by the parent's account, the child gets
no work and the log says so. A line which cannot be read is treated as a child to drain: the parent
gives it no new work but still imports its results and takes its work back.

The parent remembers the children it has seen in `known_remote_nodes.json`, next to the
configuration file. If a child is removed from the file, the parent keeps importing and taking back
its work until its folders are empty, and only then forgets it.

### On a child

``` ini
[mode]
mode = child

[sftp]
host = parent.example.com
user = node1
key = ~/.ssh/wmpl
# port = 22
```

`host`, `user` and `key` are needed; `port` is 22 unless given. `parent` can also be written as
`master` in the `[mode]` section.

### Choosing the capacity

The capacity limits how much work a child holds at a time, waiting and in progress together. A
capacity which takes the child a few hours to solve keeps it busy without holding back too much
work. As a starting point, a four-core desktop solves about 200 Monte Carlo solutions in a
few hours, and several times more simple solutions. Watch how long the first batches take and
adjust.

## Running the nodes

### Starting a child

On the child, run the stage set in the parent's configuration file, in the working folder:

``` bash
python -m wmpl.Trajectory.CorrelateRMS ~/wmpl_work --mcmode 2 --auto 3 --autofreq 30 \
    --cpucores 4 --addlogsuffix
```

When a child starts, it deletes its `stop` file on the parent, so it gets work in the parent's next
pass. Do not give `--maxtrajs` to a child: the parent fills the child up to its capacity, and if the
child takes fewer per pass, the rest piles up.

The parent runs as described in [Correlator.md](Correlator.md#setting-up-a-server), with the
configuration file in its data directory or given with `--remotecfg`. Its log shows the children it
uses (`using nodes [...]`) and the ones it only drains (`draining nodes [...]`).

### Stopping a child

Stop a child with CTRL-C. It creates its `stop` file on the parent and exits, and the parent then
takes back all the work the child had. A child also creates the `stop` file when it finishes
a single pass without `--auto`.

You can also create `~node1/files/stop` on the parent by hand, to hold a child without stopping it.
A running child does not download new work while the file is there, and it does not delete a `stop`
file created by hand; only starting the child again deletes it.

### Pausing or removing a child

To pause a running child gracefully, set its capacity to 0. The parent takes back the work the child
has not downloaded, and the child finishes and uploads what it has. A `stop` file pauses the child
too, but the parent then takes back also the work the child is solving, which may then be solved
twice; use it for a child which is not running.

To remove a child, set its capacity to 0 or delete its line from `[children]`, wait until the child
has stopped, and leave `~node1/files/` in place until the parent has imported everything. Then the
account can be deleted.

### After a child crashes

The work the child had downloaded stays in `inprogress/` on the parent. The parent takes it back
after six hours (see [Taking work back](#taking-work-back)). If you know the child is dead and do not
want to wait, create its `stop` file on the parent:

``` bash
sudo -u node1 touch ~node1/files/stop
```

At the end of its next bin, the parent takes back all the child's work and releases the claims.
Starting the child again deletes the `stop` file.

To find out which child solved a trajectory, search the parent's log for the child's name.

### Rules

- Do not copy databases between nodes by hand, and do not copy uploaded folders into
  `trajectories/` by hand. The import takes care of both, and doing it by hand can leave the
  databases and the files out of step.
- Keep the WMPL versions of the parent and the children the same.
- Every child needs its own account and its own key.

### Merging the databases of separate runs

A separate run is one which has its own databases and is not a child, for example a container which solves
one part of the data. Copy its trajectory folders into the main `trajectories/` folder first, then merge its
databases:

``` python
from wmpl.Trajectory.CorrelateDB import ObservationsDatabase, TrajectoryDatabase

obs_db = ObservationsDatabase('/path/to/main/databases')
obs_db.mergeObsDatabase('/path/to/run/observations.db')
obs_db.closeObsDatabase()

traj_db = TrajectoryDatabase('/path/to/main/databases')
traj_db.mergeTrajDatabase('/path/to/run/trajectories.db')
traj_db.closeTrajDatabase()
```

Both functions return `True` if the merge worked. `mergeTrajDatabase()` skips a trajectory if the main
database has a better solution of the same meteor, if it was removed there, or if it is being processed. Do
not use this for a child, whose results the parent imports from the files.

## What to expect

A child gets work as soon as the parent writes new candidates or simple solutions, or at the end of the
parent's next bin if the parent has a backlog, so the first work can take up to one `--autofreq` of the
parent to arrive. The results of a batch appear on the parent when it next imports, at the start of a
pass or after a bin. A Monte Carlo child sends each trajectory as soon as it is solved, so its results
arrive steadily; a simple-solution child sends a whole batch at once.

The parent's log shows the import and the distribution of the work in every pass. If the log says a
child is skipped, the parent cannot see its `files/` folder (see [Troubleshooting](#troubleshooting)).

## Troubleshooting

### `Permission denied (publickey)` when the child connects

The child's public key is not in `~/.ssh/authorized_keys` of its account on the parent, or the
permissions are too open. The file must have mode 600, in a `.ssh` folder with mode 700, both owned by
the child's account.

### The parent says a child is skipped because it has no `files` folder

The parent's account cannot read the child's home directory. Set the ACL described in [Give the
parent's account access](#give-the-parents-account-access).

### A child never gets work

Check, in this order: the `stop` file left from the setup, a capacity or stage of 0, a stage which does
not match what the parent writes (a simple-solution child needs a `--mcmode 4` parent, see [Which
stages can run on a child](#which-stages-can-run-on-a-child)), and whether the child already holds as
many files as its capacity, waiting or in `inprogress/`.

If the parent's log says that the node "runs a newer version of WMPL than this computer", update the parent
(see [Versions of the children](#versions-of-the-children)).

### A child's backlog keeps growing

`--maxtrajs` is given to the child and is smaller than its capacity. Remove it.

### The child logs that remote processing is disabled

The configuration file says `child`, but the process does not run `--mcmode 1` or `2`.

### The child stops with `Rejected due to version mismatch`

The parent does not accept the code of the child, and the message says why. Update the child to the
latest official code (`git checkout master` and `git pull` in its WMPL folder, and undo any local
changes) and start it again.

### Uploads end up in `files/rejected/`

The parent could not read them, e.g. a damaged pickle or a trajectory folder without a trajectory
pickle. Look at the files to find out why; the parent does not import them. A meteor whose
simple solution was damaged is solved again once.

### The child is dead and its work is waiting

See [After a child crashes](#after-a-child-crashes).
---

Related: [the correlator](Correlator.md) and [solving a single trajectory](Trajectory.md).
