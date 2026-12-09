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

### Working on it

When a child downloads its work, it first downloads each file under a temporary name and renames it
when the download is complete. It then moves the original on the parent into `inprogress/`, so the
parent knows the file has been taken. While it solves, the child updates the file `files/heartbeat`
on the parent, so a long Monte Carlo batch is not mistaken for a child which has died.

### Sending the results back

The child uploads its results in a fixed order, so the parent never sees a result whose files are
not all there yet:

1. The trajectory folders and, for a simple-solution child, the new `phase1/` files. Each trajectory
   folder gets a marker file, `upload_complete`, once all its files are uploaded. Single files are
   uploaded under a temporary name and renamed when complete. A Monte Carlo child uploads each
   trajectory as soon as it is solved, not at the end of the batch.
2. For a simple-solution child, copies of its databases, `trajectories-<uuid>.db` and
   `observations-<uuid>.db`, which record the new trajectories and paired observations. The two
   copies of one upload share a random `<uuid>`, so a child can leave several pairs if the parent
   has not imported the earlier ones yet. A Monte Carlo
   child does not send databases, as the parent updates its own database when the solutions arrive.
3. Last, the child moves each input it has finished into `processed/` (`files/candidates/processed/`
   or `files/phase1/processed/`). This is the receipt which tells the parent that the work is done.

After a successful upload, the child deletes its local results and empties its databases, so it
starts the next batch clean. If an upload fails, the results are kept and sent in the next pass.

### Importing the results

At the start of every pass, and after every bin, the parent imports what its children have
uploaded. It does this while holding the publication lock (see
[Correlator.md](Correlator.md#publishing-the-solutions)), so it does not clash with its own processes.

Before it reads an uploaded file or folder, the parent renames it to a name ending in
`.importing_<pid>_<time>_<random>`, which claims it. If two parent processes import at the same time,
only one of them gets each file. If a parent stops in the middle of an import, the claimed files are
renamed back after one hour, going by the time in the name, and imported again.

A trajectory folder is imported only once it has its `upload_complete` marker. The rows from a
child's database copy are first added as pending (status `2`, claim owner `importing`) and become
valid only when the trajectory folder or `phase1/` file they belong to is in place. If the folder
arrives before the database copy, it waits for it. A pending row is replaced if a newer copy brings
the same trajectory with more observations.

A file which cannot be read, or a folder without a trajectory pickle, is moved to `files/rejected/`
in the child's folder, so it does not block the rest.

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

## Claims in the database

In the parent's `trajectories.db`, a trajectory with status `2` has one of these values in
`claim_owner`:

| `claim_owner` | Meaning |
| :--- | :--- |
| `local` | Claimed by one of the parent's own processes. Cleared when that process starts again. |
| `<node name>` | Given to a Monte Carlo child. Kept when the parent restarts, and released when the child's receipt arrives or when the parent takes the work back. |
| `importing` | A row from a child's database copy which waits for its trajectory folder or `phase1/` file. |

Restarting the parent therefore does not disturb the work which is running on the children.

## Versions of the children

The parent uses the results of a child only if the child runs the official WMPL code, unmodified,
and not older than a minimum version. Otherwise the same observations could give different solutions
depending on which computer solved them.

Every time a child connects, it writes into `files/solver_version.json` on the parent:

- the solver version of its code, `SOLVER_VERSION` in `wmpl/Trajectory/SolverVersion.py`;
- the git commit, the branch and the URL of the `origin` remote of its WMPL;
- whether the files of its WMPL have changes which are not committed.

The parent then checks, once per pass for each child:

1. The report is there and complete. A child which cannot run `git`, or which was installed without
   git, cannot report its commit, and is rejected.
2. The solver version is not older than `MIN_REMOTE_SOLVER_VERSION` in
   `wmpl/Trajectory/SolverVersion.py`.
3. There are no local changes. This is what the child says about itself, so it relies on the
   operators of the children not to hide changes.
4. The commit is on the official branch. The parent does not trust the branch and the remote which
   the child reports, but checks the commit itself: it fetches the official branch into its own WMPL
   repository and checks that the commit is in its history. An older commit of the official branch
   is accepted (as long as the version is new enough), a commit of a fork or of another branch is
   not. The official branch is fetched again at the start of every pass, but only if a child reports
   a commit not seen before. If the fetch fails, the parent uses the branch it fetched last, and a
   commit which that does not contain is rejected until a fetch succeeds.

The official repository and branch are `https://github.com/wmpg/WesternMeteorPyLib.git` and `master`,
unless the parent's configuration file gives others:

``` ini
[mode]
mode = parent
official_repo = https://github.com/wmpg/WesternMeteorPyLib.git
official_branch = master
```

The parent's WMPL must be a git clone, so it can fetch the official branch into it. It keeps each
fetched branch under its own reference in `refs/wmpl_official/`, which does not touch its own
branches, so a branch fetched from another repository is never used in place of the official one.

Every solution also records the code which computed it, the solver version, the commit and whether
WMPL had local changes, and the report gives them too.

The parent judges the uploads of a child by the code the child reports, so a child uploads only work
done by that code. It keeps the code which did its local work in `work_code.json` in its output
folder, and when it starts with other code, e.g. after an update, it moves the work which waits to be
uploaded into `rejected_version/` in its output folder, clears its databases and puts the inputs it
had taken back into its queue on the parent, before it uploads anything. The first time it connects
with new code, it also writes `files/code_since.json`, and the parent does not use what the child
uploaded before that file was written: it quarantines those uploads and solves their inputs again.
Until the child has written the file for the code it reports, the parent waits with its uploads. Like
the flag for local changes, this relies on the operators of the children not to work around it.

If a child is rejected, the parent gives it no new work, takes back everything it holds, and does
not use anything it uploads: the solutions and database copies go to `files/rejected/version/`, and
the candidates it finished go back into the parent's queue, so they are solved again. The receipts of
a Monte Carlo child are its Monte Carlo solutions, so they are quarantined too, and the parent queues
their inputs again from its own archive. The parent writes
the reason into `files/VERSION_REJECTED.txt` in the child's folder, and warns about the child once per
pass in its log. The parent also writes the minimum version and the official repository and branch
into `files/min_solver_version`.

The child reads both files when it connects. If its version is older than the minimum, or the notice
is about the code it runs, it moves its local work into `rejected_version/` in its output folder,
clears its databases, prints the message below on the screen and in its log, and stops:

```
Rejected due to version mismatch: the commit ... of this node is not on the official branch
https://github.com/wmpg/WesternMeteorPyLib.git master (fork or other branch). Its results are not
used and it gets no new work. Please run the official WMPL code
(https://github.com/wmpg/WesternMeteorPyLib.git, branch master), update to the latest version and
restart the correlator.
```

The reason is one of: the version is older than the minimum, the commit is not on the official branch
(fork or other branch), the commit could not be checked against the official branch, local
modifications, or version information missing. After the operator updates the child and starts it
again, the child reports its new code, the parent accepts it at its next pass and removes the notice,
and the child gets work again. A child running WMPL from before these checks cannot read the notice:
it keeps running, but the parent gives it no work and uses nothing it uploads.

The solver version is the UTC time of a commit, written as `YYYYMMDDHHMM`, e.g. `202612091400` for
2026-12-09 14:00 UTC. A commit which changes the solutions sets `SOLVER_VERSION` to its own UTC time.
Raising `MIN_REMOTE_SOLVER_VERSION` is a separate, deliberate decision: it is done when the solutions
of older code are no longer good enough, and every child older than that then has to be updated.

## Setting up a child

Most of the setup is done on the parent. The commands are for Linux. A child can also run on Windows,
directly or under WSL2.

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

### A child's backlog keeps growing

`--maxtrajs` is given to the child and is smaller than its capacity. Remove it.

### The child logs that remote processing is disabled

The configuration file says `child`, but the process does not run `--mcmode 1` or `2`.

### The child stops with `Rejected due to version mismatch`

The parent does not accept the code of the child, and the message says why. Update the child to the
latest official code (`git checkout master` and `git pull` in its WMPL folder, and undo any local
changes) and start it again. The parent writes the same message into `files/VERSION_REJECTED.txt` in
the child's folder. See [Versions of the children](#versions-of-the-children).

### Uploads end up in `files/rejected/`

The parent could not read them, e.g. a damaged pickle or a trajectory folder without a trajectory
pickle. Look at the files to find out why; the parent does not import them.

### The child is dead and its work is waiting

See [After a child crashes](#after-a-child-crashes).
---

Related: [the correlator](Correlator.md) and [solving a single trajectory](Trajectory.md).
