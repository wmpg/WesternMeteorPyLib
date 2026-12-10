""" Tests of the fast loop of the newest data of AggregateAndPlot (--latestonly) and of loading a trajectory
    with one file operation: only the two newest daily bins are built and published, a published file is
    replaced only by a newer one, and with the cache a trajectory folder is not listed when its pickle file
    is named after it.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_AggregateLatestLoop.py -v
"""

from __future__ import print_function, division, absolute_import

import datetime
import os
import shutil

import wmpl.Trajectory.AggregateAndPlot as aggregate
from wmpl.Trajectory.AggregateAndPlot import TrajectoryCache, copyLatestFiles, \
    generateAutoPlotsAndReports, listTrajectoryDays, loadTrajectoryPickles
from wmpl.Trajectory.Tests.AggregateTestArchive import N_TRAJS, QualityParams, cycleTime, \
    solvedTrajectory, summaryRows, writeArchive, writeTrajectory
from wmpl.Utils.TrajConversions import jd2Date


# Number of daily bins of the test cycles
PREV_SOLS = 5

# Days back from the newest trajectories at which single older trajectories are written
OLDER_DAYS = [1, 2, 3]



def writeArchiveOverDays(archive_dir, traj):
    """ Write the test archive with the newest trajectories and one trajectory on each of the previous days.

    Arguments:
        archive_dir: [str] Root folder of the archive.
        traj: [Trajectory object] Solved trajectory.
    """

    writeArchive(archive_dir, traj)

    for days in OLDER_DAYS:
        writeTrajectory(archive_dir, traj, -float(days), "test_traj_minus_{:d}".format(days))



def dailyLines(output_dir, file_name):
    """ Lines of a daily summary file without the time it was generated.

    Arguments:
        output_dir: [str] Output folder of the auto mode.
        file_name: [str] Name of the summary file.

    Return:
        [list] Lines of the file.
    """

    with open(os.path.join(output_dir, aggregate.AUTO_OUTPUT_SUMMARY_DIR, aggregate.AUTO_OUTPUT_DAILY_DIR, \
        file_name)) as f:

        return [line for line in f if "generated on" not in line]



def testLatestOnlyBuildsAndPublishesOnlyTheNewestBins(tmp_path, solvedTrajectory):
    """ Check that the fast loop publishes the same newest daily summaries as the full cycle, and builds
        nothing else.
    """

    archive_dir = str(tmp_path/"trajectories")
    writeArchiveOverDays(archive_dir, solvedTrajectory)

    full_dir = str(tmp_path/"full")
    latest_dir = str(tmp_path/"latest")
    time_now = cycleTime(solvedTrajectory)

    generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=full_dir, \
        skip_plots=True, time_now=time_now)
    generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=latest_dir, \
        skip_plots=True, time_now=time_now, latest_only=True)

    # The published newest daily summaries are the same
    for file_name in ["traj_summary_latest_daily.txt", "traj_summary_yesterday.txt"]:
        assert dailyLines(latest_dir, file_name) == dailyLines(full_dir, file_name)

    # Only the two newest daily bins were built, and no monthly or complete summaries
    summary_dir = os.path.join(latest_dir, aggregate.AUTO_OUTPUT_SUMMARY_DIR)
    daily_names = [name for name in os.listdir(os.path.join(summary_dir, aggregate.AUTO_OUTPUT_DAILY_DIR)) \
        if name.endswith(".txt") and ("solrange" in name)]
    full_daily_names = [name for name in os.listdir(os.path.join(full_dir, \
        aggregate.AUTO_OUTPUT_SUMMARY_DIR, aggregate.AUTO_OUTPUT_DAILY_DIR)) \
        if name.endswith(".txt") and ("solrange" in name)]

    assert len(daily_names) == 2
    assert len(full_daily_names) > 2
    assert not os.listdir(os.path.join(summary_dir, aggregate.AUTO_OUTPUT_MONTHLY_DIR))
    assert not os.path.exists(os.path.join(summary_dir, aggregate.TRAJ_SUMMARY_ALL))

    # The newest bin has the newest trajectories
    assert summaryRows(os.path.join(summary_dir, aggregate.AUTO_OUTPUT_DAILY_DIR, \
        "traj_summary_latest_daily.txt")) >= N_TRAJS



def testPublishedFileIsReplacedOnlyByANewerOne(tmp_path):
    """ Check that a published file is kept when the file to publish was built earlier, and replaced when it
        was built later.
    """

    file_dir = str(tmp_path)
    old_path = os.path.join(file_dir, "old_bin.txt")
    new_path = os.path.join(file_dir, "new_bin.txt")
    latest_path = os.path.join(file_dir, "latest.txt")

    with open(old_path, 'w') as f:
        f.write("old\n")
    with open(new_path, 'w') as f:
        f.write("new\n")
    os.utime(old_path, (1000.0, 1000.0))
    os.utime(new_path, (2000.0, 2000.0))

    # The newer file is published, and a later copy of the older one does not replace it
    copyLatestFiles([[file_dir, "new_bin", "latest"]], [".txt"])
    copyLatestFiles([[file_dir, "old_bin", "latest"]], [".txt"])

    with open(latest_path) as f:
        assert f.read() == "new\n"

    # A file built later replaces the published one
    os.utime(old_path, (3000.0, 3000.0))
    copyLatestFiles([[file_dir, "old_bin", "latest"]], [".txt"])

    with open(latest_path) as f:
        assert f.read() == "old\n"

    # No temporary files are left behind
    assert sorted(os.listdir(file_dir)) == ["latest.txt", "new_bin.txt", "old_bin.txt"]



def loadWithCountedCalls(archive_dir, traj, cache_path, monkeypatch):
    """ Load the test archive with the cache and count the folder listings and file status reads.

    Arguments:
        archive_dir: [str] Root folder of the archive.
        traj: [Trajectory object] Trajectory the test archive was made from.
        cache_path: [str] Path to the cache file.
        monkeypatch: [MonkeyPatch] Pytest fixture.

    Return:
        (traj_list, n_listdir, n_stat):
            - traj_list: [list] Loaded trajectories.
            - n_listdir: [int] Listings of trajectory folders.
            - n_stat: [int] Status reads of pickle files.
    """

    calls = {"listdir": 0, "stat": 0}
    listdir = os.listdir
    stat = os.stat

    def countedListdir(path):
        """ Count the listings of trajectory folders. """

        if os.path.basename(os.path.normpath(path))[:8].isdigit() \
            and ("_" in os.path.basename(os.path.normpath(path))):

            calls["listdir"] += 1

        return listdir(path)

    def countedStat(path, *args, **kwargs):
        """ Count the status reads of pickle files. """

        if str(path).endswith(".pickle"):
            calls["stat"] += 1

        return stat(path, *args, **kwargs)

    # The bins of the auto mode are given in naive UTC times
    first_dt = jd2Date(traj.jdt_ref, dt_obj=True) - datetime.timedelta(hours=1)
    last_dt = cycleTime(traj).replace(tzinfo=None)
    walk_dirs_all = listTrajectoryDays(archive_dir, first_dt, last_dt)

    traj_cache = TrajectoryCache(cache_path)
    monkeypatch.setattr(aggregate.os, "listdir", countedListdir)
    monkeypatch.setattr(aggregate.os, "stat", countedStat)

    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), time_beg=first_dt, \
        time_end=last_dt, walk_rms_traj_dirs=True, walk_dirs_all=walk_dirs_all, \
        traj_cache=traj_cache, filter_duplicates=False)

    monkeypatch.undo()
    traj_cache.close()

    return traj_list, calls["listdir"], calls["stat"]



def testTrajectoryNamedAfterItsFolderNeedsOneFileOperation(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that with the cache a pickle file named after its folder is read with one status read and
        without listing the folder.
    """

    archive_dir = str(tmp_path/"trajectories")
    writeArchive(archive_dir, solvedTrajectory)

    traj_list, n_listdir, n_stat = loadWithCountedCalls(archive_dir, solvedTrajectory, \
        str(tmp_path/"cache.db"), monkeypatch)

    assert len(traj_list) == N_TRAJS
    assert n_listdir == 0
    assert n_stat == N_TRAJS



def testOtherwiseNamedPickleIsFoundByListingTheFolder(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that a pickle file whose name differs from its folder by a second is still loaded, by listing
        the folder.
    """

    archive_dir = str(tmp_path/"trajectories")
    pickle_paths = writeArchive(archive_dir, solvedTrajectory)

    # Name the first pickle file one second later than its folder
    dir_path, file_name = os.path.split(pickle_paths[0])
    seconds = int(file_name[13:15])
    new_name = file_name[:13] + "{:02d}".format((seconds + 1)%60) + file_name[15:]
    shutil.move(pickle_paths[0], os.path.join(dir_path, new_name))

    traj_list, n_listdir, n_stat = loadWithCountedCalls(archive_dir, solvedTrajectory, \
        str(tmp_path/"cache.db"), monkeypatch)

    assert len(traj_list) == N_TRAJS
    assert n_listdir == 1



if __name__ == "__main__":

    import pytest as pytest_main

    pytest_main.main([__file__, "-v"])



def testYearlyAndCompleteSummariesAreReplacedInOneStep(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that the yearly and complete summaries are swapped in with one rename instead of being copied
        over the published file, so a reader never gets a half written file.
    """

    archive_dir = str(tmp_path/"trajectories")
    writeArchiveOverDays(archive_dir, solvedTrajectory)
    output_dir = str(tmp_path/"output")

    # Record the renames and fail on any copy over a published yearly or complete summary
    replaced_names = []
    os_replace = os.replace
    shutil_copy2 = shutil.copy2

    def recordedReplace(src, dst):
        replaced_names.append(os.path.basename(dst))
        os_replace(src, dst)

    def refusedCopy(src, dst, *args, **kwargs):
        raise AssertionError("summary copied in place: {:s}".format(dst))

    monkeypatch.setattr(aggregate.os, "replace", recordedReplace)
    monkeypatch.setattr(aggregate.shutil, "copy2", lambda src, dst, *args, **kwargs: \
        refusedCopy(src, dst) if (aggregate.TRAJ_SUMMARY_ALL in dst) or ("traj_summary_yearly_" in dst) \
        else shutil_copy2(src, dst, *args, **kwargs))

    generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=output_dir, \
        skip_plots=True, time_now=cycleTime(solvedTrajectory))

    summary_dir = os.path.join(output_dir, aggregate.AUTO_OUTPUT_SUMMARY_DIR)
    assert aggregate.TRAJ_SUMMARY_ALL in replaced_names
    assert any(name.startswith("traj_summary_yearly_") for name in replaced_names)
    assert os.path.isfile(os.path.join(summary_dir, aggregate.TRAJ_SUMMARY_ALL))
    assert not [name for name in os.listdir(summary_dir) if name.endswith(".tmp")]
