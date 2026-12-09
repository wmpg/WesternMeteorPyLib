""" Tests of the order of the auto mode of AggregateAndPlot: the trajectory folders of the newest days are
    listed again before their daily bins are built, and the newest daily files are published before the
    monthly and yearly steps.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_AggregateLatestFirst.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import os

import pytest

import wmpl.Trajectory.AggregateAndPlot as aggregate
from wmpl.Trajectory.AggregateAndPlot import generateAutoPlotsAndReports, listTrajectoryDays, \
    loadTrajectoryPickles
from wmpl.Trajectory.Tests.AggregateTestArchive import N_TRAJS, TRAJ_STEP_MIN, QualityParams, \
    solvedTrajectory, summaryLines, trajectoryDirName, writeArchive
from wmpl.Utils.OSTools import walkDirsToDepth
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import jd2Date


# Number of daily bins of the test cycles
PREV_SOLS = 3



def cycleTime(traj):
    """ Time of a test cycle, an hour after the last trajectory of the test archive.

    Arguments:
        traj: [Trajectory object] Trajectory the test archive was made from.

    Return:
        [datetime] Time of the cycle (UTC).
    """

    last_dt = jd2Date(traj.jdt_ref + (N_TRAJS - 1)*TRAJ_STEP_MIN/1440.0, dt_obj=True)

    return last_dt.replace(tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=1)



def summaryRows(file_path):
    """ Count the trajectories in a summary file.

    Arguments:
        file_path: [str] Path to the summary file.

    Return:
        [int] Number of trajectories.
    """

    with open(file_path) as f:
        return len([line for line in f if line.strip() and (not line.startswith("#"))])



def latestDailyRows(output_dir):
    """ Count the trajectories in the two newest daily summaries the website links to.

    Arguments:
        output_dir: [str] Output folder of the auto mode.

    Return:
        [int] Number of trajectories in traj_summary_latest_daily.txt and traj_summary_yesterday.txt.
    """

    daily_dir = os.path.join(output_dir, aggregate.AUTO_OUTPUT_SUMMARY_DIR, aggregate.AUTO_OUTPUT_DAILY_DIR)

    n_rows = 0
    for file_name in ["traj_summary_latest_daily.txt", "traj_summary_yesterday.txt"]:
        file_path = os.path.join(daily_dir, file_name)
        if os.path.isfile(file_path):
            n_rows += summaryRows(file_path)

    return n_rows



def testDayListingMatchesTheFullWalk(tmp_path, solvedTrajectory):
    """ Check that the listing of the days gives the same day folders as the walk of the whole archive. """

    archive_dir = str(tmp_path/"trajectories")
    writeArchive(archive_dir, solvedTrajectory)

    first_dt = jd2Date(solvedTrajectory.jdt_ref, dt_obj=True)
    day_entries = listTrajectoryDays(archive_dir, first_dt, first_dt + datetime.timedelta(days=1))

    # Keep only the day folders of the full walk, the ones which contain trajectory folders
    walk_entries = [entry for entry in walkDirsToDepth(archive_dir, depth=aggregate.TRAJ_DIRS_WALK_DEPTH) \
        if len(os.path.relpath(entry[0], archive_dir).split(os.sep)) == 3]

    assert day_entries == walk_entries



def testTrajectoryWrittenDuringTheCycleIsPublished(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that a trajectory written after the first listing of the cycle is in the newest daily
        summaries.
    """

    archive_dir = str(tmp_path/"trajectories")
    output_dir = str(tmp_path/"output")
    writeArchive(archive_dir, solvedTrajectory)

    # Write one more trajectory right after the first listing of the cycle
    listing_calls = []
    list_days = aggregate.listTrajectoryDays

    def listThenWrite(dir_path, time_beg, time_end):
        """ List the days, and after the first listing write a new trajectory. """

        day_entries = list_days(dir_path, time_beg, time_end)

        if not listing_calls:
            new_traj = copy.deepcopy(solvedTrajectory)
            new_traj.jdt_ref = solvedTrajectory.jdt_ref + N_TRAJS*TRAJ_STEP_MIN/1440.0
            new_traj.traj_id = "test_traj_new"
            new_dt = jd2Date(new_traj.jdt_ref, dt_obj=True)
            new_dir = os.path.join(dir_path, new_dt.strftime("%Y"), new_dt.strftime("%Y%m"), \
                new_dt.strftime("%Y%m%d"), trajectoryDirName(new_dt))
            os.makedirs(new_dir)
            savePickle(new_traj, new_dir, new_dt.strftime("%Y%m%d_%H%M%S") + "_trajectory.pickle")

        listing_calls.append((time_beg, time_end))

        return day_entries

    monkeypatch.setattr(aggregate, "listTrajectoryDays", listThenWrite)

    generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=output_dir, \
        skip_plots=True, time_now=cycleTime(solvedTrajectory))

    # The first listing, the one of the whole cycle, missed the new trajectory, the newest bins did not
    assert len(listing_calls) == 3
    assert latestDailyRows(output_dir) == N_TRAJS + 1



def testNewestDailyFilesArePublishedBeforeTheMonthlyStep(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that the newest daily summaries are in place when the monthly step starts. """

    archive_dir = str(tmp_path/"trajectories")
    output_dir = str(tmp_path/"output")
    writeArchive(archive_dir, solvedTrajectory)

    def failMonthlyStep(*args, **kwargs):
        """ Stop the cycle at the beginning of the monthly step. """

        raise RuntimeError("Monthly step reached")

    monkeypatch.setattr(aggregate, "generateMonthyTimeBins", failMonthlyStep)

    with pytest.raises(RuntimeError):
        generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=output_dir, \
            skip_plots=True, time_now=cycleTime(solvedTrajectory))

    assert latestDailyRows(output_dir) == N_TRAJS



def testCycleSummariesMatchTheTrajectories(tmp_path, solvedTrajectory):
    """ Check that the daily, monthly and complete summaries of a cycle contain exactly the trajectories of
        the archive, as a load of the whole archive gives them.
    """

    archive_dir = str(tmp_path/"trajectories")
    output_dir = str(tmp_path/"output")
    writeArchive(archive_dir, solvedTrajectory)

    generateAutoPlotsAndReports(archive_dir, QualityParams(), prev_sols=PREV_SOLS, output_dir=output_dir, \
        skip_plots=True, time_now=cycleTime(solvedTrajectory))

    # Summary of all trajectories in the archive, loaded by walking the whole folder tree
    traj_list = loadTrajectoryPickles(archive_dir, QualityParams())
    expected = summaryLines(str(tmp_path), traj_list, "expected.txt")

    summary_dir = os.path.join(output_dir, aggregate.AUTO_OUTPUT_SUMMARY_DIR)
    monthly_dir = os.path.join(summary_dir, aggregate.AUTO_OUTPUT_MONTHLY_DIR)
    monthly_names = [name for name in os.listdir(monthly_dir) if name.startswith("traj_summary_monthly_")]
    assert len(monthly_names) == 1

    for file_path in [os.path.join(monthly_dir, monthly_names[0]), \
        os.path.join(summary_dir, aggregate.TRAJ_SUMMARY_ALL)]:

        with open(file_path) as f:
            lines = [line for line in f if "generated on" not in line]

        assert [line.strip() for line in lines if line.strip()] \
            == [line.strip() for line in expected if line.strip()]

    assert latestDailyRows(output_dir) == N_TRAJS




if __name__ == "__main__":

    import pytest as pytest_main

    pytest_main.main([__file__, "-v"])
