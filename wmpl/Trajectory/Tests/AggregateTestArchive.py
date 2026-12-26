""" Shared helpers of the AggregateAndPlot tests: a small archive of trajectory pickle files in the folder
    structure written by CorrelateRMS.
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import os

import pytest

import wmpl.Trajectory.AggregateAndPlot as aggregate
from wmpl.Trajectory.AggregateAndPlot import writeOrbitSummaryFile
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import jd2Date


# Number of trajectory pickle files in the test archive
N_TRAJS = 3

# Minutes between the trajectories in the test archive
TRAJ_STEP_MIN = 10



class QualityParams(object):
    def __init__(self):
        """ Quality filters of AggregateAndPlot with the default values of its command line. """

        self.min_traj_points = 6
        self.min_qc = 5.0
        self.max_e = 1.5
        self.max_radiant_err = 2.0
        self.max_vg = 120.0
        self.max_vg_err = 10.0
        self.max_begin_ht = 160
        self.min_end_ht = 20



@pytest.fixture(scope="module")
def solvedTrajectory():
    """ Solve a synthetic straight meteor once for all tests.

    Return:
        [Trajectory object] Solved trajectory with an orbit.
    """

    traj, _, _ = observeStraightMeteor()
    traj.run()

    return traj



def trajectoryDirName(traj_dt):
    """ Name of the folder of a trajectory, as CorrelateRMS names it.

    Arguments:
        traj_dt: [datetime] Time of the trajectory.

    Return:
        [str] Folder name.
    """

    return traj_dt.strftime("%Y%m%d_%H%M%S.%f")[:-3] + "_XX"



def writeTrajectory(archive_dir, traj, jd_shift, traj_id):
    """ Write a copy of a trajectory, shifted in time, into the folder structure of the trajectory archive.

    Arguments:
        archive_dir: [str] Root folder of the archive.
        traj: [Trajectory object] Solved trajectory.
        jd_shift: [float] Shift of the reference time (days).
        traj_id: [str] Trajectory ID of the copy.

    Return:
        [str] Path of the pickle file.
    """

    # Shift the copy in time, so it is not removed as a duplicate
    traj_copy = copy.deepcopy(traj)
    traj_copy.jdt_ref = traj.jdt_ref + jd_shift
    traj_copy.traj_id = traj_id

    traj_dt = jd2Date(traj_copy.jdt_ref, dt_obj=True)
    dir_path = os.path.join(archive_dir, traj_dt.strftime("%Y"), traj_dt.strftime("%Y%m"), \
        traj_dt.strftime("%Y%m%d"), trajectoryDirName(traj_dt))
    os.makedirs(dir_path)

    file_name = traj_dt.strftime("%Y%m%d_%H%M%S") + "_trajectory.pickle"
    savePickle(traj_copy, dir_path, file_name)

    return os.path.join(dir_path, file_name)



def writeArchive(archive_dir, traj, n_trajs=N_TRAJS):
    """ Write copies of a trajectory, shifted in time, into the folder structure of the trajectory archive.

    Arguments:
        archive_dir: [str] Root folder of the archive.
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        n_trajs: [int] Number of trajectories. N_TRAJS by default.

    Return:
        [list] Paths of the pickle files, in time order.
    """

    return [writeTrajectory(archive_dir, traj, i*TRAJ_STEP_MIN/1440.0, "test_traj_{:d}".format(i)) \
        for i in range(n_trajs)]



def summaryLines(dir_path, traj_list, file_name):
    """ Write a summary file and return its lines without the time it was generated.

    Arguments:
        dir_path: [str] Folder of the summary file.
        traj_list: [list] Trajectories.
        file_name: [str] Name of the summary file.

    Return:
        [list] Lines of the summary file.
    """

    writeOrbitSummaryFile(dir_path, traj_list, file_name)

    with open(os.path.join(dir_path, file_name)) as f:
        return [line for line in f if "generated on" not in line]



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
