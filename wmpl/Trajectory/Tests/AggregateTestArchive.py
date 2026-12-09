""" Shared helpers of the AggregateAndPlot tests: a small archive of trajectory pickle files in the folder
    structure written by CorrelateRMS.
"""

from __future__ import print_function, division, absolute_import

import copy
import os

import pytest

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

    pickle_paths = []
    for i in range(n_trajs):

        # Shift the copy in time, so it is not removed as a duplicate
        traj_copy = copy.deepcopy(traj)
        traj_copy.jdt_ref = traj.jdt_ref + i*TRAJ_STEP_MIN/1440.0
        traj_copy.traj_id = "test_traj_{:d}".format(i)

        traj_dt = jd2Date(traj_copy.jdt_ref, dt_obj=True)
        dir_path = os.path.join(archive_dir, traj_dt.strftime("%Y"), traj_dt.strftime("%Y%m"), \
            traj_dt.strftime("%Y%m%d"), trajectoryDirName(traj_dt))
        os.makedirs(dir_path)

        file_name = traj_dt.strftime("%Y%m%d_%H%M%S") + "_trajectory.pickle"
        savePickle(traj_copy, dir_path, file_name)
        pickle_paths.append(os.path.join(dir_path, file_name))

    return pickle_paths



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
