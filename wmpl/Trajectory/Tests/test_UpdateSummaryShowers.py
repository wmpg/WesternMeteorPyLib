""" Tests of the update of the showers in existing summary files, wmpl.Trajectory.UpdateSummaryShowers.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_UpdateSummaryShowers.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import os

import numpy as np
import pytest

import wmpl.Trajectory.UpdateSummaryShowers as update
from wmpl.Trajectory.AggregateAndPlot import writeOrbitSummaryFile
from wmpl.Trajectory.Tests.AggregateTestArchive import solvedTrajectory  # noqa: F401
from wmpl.Trajectory.UpdateSummaryShowers import findSummaryFiles, updateSummaryFile, updateSummaryShowers
from wmpl.Utils.ShowerAssociation import gmn_iau_codes, gmn_shower_list


SUMMARY_NAME = "traj_summary_test.txt"



@pytest.fixture
def summaryFile(tmp_path, solvedTrajectory):  # noqa: F811
    """ Write a summary file with a Geminid, a Perseid and a sporadic meteor.

    Return:
        [str] Path to the summary file.
    """

    traj_list = []
    for i, code in enumerate(['GEM', 'PER', None]):

        traj = copy.deepcopy(solvedTrajectory)
        traj.traj_id = "2026010100000{:d}_test0".format(i)
        traj.jdt_ref += i

        # Put the meteor in the middle of the activity of the shower
        if code is not None:
            lines = gmn_shower_list[gmn_iau_codes == code]
            la_sun, lon, lat, vel = lines[len(lines)//2, :4]
            traj.orbit.la_sun, traj.orbit.L_g = la_sun, (lon + la_sun)%(2*np.pi)
            traj.orbit.B_g, traj.orbit.v_g = lat, vel

        # No shower has such a low velocity
        else:
            traj.orbit.v_g = 1000.0

        traj_list.append(traj)

    writeOrbitSummaryFile(str(tmp_path), traj_list, SUMMARY_NAME)

    return os.path.join(str(tmp_path), SUMMARY_NAME)



def _readFile(file_path):
    """ Read a file as bytes. """

    with open(file_path, 'rb') as f:
        return f.read()



def testUpdateGivesTheSameFileAsAggregateAndPlot(summaryFile):
    """ Check that a file with old showers becomes the same as if it was written with the current table, byte
        by byte.
    """

    expected = _readFile(summaryFile)
    assert b";     4;   GEM;" in expected
    assert b";     7;   PER;" in expected

    # Change the showers of all three meteors
    old = expected.replace(b";     4;   GEM;", b";    -1;   ...;")
    old = old.replace(b";     7;   PER;", b";   549;   FAN;")
    head, _, tail = old.rpartition(b";    -1;   ...;")
    old = head + b";     2;   STA;" + tail
    with open(summaryFile, 'wb') as f:
        f.write(old)

    assert updateSummaryFile(summaryFile) == (3, 3)
    assert _readFile(summaryFile) == expected

    # Only the summary file is left in the folder
    assert os.listdir(os.path.dirname(summaryFile)) == [SUMMARY_NAME]



def testCurrentFileIsNotWritten(summaryFile):
    """ Check that a file with the showers of the current table is not touched. """

    os.utime(summaryFile, (1000, 1000))

    assert updateSummaryFile(summaryFile) == (3, 0)
    assert os.stat(summaryFile).st_mtime == 1000



def testOutputFolderKeepsTheOriginal(summaryFile, tmp_path):
    """ Check that the file is written to another path, also without changes, and the original stays. """

    expected = _readFile(summaryFile)
    output_path = os.path.join(str(tmp_path), "updated.txt")

    assert updateSummaryFile(summaryFile, output_path) == (3, 0)
    assert _readFile(output_path) == expected
    assert _readFile(summaryFile) == expected



def testFileWrittenByAnotherProcessIsKept(summaryFile, monkeypatch):
    """ Check that a file which another process writes during the update is not replaced. """

    def writeDuringUpdate(content):
        """ Update the content while another process writes the file. """

        with open(summaryFile, 'wb') as f:
            f.write(b"new content")

        return content, 3, 1

    os.utime(summaryFile, (1000, 1000))
    monkeypatch.setattr(update, 'updateSummaryShowers', writeDuringUpdate)

    with pytest.raises(RuntimeError):
        updateSummaryFile(summaryFile)

    assert _readFile(summaryFile) == b"new content"
    assert os.listdir(os.path.dirname(summaryFile)) == [SUMMARY_NAME]



def testMissingValuesAreSporadic(summaryFile):
    """ Check that a meteor without a radiant gets no shower, and that a file without meteors stays. """

    lines = _readFile(summaryFile).split(b"\n")
    i = [k for k, line in enumerate(lines) if b"   GEM;" in line][0]
    columns = lines[i].split(b";")
    columns[11] = b"      nan"
    lines[i] = b";".join(columns)

    content, n_meteors, n_changed = updateSummaryShowers(b"\n".join(lines))

    assert (n_meteors, n_changed) == (3, 1)
    assert b"GEM" not in content

    header = b"\n".join(line for line in lines if line.strip().startswith(b"#"))
    assert updateSummaryShowers(header) == (header, 0, 0)



def testFindSummaryFiles(tmp_path):
    """ Check that the files are found in the subfolders, without temporary and other files. """

    for name in ["traj_summary_all.txt", "daily/traj_summary_20260101.txt", "daily/other.txt", \
        "monthly/traj_summary_monthly_202601.txt", "monthly/.nfs0001", "monthly/.12.traj_summary_x.txt"]:

        path = tmp_path/name
        path.parent.mkdir(exist_ok=True)
        path.write_text("")

    assert findSummaryFiles(str(tmp_path)) == [os.path.join("daily", "traj_summary_20260101.txt"), \
        os.path.join("monthly", "traj_summary_monthly_202601.txt"), "traj_summary_all.txt"]
    assert findSummaryFiles(str(tmp_path/"traj_summary_all.txt")) == ["traj_summary_all.txt"]
