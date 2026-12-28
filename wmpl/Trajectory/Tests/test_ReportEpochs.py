""" Tests that each time in the trajectory report is given for its own epoch, and that the report of a
    trajectory without an orbit is written.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_ReportEpochs.py -v
"""

from __future__ import print_function, division, absolute_import

import pytest

from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor
from wmpl.Utils.TrajConversions import jd2Date, jd2DynamicalTimeJD


# The station whose clock is behind, and by how much (s), so the reference Julian date is taken from its first
#   point and is earlier than the beginning of the meteor
CLOCK_STATION = 'B'
CLOCK_OFFSET = -2.0



def solveWithClockOffset(calc_orbit=True):
    """ Solve the straight synthetic meteor with the clock of one station behind.

    Keyword arguments:
        calc_orbit: [bool] Compute the orbit. True by default.

    Return:
        traj: [Trajectory object] Solved trajectory.
    """

    traj, _, _ = observeStraightMeteor(noise=1e-6, clock_offsets={CLOCK_STATION: CLOCK_OFFSET}, \
        max_toffset=5.0, calc_orbit=calc_orbit)
    traj.run()

    return traj



def testReportGivesEachTimeForItsEpoch():
    """ The time under the reference Julian date is that Julian date, the reference point is given with its
        own Julian date and its time from the reference Julian date, and JD dynamic is the TT of the reference
        point.
    """

    traj = solveWithClockOffset()
    report = traj.saveReport(None, None, verbose=False, save_results=False)
    lines = report.splitlines()

    # The reference point is later than the reference Julian date, as the clock of one station is behind
    assert 86400*(traj.orbit.jd_ref - traj.jdt_ref) > 1.0

    # The reference Julian date and its time
    i = [j for j, line in enumerate(lines) if line.startswith("Reference JD:")][0]
    assert float(lines[i].split()[2]) == pytest.approx(traj.jdt_ref, abs=1e-11)
    assert lines[i + 1] == "Time: " + str(jd2Date(traj.jdt_ref, dt_obj=True)) + " UTC"

    # The epoch of the reference point
    i = [j for j, line in enumerate(lines) if line.startswith("Reference point on the trajectory")][0]
    time_line = lines[i + 1]
    assert time_line.startswith("  Time: " + str(jd2Date(traj.orbit.jd_ref, dt_obj=True)) + " UTC (JD ")
    assert float(time_line.split("(JD ")[1].split(",")[0]) == pytest.approx(traj.orbit.jd_ref, abs=1e-11)
    t_ref = float(time_line.split("t = ")[1].split(" s")[0])
    assert t_ref == pytest.approx(86400*(traj.orbit.jd_ref - traj.jdt_ref), abs=1e-6)

    # JD dynamic is the TT of the reference point
    assert traj.orbit.jd_dyn == pytest.approx(jd2DynamicalTimeJD(traj.orbit.jd_ref), abs=1e-11)
    line = [line for line in lines if "JD dynamic" in line][0]
    assert float(line.split("=")[1].split()[0]) == pytest.approx(traj.orbit.jd_dyn, abs=1e-11)



def testReportWithoutOrbit():
    """ The report of a trajectory solved without the orbit gives the reference Julian date and its time. """

    traj = solveWithClockOffset(calc_orbit=False)
    report = traj.saveReport(None, None, verbose=False, save_results=False)

    assert "Time: " + str(jd2Date(traj.jdt_ref, dt_obj=True)) + " UTC" in report
    assert "Reference point on the trajectory" not in report
