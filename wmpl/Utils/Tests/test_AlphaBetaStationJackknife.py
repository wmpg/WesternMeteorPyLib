""" Tests of the intervals from the fits without every station in the alpha-beta CLI, which it gives when the
residuals of the full fit are correlated in time.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_AlphaBetaStationJackknife.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, observeMeteor
from wmpl.Utils.AlphaBeta import ENTRY_LAG_TAU_INT_JACKKNIFE
from wmpl.Utils.Pickling import savePickle



def testCliGivesStationJackknifeIntervalsForCorrelatedResiduals():
    """ Check that the CLI lists the fits without every station without marks and, as the integrated
        autocorrelation time of the residuals of the full fit exceeds ENTRY_LAG_TAU_INT_JACKKNIFE, gives the
        intervals of alpha, beta and the masses from these fits, with a note. The picks of every station lag
        behind the meteor by a smooth amount of its own, like an error of its calibration.
    """

    # Picks which lag behind the meteor by up to 3 ms, with a period of 1 s and a phase for every station
    delays = {station_id: (lambda t, phase=phase: 0.003*np.sin(2*np.pi*t + phase)) \
        for station_id, phase in [('A', 0.0), ('B', 2.0), ('C', 4.0)]}

    meteor = DragMeteor(15000.0, 90.0, 45.0, 0.005, 0.02, 2.7, 10.0)
    traj = observeMeteor(meteor, delays=delays)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    # Save the solved trajectory to a temporary pickle and run the AlphaBeta CLI with the full fit
    with tempfile.TemporaryDirectory() as tmp_dir:

        savePickle(traj, tmp_dir, 'smooth_delay_trajectory.pickle')
        res = subprocess.run([sys.executable, '-m', 'wmpl.Utils.AlphaBeta', os.path.join(tmp_dir, \
            'smooth_delay_trajectory.pickle'), '--hideplots'], capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stderr

    tau_int = float(re.search(r"integrated autocorrelation time of the residuals = ([\d.]+)", \
        res.stdout).group(1))
    assert tau_int > ENTRY_LAG_TAU_INT_JACKKNIFE

    # The fits without every station are listed without marks
    assert "Fit without every station:\n  Without A:" in res.stdout
    assert re.search(r"^\s*\* Without", res.stdout, re.MULTILINE) is None

    # The intervals of alpha and beta from these fits, the note, and the intervals of the four masses
    assert "95% intervals from the fits without every station" in res.stdout
    assert "the profile intervals can be too narrow" in res.stdout
    assert "use the outer of the limits" in res.stdout
    assert res.stdout.count("[95% jackknife: ") == 4

    # Say that three stations give wide intervals
    assert "With only 3 cameras these intervals are wide" in res.stdout



if __name__ == "__main__":

    testCliGivesStationJackknifeIntervalsForCorrelatedResiduals()
    print("All tests passed.")
