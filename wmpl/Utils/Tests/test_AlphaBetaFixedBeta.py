""" Tests of the alpha-beta CLI fit of alpha with beta fixed by the bulk ablation coefficient (--sigmab).

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_AlphaBetaFixedBeta.py -v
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
from wmpl.Utils.AlphaBeta import HT_NORM_CONST, RHO_ATM_0
from wmpl.Utils.Pickling import savePickle



# Title of the section of the fit with beta fixed in the output of the CLI
FIXED_BETA_TITLE = "Alpha with beta fixed by the bulk ablation coefficient"



def _runAlphaBeta(ballistic_coeff_beg, ballistic_coeff_end, options, noise=1.0):
    """ Solve a synthetic fireball at 20 km/s and run the alpha-beta CLI on it.

    Arguments:
        ballistic_coeff_beg: [float] Ballistic coefficient c_d*A/(2*m) at the beginning (m^2/kg).
        ballistic_coeff_end: [float] Ballistic coefficient at the end (m^2/kg).
        options: [list] Options of the CLI.

    Keyword arguments:
        noise: [float] Noise of the measurements (arcmin). 1.0 by default.

    Return:
        (output, traj):
            - output: [str] Printed output of the CLI.
            - traj: [Trajectory object] Solved trajectory.
    """

    meteor = DragMeteor(20000.0, 90.0, 45.0, ballistic_coeff_beg, ballistic_coeff_end, 2.0, 4.5, \
        ground_drag=True)

    # Take out the gravity along the path, which accelerates the synthetic fireball
    traj = observeMeteor(meteor, noise=noise, fps=25.0, gravity_correction=True)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    with tempfile.TemporaryDirectory() as tmp_dir:

        savePickle(traj, tmp_dir, 'synthetic.pickle')
        result = subprocess.run([sys.executable, '-m', 'wmpl.Utils.AlphaBeta', \
            os.path.join(tmp_dir, 'synthetic.pickle'), '--hideplots'] + options, capture_output=True, \
            text=True, timeout=600)
        assert result.returncode == 0, result.stderr

    return result.stdout, traj



def testSigmaBFitsAlphaOfAFireballWhichBarelyDecelerates():
    """ Check that for a fireball at 20 km/s with a constant ballistic coefficient, which loses 0.2% of its
        velocity so its lag does not determine beta, --sigmab 0.025 fixes beta at about 1.7 and fits alpha
        within 10% of the true one, that alpha changes by less than 1% with beta halved or doubled, and that
        the mass at the last point is not given as the mass which reaches the ground.
    """

    ballistic_coeff = 0.0005
    output, traj = _runAlphaBeta(ballistic_coeff, ballistic_coeff, ['--sigmab', '0.025'])

    # Alpha of the ballistic coefficient c_d*A/(2*m)
    alpha_true = ballistic_coeff*RHO_ATM_0*HT_NORM_CONST/np.sin(traj.orbit.elevation_apparent_norot)

    # The fit with beta fixed is printed, as the lag does not determine beta
    assert FIXED_BETA_TITLE in output
    fixed_section = output.split(FIXED_BETA_TITLE)[1]

    beta_fixed = float(re.search(r"Beta  = ([\d.]+)", fixed_section).group(1))
    alpha_fixed = float(re.search(r"Alpha = ([\d.]+)", fixed_section).group(1))
    changes = re.search(r"Alpha with beta x0.5 and x2 = [\d.]+ and [\d.]+ \(([-+\d.]+)% and ([-+\d.]+)%\)", \
        fixed_section)

    assert 1.6 < beta_fixed < 1.8, beta_fixed
    assert abs(alpha_fixed/alpha_true - 1) < 0.1, (alpha_fixed, alpha_true)
    assert abs(float(changes.group(1))) < 1.0
    assert abs(float(changes.group(2))) < 1.0

    # The mass is that at the last point
    assert "At the last point" in fixed_section
    assert "not the mass which reaches the ground" in fixed_section



def testSigmaBGivesNoAlphaIfTheLagDoesNotDetermineIt():
    """ Check that for a fireball without a measurable deceleration, whose fit with beta fixed ends at a bound
        of alpha, the CLI says that alpha is not determined and gives no alpha and no masses.
    """

    output, _ = _runAlphaBeta(1e-8, 1e-8, ['--sigmab', '0.025'], noise=5.0)

    assert FIXED_BETA_TITLE in output
    fixed_section = output.split(FIXED_BETA_TITLE)[1]

    assert "Alpha = not determined by the lag with this beta either" in fixed_section
    assert "Alpha with beta x0.5" not in fixed_section
    assert "At the last point" not in fixed_section



def testSigmaBIsSuggestedOnlyWithoutAnUpperLimitOfBeta():
    """ Check that the CLI points to --sigmab if the lag gives no upper limit of beta, and not if beta is
        consistent with zero with an upper limit, as for a strongly decelerating fireball which loses no mass.
    """

    output, _ = _runAlphaBeta(0.0005, 0.0005, [])
    assert "no upper limit" in output.split("Beta:  ")[1].split("\n")[0] \
        or "not constrained" in output.split("Beta:  ")[1].split("\n")[0]
    assert "--sigmab to fix beta" in output

    output, _ = _runAlphaBeta(0.02, 0.02, [])
    assert "consistent with zero" in output.split("Beta:  ")[1].split("\n")[0]
    assert "--sigmab" not in output



if __name__ == "__main__":

    testSigmaBFitsAlphaOfAFireballWhichBarelyDecelerates()
    testSigmaBGivesNoAlphaIfTheLagDoesNotDetermineIt()
    testSigmaBIsSuggestedOnlyWithoutAnUpperLimitOfBeta()
    print("All tests passed.")
