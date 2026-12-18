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



def testSigmaBFitsAlphaOfAFireballWhichBarelyDecelerates():
    """ Check that for a fireball at 20 km/s with a constant ballistic coefficient, which loses 0.2% of its
        velocity so its lag does not determine beta, --sigmab 0.025 fixes beta at about 1.7 and fits alpha
        within 10% of the true one, and that alpha changes by less than 1% with beta halved or doubled.
    """

    # Build a synthetic fireball which barely decelerates
    ballistic_coeff = 0.0005
    meteor = DragMeteor(20000.0, 90.0, 45.0, ballistic_coeff, ballistic_coeff, 2.0, 4.5, ground_drag=True)

    # Take out the gravity along the path, which accelerates the synthetic fireball
    traj = observeMeteor(meteor, noise=1.0, fps=25.0, gravity_correction=True)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    # Alpha of the ballistic coefficient c_d*A/(2*m)
    alpha_true = ballistic_coeff*RHO_ATM_0*HT_NORM_CONST/np.sin(traj.orbit.elevation_apparent_norot)

    with tempfile.TemporaryDirectory() as tmp_dir:

        savePickle(traj, tmp_dir, 'minimal_deceleration.pickle')
        pkl_path = os.path.join(tmp_dir, 'minimal_deceleration.pickle')

        result = subprocess.run([sys.executable, '-m', 'wmpl.Utils.AlphaBeta', pkl_path, '--hideplots', \
            '--sigmab', '0.025'], capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stderr

    # The fit with beta fixed is printed, as the lag does not determine beta
    title = "Alpha with beta fixed by the bulk ablation coefficient"
    assert title in result.stdout
    fixed_section = result.stdout.split(title)[1]

    beta_fixed = float(re.search(r"Beta  = ([\d.]+)", fixed_section).group(1))
    alpha_fixed = float(re.search(r"Alpha = ([\d.]+)", fixed_section).group(1))
    changes = re.search(r"Alpha with beta x0.5 and x2 = [\d.]+ and [\d.]+ \(([-+\d.]+)% and ([-+\d.]+)%\)", \
        fixed_section)

    assert 1.6 < beta_fixed < 1.8, beta_fixed
    assert abs(alpha_fixed/alpha_true - 1) < 0.1, (alpha_fixed, alpha_true)
    assert abs(float(changes.group(1))) < 1.0
    assert abs(float(changes.group(2))) < 1.0



if __name__ == "__main__":

    testSigmaBFitsAlphaOfAFireballWhichBarelyDecelerates()
    print("All tests passed.")
