""" Tests of the alpha and beta estimated from the height of the end of a fireball which barely decelerates
(Stevenson et al. 2026), and of the check that the estimate is consistent with the lack of deceleration.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_AlphaBetaEndHeight.py -v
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
from wmpl.Utils.AlphaBeta import alphaBetaFromEndHeight, alphaBetaVelocity, endHeightMinBeta, \
    HT_NORM_CONST
from wmpl.Utils.Pickling import savePickle


def testEndHeightModelDeceleratesUnlessBetaIsLarge():
    """ Check that the estimate follows Eq. 5 of Stevenson et al. (2026), and that its alpha-beta model keeps
        the same fraction of the initial velocity at the end at 40 and 80 km. The fraction is under 60% with
        the chondritic sigma_b of 0.025 kg/MJ at 20 km/s (beta = 1.7), and over 95% with the cometary 0.050
        kg/MJ at 70 km/s (beta = 41).
    """

    for sigma_b, v_init, v_end_min, v_end_max in [(0.025e-6, 20000.0, 0.0, 0.6), \
        (0.050e-6, 70000.0, 0.95, 1.0)]:

        v_end = []
        for ht_end in [40e3, 80e3]:

            alpha, beta = alphaBetaFromEndHeight(ht_end, v_init, sigma_b)

            # Eq. 5 of the paper
            assert np.isclose(alpha, 3*np.exp(ht_end/HT_NORM_CONST)/(sigma_b*v_init**2), rtol=1e-12)

            v_end.append(alphaBetaVelocity(ht_end, alpha, beta, v_init)/v_init)

        assert abs(v_end[0] - v_end[1]) < 1e-6
        assert v_end_min < v_end[0] < v_end_max



def testEndHeightMinBetaSolvesTheAlphaBetaSolutionAtTheEnd():
    """ Check that the smallest beta of endHeightMinBeta(), 15.1 for a velocity loss of 10% and 5.6 for 20%,
        gives the velocity of that loss at the end with the numerical inversion of the alpha-beta solution.
    """

    for velocity_loss, beta_expected in [(0.1, 15.06), (0.2, 5.57)]:

        beta_min = endHeightMinBeta(velocity_loss)
        assert abs(beta_min - beta_expected) < 0.01

        alpha = np.exp(60e3/HT_NORM_CONST)/(2*beta_min)
        assert abs(alphaBetaVelocity(60e3, alpha, beta_min, 1.0) - (1.0 - velocity_loss)) < 1e-5



def testEndHeightEstimateWarnsThatAChondriticSigmaBDecelerates():
    """ Check that for a fireball at 20 km/s which loses 0.1% of its velocity, the CLI estimate from the
        height of the end with a chondritic sigma_b of 0.025 kg/MJ warns that its model loses over 40% of
        the velocity by the end, and that with 0.5 kg/MJ (beta = 33) it does not warn.
    """

    # Build a synthetic fireball which barely decelerates
    meteor = DragMeteor(20000.0, 90.0, 45.0, 0.0005, 0.0005, 2.0, 4.5, ground_drag=True)
    traj = observeMeteor(meteor, noise=0.0, fps=10.0)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    with tempfile.TemporaryDirectory() as tmp_dir:

        savePickle(traj, tmp_dir, 'minimal_deceleration.pickle')
        pkl_path = os.path.join(tmp_dir, 'minimal_deceleration.pickle')

        outputs = {}
        for sigma_b in ['0.025', '0.5']:
            result = subprocess.run([sys.executable, '-m', 'wmpl.Utils.AlphaBeta', pkl_path, '--hideplots', \
                '--sigmab', sigma_b], capture_output=True, text=True, timeout=300)
            assert result.returncode == 0, result.stderr
            outputs[sigma_b] = result.stdout

    # Velocity lost by the model of the estimate by the last point
    pat = r"Velocity lost by this model by the last point = ([\d.]+)% \(fit ([\d.]+)%\)"
    loss = {sigma_b: re.search(pat, stdout) for sigma_b, stdout in outputs.items()}
    assert (loss['0.025'] is not None) and (loss['0.5'] is not None)
    assert float(loss['0.025'].group(2)) < 1.0

    # The chondritic sigma_b gives a model which decelerates, and a warning
    assert float(loss['0.025'].group(1)) > 40.0
    assert "These alpha and beta are not consistent with the fireball" in outputs['0.025']

    # The large sigma_b gives a model which barely decelerates, and no warning
    assert float(loss['0.5'].group(1)) < 10.0
    assert "These alpha and beta are not consistent with the fireball" not in outputs['0.5']



if __name__ == "__main__":

    testEndHeightModelDeceleratesUnlessBetaIsLarge()
    testEndHeightMinBetaSolvesTheAlphaBetaSolutionAtTheEnd()
    testEndHeightEstimateWarnsThatAChondriticSigmaBDecelerates()
    print("All tests passed.")
