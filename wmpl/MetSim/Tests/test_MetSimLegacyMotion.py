""" Tests of the motion in the MetSim model of Campbell-Brown and Koschny (2004), MetSim.py.

The model integrates the vertical and horizontal components of the velocity in the frame of the local
vertical, which turns as the meteoroid moves around the Earth. Without the atmosphere, the height must follow
the motion under the central gravity of the Earth.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimLegacyMotion.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np
import pytest
import scipy.integrate

import wmpl.MetSim.MetSim as MetSim



def centralGravityHeights(h_init, v_init, zenith_angle, time_data):
    """ Integrate the motion under the central gravity of the Earth in an inertial frame, in the plane of the
        path.

    Arguments:
        h_init: [float] Initial height (m).
        v_init: [float] Initial speed (m/s).
        zenith_angle: [float] Initial zenith angle (rad).
        time_data: [ndarray] Times at which the heights are computed (s).

    Return:
        [ndarray] Heights at the given times (m).
    """

    r_earth = MetSim.R_EARTH
    gm = MetSim.g0*r_earth**2

    def derivatives(t, state):

        x, y, vx, vy = state
        r = np.hypot(x, y)

        return [vx, vy, -gm*x/r**3, -gm*y/r**3]

    state_init = [0.0, r_earth + h_init, v_init*np.sin(zenith_angle), -v_init*np.cos(zenith_angle)]
    sol = scipy.integrate.solve_ivp(derivatives, (0, time_data[-1]), state_init, t_eval=time_data, \
        rtol=1e-11, atol=1e-6)

    return np.hypot(sol.y[0], sol.y[1]) - r_earth



@pytest.mark.parametrize('zenith_angle', [20.0, 45.0, 75.0])
def testMotionWithoutAtmosphere(zenith_angle):
    """ Check that without the atmosphere the height follows the central gravity down to 60 km. """

    input_file = os.path.join(os.path.dirname(MetSim.__file__), 'Metsim0001_input.txt')
    met, consts = MetSim.loadInputs(input_file)
    consts.zr = np.radians(zenith_angle)

    frag_list, _ = MetSim.runSimulation(met, consts, no_atmosphere_end_ht=60000)
    results = np.array(frag_list[0].results_list)
    time_data, ht_data = results[:, 0], results[:, 1]

    # Difference from the motion under the central gravity at the same times
    ht_diff = ht_data - centralGravityHeights(met.h_init, met.v_init, consts.zr, time_data)

    print("Flight of {:.1f} s down to {:.1f} km, largest height difference {:.2f} m".format(time_data[-1], \
        ht_data[-1]/1000, np.max(np.abs(ht_diff))))

    assert ht_data[-1] < 61000
    assert np.max(np.abs(ht_diff)) < 5.0
