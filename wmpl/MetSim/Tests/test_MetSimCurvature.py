""" Tests of the direction of the velocity in MetSim along the curvature of the Earth.

MetSim takes the height of a fragment from a straight line in space, so the local zenith angle of the path
grows as the fragment moves on, and the path becomes horizontal at its lowest point and then climbs. The
vertical and horizontal components of the velocity must follow the same turn of the local vertical. A grazing
fragment which passes its lowest point keeps ablating while it climbs, and it leaves the simulation when it
climbs above the beginning height.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimCurvature.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.MetSim.MetSimErosion import Constants, runSimulation



def bodyConstants(zenith_angle):
    """ Make the constants of a 10 kg body at 20 km/s without erosion and fragmentation.

    Arguments:
        zenith_angle: [float] Zenith angle of the path at the beginning (deg).

    Return:
        const: [Constants object] Constants of the body.
    """

    const = Constants()

    const.m_init = 10.0
    const.v_init = 20000.0
    const.zenith_angle = np.radians(zenith_angle)
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = False

    return const



def pathZenithAngle(const, frag):
    """ Compute the local zenith angle of the straight path at the position of the fragment.

    Arguments:
        const: [Constants object] Constants of the simulation.
        frag: [Fragment object] Fragment at the end of the simulation.

    Return:
        [float] Local zenith angle of the straight path (deg).
    """

    r_path = frag.h + frag.h_grav_drop_total + const.r_earth
    cos_z = ((const.h_init + const.r_earth)*np.cos(const.zenith_angle) - frag.length)/r_path

    return np.degrees(np.arccos(cos_z))



@pytest.mark.parametrize('zenith_angle', [20.0, 45.0, 70.0])
def testVelocityFollowsThePath(zenith_angle):
    """ Check that the velocity points along the straight path at the end of the flight, after the local
        vertical has turned by 0.4 to 3 deg.
    """

    const = bodyConstants(zenith_angle)
    frag, _, _ = runSimulation(const, compute_wake=False)

    # Zenith angle of the velocity, from its vertical and horizontal components
    z_velocity = np.degrees(np.arctan2(frag.vh, -frag.vv))
    z_path = pathZenithAngle(const, frag)

    print("Zenith angle at the beginning {:.2f} deg, of the path at the end {:.5f} deg, of the velocity " \
        "{:.5f} deg".format(zenith_angle, z_path, z_velocity))

    assert z_path - zenith_angle > 0.3
    assert abs(z_velocity - z_path) < 1e-4



@pytest.mark.parametrize('zenith_angle', [84.0, 86.0, 88.0])
def testGrazingBodyLeavesTheAtmosphere(zenith_angle):
    """ Check that a grazing body keeps ablating after its lowest point, climbs, and stops when it climbs
        above the beginning height, with the velocity pointing up along the path.
    """

    const = bodyConstants(zenith_angle)
    frag, results_list, _ = runSimulation(const, compute_wake=False)

    # Heights of the main fragment during the flight
    main_heights = np.array(results_list)[:, 17]
    i_lowest = np.argmin(main_heights)

    print("Lowest height {:.1f} km, last height {:.3f} km, speed {:.0f} m/s, mass {:.3f} kg".format( \
        main_heights[i_lowest]/1000, frag.h/1000, frag.v, frag.m))

    # The body climbs after its lowest point, which is well below the beginning height
    assert main_heights[i_lowest] < const.h_init - 4000
    assert i_lowest < len(main_heights) - 100

    # It stops within one step above the beginning height, still fast and with its mass
    assert not frag.active
    assert const.h_init < frag.h < const.h_init + const.v_init*const.dt
    assert frag.v > const.v_kill
    assert frag.m > 0.99*const.m_init

    # Its velocity points up along the path
    assert frag.vv > 0
    assert abs(np.degrees(np.arctan2(frag.vh, -frag.vv)) - pathZenithAngle(const, frag)) < 1e-4
