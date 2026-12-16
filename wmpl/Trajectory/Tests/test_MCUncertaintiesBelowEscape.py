""" Tests of the Monte Carlo uncertainties when some runs are below the escape velocity, so they have no
    geocentric orbit.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MCUncertaintiesBelowEscape.py -v
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Trajectory.Trajectory import calcCovMatrices, calcMCUncertainties, checkMCTrajectories, \
    sampledVelocityBound, sampleMCVelocities
from wmpl.Trajectory.Tests.AggregateTestArchive import solvedTrajectory



def withoutGeocentricOrbit(traj):
    """ Copy of a trajectory whose orbit has no geocentric part, as for a run below the escape velocity.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit.

    Return:
        [Trajectory object] Copy with the geocentric and heliocentric values of the orbit set to None.
    """

    traj_below = copy.deepcopy(traj)
    for name in ["ra_g", "dec_g", "v_g", "L_g", "B_g", "v_h", "L_h", "B_h", "a", "e", "i", "peri", "node", \
        "q", "Q", "Tj"]:
        setattr(traj_below.orbit, name, None)

    return traj_below



def boundRuns(traj, n_runs):
    """ Copies of a trajectory below the escape velocity, with the apparent radiant and the beginning
        shifted a little in each, as Monte Carlo runs of an object bound to the Earth.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit.
        n_runs: [int] Number of copies.

    Return:
        [list] Trajectory objects without a geocentric orbit.
    """

    traj_list = []
    for i in range(n_runs):

        traj_below = withoutGeocentricOrbit(traj)
        traj_below.orbit.last_perihelion = None
        traj_below.orbit.ra += np.radians(0.01*i)
        traj_below.state_vect_mini = traj_below.state_vect_mini + np.array([10.0*i, -5.0*i, 2.0*i**2])
        traj_list.append(traj_below)

    return traj_list



def testRunsWithoutGeocentricOrbitAreLeftOutOfTheOrbitUncertainties(solvedTrajectory):
    """ A run below the escape velocity does not stop the uncertainties, and the orbit uncertainties come
        from the other runs.
    """

    traj_list = [copy.deepcopy(solvedTrajectory) for _ in range(3)]
    traj_list[1].orbit.ra_g += np.radians(0.1)
    traj_list.append(withoutGeocentricOrbit(solvedTrajectory))

    un = calcMCUncertainties(traj_list, solvedTrajectory)

    expected = calcMCUncertainties(traj_list[:3], solvedTrajectory)
    assert np.isclose(un.ra_g, expected.ra_g)
    assert un.ra_g > 0
    assert np.isclose(un.v_init, np.std([traj.v_init for traj in traj_list]))



def testOrbitUncertaintiesAreSkippedWithoutTwoGeocentricOrbits(solvedTrajectory):
    """ With fewer than two runs with a geocentric orbit, the orbit uncertainties are not computed, while
        the others are.
    """

    traj_list = [copy.deepcopy(solvedTrajectory), withoutGeocentricOrbit(solvedTrajectory), \
        withoutGeocentricOrbit(solvedTrajectory)]

    un = calcMCUncertainties(traj_list, solvedTrajectory)

    assert un.ra_g is None
    assert un.v_init is not None



def testRunsBelowEscapeAreKeptOnlyIfTheNominalIsBound(solvedTrajectory):
    """ The runs below the escape velocity are rejected when the nominal solution is unbound, as before, and
        kept when it is bound. Both are counted.
    """

    runs = [copy.deepcopy(solvedTrajectory), withoutGeocentricOrbit(solvedTrajectory), \
        withoutGeocentricOrbit(solvedTrajectory)]

    counts = {'runs': 0, 'bound': 0, 'bound_no_pre_atm': 0}
    kept = checkMCTrajectories(runs, counts=counts)
    assert kept == [runs[0]]
    assert counts == {'runs': 3, 'bound': 2, 'bound_no_pre_atm': 2}

    kept = checkMCTrajectories(runs, nominal_bound=True)
    assert kept == runs



def testBoundRunsAreCountedBySampledVelocitiesBeforeTheyAreFiltered(solvedTrajectory):
    """ When the velocities are sampled, a run is counted by a velocity drawn within its direct-fit
        uncertainty, also if it is then rejected for being below the escape velocity.
    """

    # A run with a geocentric orbit whose sampled velocity is far below the escape velocity
    traj_slow = copy.deepcopy(solvedTrajectory)
    traj_slow.v_init = 5000.0
    traj_slow.v_init_stddev = 1.0

    # A run below the escape velocity whose sampled velocity is far above it
    traj_fast = withoutGeocentricOrbit(solvedTrajectory)
    traj_fast.v_init_stddev = 1.0

    counts = {'runs': 0, 'bound': 0, 'bound_no_pre_atm': 0}
    kept = checkMCTrajectories([traj_slow, traj_fast], counts=counts, sample_rng=np.random.default_rng(0))

    assert kept == [traj_slow]
    assert counts == {'runs': 2, 'bound': 1, 'bound_no_pre_atm': 1}
    assert sampledVelocityBound(traj_slow, np.random.default_rng(0)) == (True, True)
    assert sampledVelocityBound(traj_fast, np.random.default_rng(0)) == (False, False)



def testBoundDrawsAreAlsoCountedWithoutThePreAtmosphericCorrection(solvedTrajectory):
    """ A draw lifted above the escape velocity only by the pre-atmospheric correction is counted as bound
        without the correction, which the gate after the Monte Carlo runs may revoke.
    """

    # Escape velocity at the reference point of the trajectory
    v_esc = solvedTrajectory.orbit.v_esc

    traj_corr = copy.deepcopy(solvedTrajectory)
    traj_corr.v_init = v_esc - 20.0
    traj_corr.v_init_stddev = 0.1
    traj_corr.dv_pre_atm = 40.0
    traj_corr.orbit_los_success = False

    assert sampledVelocityBound(traj_corr, np.random.default_rng(0)) == (False, True)

    counts = {'runs': 0, 'bound': 0, 'bound_no_pre_atm': 0}
    checkMCTrajectories([traj_corr], counts=counts, sample_rng=np.random.default_rng(0))
    assert counts == {'runs': 1, 'bound': 0, 'bound_no_pre_atm': 1}



def testSampledVelocitiesOfABoundObjectAreNotTruncated(solvedTrajectory):
    """ For an object bound to the Earth, a velocity drawn below the escape velocity is kept also for a run
        with a geocentric orbit, while for an unbound one it is drawn again.
    """

    traj_slow = copy.deepcopy(solvedTrajectory)
    traj_slow.v_init = 5000.0
    traj_slow.v_init_stddev = 1.0

    np.random.seed(0)
    sampled = sampleMCVelocities([traj_slow], nominal_bound=True)[0]
    assert sampled.orbit.isBound()
    assert abs(sampled.v_init - 5000.0) < 10.0

    np.random.seed(0)
    sampled = sampleMCVelocities([traj_slow])[0]
    assert sampled.orbit.ra_g is not None
    assert sampled.v_init == 5000.0



def testApparentUncertaintiesOfAnObjectBoundToTheEarth(solvedTrajectory):
    """ The uncertainties of the apparent radiant of an object bound to the Earth come from all runs, while
        those of the orbit are not computed.
    """

    traj_list = boundRuns(solvedTrajectory, 3)

    un = calcMCUncertainties(traj_list, traj_list[0], nominal_bound=True)

    assert un.ra > 0
    assert un.v_inf is not None
    assert un.ra_g is None

    # Without the nominal solution bound, the apparent radiant needs runs with a geocentric orbit
    assert calcMCUncertainties(traj_list, traj_list[0]).ra is None



def testStateVectorCovarianceOfAnObjectBoundToTheEarth(solvedTrajectory):
    """ The state vector covariance of an object bound to the Earth comes from all runs, and the orbital
        covariance is not computed.
    """

    traj_list = boundRuns(solvedTrajectory, 3)

    orbit_cov, state_vect_cov = calcCovMatrices(traj_list, nominal_bound=True)

    assert np.all(orbit_cov == -1)
    assert np.all(np.isfinite(state_vect_cov))
    assert state_vect_cov[0, 0] > 0

    # Without the nominal solution bound, the runs without an orbit give no covariance
    _, state_vect_cov = calcCovMatrices(traj_list)
    assert np.all(state_vect_cov == -1)
