""" Tests of the choice of the leading fragment of MetSim.

An eroding fragment which ends releases the fractions of a grain left in its mass bins, as fragments which
stand for less than one grain, at its own position and speed. The tests check that:
    - the leading fragment is the front-most of the fragments which stand for at least one whole grain, and
        there is none if only fractions of a grain fly,
    - while the main fragment flies, the leading fragment is the front-most of all fragments, as before the
        fractions of a grain were left out.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimLeadingFragment.py -v
"""

from __future__ import print_function, division, absolute_import

import pytest

import wmpl.MetSim.MetSimErosion as MetSimErosion


# Initial masses (kg), speeds (m/s) and the disruption of the meteoroids in which a fraction of a grain is
#   front-most after the main fragment ends
FRACTION_CASES = [(1e-5, 30000.0, False), (1e-5, 30000.0, True), (1e-3, 20000.0, False)]



def erodingConstants(m_init, v_init, disruption_on):
    """ Make the default eroding constants with the given initial mass and speed.

    Arguments:
        m_init: [float] Initial mass (kg).
        v_init: [float] Initial speed (m/s).
        disruption_on: [bool] Disrupt the main fragment at the compressive strength.

    Return:
        const: [Constants object] Constants of the meteoroid.
    """

    const = MetSimErosion.Constants()
    const.erosion_on = True
    const.m_init = m_init
    const.v_init = v_init
    const.disruption_on = disruption_on

    return const



def runAndTrackLeader(const):
    """ Run the simulation and keep, for every time step, the leading fragment it gave and the front-most of
        the fragments which were active at the start of the step.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        steps: [list] For every step, a tuple of the height, length and velocity of the leading fragment
            (None if there is none), the same of the front-most of the fragments active at the start of the
            step and of the front-most of those which stand for at least one whole grain, and whether the
            main fragment was active at the start of the step.
    """

    steps = []

    ablate_all = MetSimErosion.ablateAll

    def ablateAll(fragments, const, *args, **kwargs):

        # Take the fragments active at the start of the step, which are the candidates for the leader
        active = [frag for frag in fragments if frag.active]
        main_active = any([frag.main for frag in active])

        results = ablate_all(fragments, const, *args, **kwargs)

        # Take the front-most fragments at the end of the step, as the fragments move on in the next steps
        whole = [frag for frag in active if frag.n_grains >= 1]
        steps.append((tuple(results[12:15]), frontMost(active), frontMost(whole), main_active))

        return results

    MetSimErosion.ablateAll = ablateAll

    try:
        MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.ablateAll = ablate_all

    return steps



def frontMost(fragments):
    """ Return the height, length and velocity of the first of the front-most fragments, or None for all of
        them if there are no fragments.

    Arguments:
        fragments: [list] Fragments.

    Return:
        (h, length, v): [tuple] Height (m), length (m) and velocity (m/s) of the front-most fragment.
    """

    if not len(fragments):
        return None, None, None

    frag = max(fragments, key=lambda x: x.length)

    return frag.h, frag.length, frag.v



@pytest.mark.parametrize('m_init, v_init, disruption_on', FRACTION_CASES)
def testLeadingFragmentStandsForAWholeGrain(m_init, v_init, disruption_on):
    """ Check that the leading fragment is the front-most of the fragments which stand for at least one
        whole grain, also when a fraction of a grain is ahead of them.
    """

    steps = runAndTrackLeader(erodingConstants(m_init, v_init, disruption_on))

    fraction_ahead_steps = 0
    for leader, front_all, front_whole, _ in steps:

        # The leader is the front-most of the fragments of at least one whole grain
        assert leader == front_whole

        # Count the steps on which a fraction of a grain is ahead of all whole grains
        if front_all != front_whole:
            fraction_ahead_steps += 1

    # The meteoroid must have fractions of a grain ahead, otherwise the test does not check the rule
    assert fraction_ahead_steps > 0



@pytest.mark.parametrize('m_init, v_init, disruption_on', FRACTION_CASES)
def testLeadingFragmentWhileTheMainFragmentFlies(m_init, v_init, disruption_on):
    """ Check that while the main fragment flies, the leading fragment is the front-most of all fragments,
        so the simulation is the same as before the fractions of a grain were left out.
    """

    steps = runAndTrackLeader(erodingConstants(m_init, v_init, disruption_on))

    main_steps = 0
    for leader, front_all, _, main_active in steps:
        if main_active:
            assert leader == front_all
            main_steps += 1

    # The main fragment must end before the last step
    assert 0 < main_steps < len(steps)
