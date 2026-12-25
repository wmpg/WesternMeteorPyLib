""" Tests of the end of an eroding fragment and of the choice of the leading fragment of MetSim.

An eroding fragment which ends releases the fractions of a grain left in its mass bins at its own position and
speed. The tests check that:
    - the fractions are released as whole grains, with the fraction of a grain moved to the next smaller bin,
        and only what is left after the smallest bin as a fraction of the smallest grain, so that the mass is
        kept,
    - the leading fragment is the front-most of the fragments which stand for at least one whole grain, or
        the front-most fraction of a grain if only fractions fly,
    - the leading fragment stays in front when the main fragment ends,
    - while the main fragment flies, the leading fragment is the front-most of all fragments.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimLeadingFragment.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.Tests.DefaultFragment import initFragment


# Initial masses (kg), speeds (m/s) and the disruption of the eroding meteoroids
EROSION_CASES = [(1e-5, 30000.0, False), (1e-5, 30000.0, True), (1e-3, 20000.0, False)]

# Initial mass (kg) and speed (m/s) of an eroding meteoroid with one mass bin of grains, of which only a
#   fraction of a grain is left at the end
SINGLE_BIN_CASE = (1e-6, 40000.0)

# Number of time steps after the end of the main fragment in which the leading fragment has to move forward
STEPS_AFTER_MAIN_END = 10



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



def releaseAndCheck(const, frag, release):
    """ Release the grains left in the mass bins of an eroding fragment and check that they are whole grains,
        except at most one fraction of the smallest grain, which together have the mass of the bins.

    Arguments:
        const: [Constants object] Constants of the meteoroid.
        frag: [Fragment object] Eroding fragment with grains in its mass bins.
        release: [function] Function which releases the grains, releaseGrainRemainder.

    Return:
        frag_children: [list] Released grains.
    """

    # Take the mass of the smallest grain and the mass in the bins before they are released
    _, _, mass_max, _, bins_per_10mass = frag.erosion_bin_params
    m_grain_min = mass_max*(10**(-1.0/bins_per_10mass))**(len(frag.erosion_bin_counts) - 1)
    bin_mass = MetSimErosion.erosionBinMass(frag)

    frag_children = release(const, frag)

    # The released grains are whole, except at most one fraction of the smallest grain
    fractions = [frag_child for frag_child in frag_children if frag_child.n_grains < 1]
    assert len(fractions) <= 1
    assert all([frag_child.m == pytest.approx(m_grain_min, rel=1e-12) for frag_child in fractions])
    assert all([frag_child.n_grains == int(frag_child.n_grains) for frag_child in frag_children \
        if frag_child.n_grains >= 1])

    # The released grains have the mass of the bins
    released_mass = sum([frag_child.n_grains*frag_child.m for frag_child in frag_children])
    assert released_mass == pytest.approx(bin_mass, rel=1e-12)

    return frag_children



def runAndCheckReleases(const):
    """ Run the simulation and check every release of the grains left in the mass bins of a fragment.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        n_whole: [int] Number of whole grains released from the mass bins.
    """

    n_whole = [0]

    release_grain_remainder = MetSimErosion.releaseGrainRemainder

    def releaseGrainRemainder(const, frag):

        if frag.erosion_bin_counts is None:
            return release_grain_remainder(const, frag)

        frag_children = releaseAndCheck(const, frag, release_grain_remainder)
        n_whole[0] += sum([frag_child.n_grains for frag_child in frag_children if frag_child.n_grains >= 1])

        return frag_children

    MetSimErosion.releaseGrainRemainder = releaseGrainRemainder

    try:
        MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.releaseGrainRemainder = release_grain_remainder

    return n_whole[0]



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



@pytest.mark.parametrize('n_grains', [1, 5])
def testRemainderIsReleasedAsWholeGrains(n_grains):
    """ Check that the fractions of a grain in the mass bins of a fragment, which stands for one or for
        several fragments, are released as whole grains and one fraction of the smallest grain, with the mass
        of the bins.
    """

    frag, const = initFragment(MetSimErosion)
    frag.n_grains = n_grains

    # Start the mass bins of the fragment, and put a fraction of a grain into every bin
    MetSimErosion.erodeIntoGrains(const, frag, 0.0)
    rng = np.random.default_rng(0)
    frag.erosion_bin_counts = rng.uniform(0.0, 1.0, len(frag.erosion_bin_counts)).tolist()

    frag_children = releaseAndCheck(const, frag, MetSimErosion.releaseGrainRemainder)

    # The fractions add up to whole grains, and the bins are emptied
    assert any([frag_child.n_grains >= 1 for frag_child in frag_children])
    assert frag.erosion_bin_counts is None



@pytest.mark.parametrize('m_init, v_init, disruption_on', EROSION_CASES)
def testReleasesInASimulationAreWholeGrains(m_init, v_init, disruption_on):
    """ Check that every fragment which ends in a simulation releases the grains left in its mass bins as
        whole grains and at most one fraction of the smallest grain, with the mass of the bins.
    """

    n_whole = runAndCheckReleases(erodingConstants(m_init, v_init, disruption_on))

    assert n_whole > 0



@pytest.mark.parametrize('m_init, v_init, disruption_on', EROSION_CASES)
def testLeadingFragmentStandsForAWholeGrain(m_init, v_init, disruption_on):
    """ Check that the leading fragment is the front-most of the fragments which stand for at least one
        whole grain, or of all fragments if none does.
    """

    steps = runAndTrackLeader(erodingConstants(m_init, v_init, disruption_on))

    for leader, front_all, front_whole, _ in steps:
        if front_whole[0] is None:
            assert leader == front_all
        else:
            assert leader == front_whole



def testOnlyAFractionOfAGrainLeft():
    """ Check that the front-most fraction of a grain leads when only fractions of a grain fly, so that
        there is a leading fragment on every step.
    """

    # Make the grains of one mass bin, so that what is left in the bin at the end is a fraction of a grain
    const = erodingConstants(SINGLE_BIN_CASE[0], SINGLE_BIN_CASE[1], False)
    const.erosion_mass_min = 0.8*const.erosion_mass_max

    steps = runAndTrackLeader(const)

    # Take the steps on which no fragment stands for a whole grain
    fraction_steps = [(leader, front_all) for leader, front_all, front_whole, _ in steps \
        if front_whole[0] is None]

    assert len(fraction_steps) > 0
    assert all([leader == front_all for leader, front_all in fraction_steps])
    assert all([leader[0] is not None for leader, _, _, _ in steps])



def testLeadingFragmentAmongFractions():
    """ Check that the leading fragment among fractions of a grain is the one at which the grains counted from
        the front reach a whole one.
    """

    # Make fragments which stand for fractions of a grain, in a mixed order along the path
    fragments = []
    for length, n_grains in [(100.0, 0.5), (400.0, 0.3), (200.0, 0.5), (300.0, 0.4)]:
        frag, _ = initFragment(MetSimErosion)
        frag.length = length
        frag.n_grains = n_grains
        fragments.append(frag)

    # The count from the front is 0.3, 0.7 and 1.2 grains
    assert MetSimErosion.leadingOfFractions(fragments).length == 200.0

    # Two fragments have less than one grain
    assert MetSimErosion.leadingOfFractions(fragments[:2]) is None



@pytest.mark.parametrize('m_init, v_init, disruption_on', EROSION_CASES)
def testLeadingFragmentStaysInFrontWhenTheMainFragmentEnds(m_init, v_init, disruption_on):
    """ Check that the leading fragment moves forward through the end of the main fragment, as the grains
        released at its end are at its position and speed.
    """

    steps = runAndTrackLeader(erodingConstants(m_init, v_init, disruption_on))

    # Take the steps up to a few after the end of the main fragment
    main_steps = sum([main_active for _, _, _, main_active in steps])
    lengths = [leader[1] for leader, _, _, _ in steps[:main_steps + STEPS_AFTER_MAIN_END]]

    assert None not in lengths
    assert np.all(np.diff(lengths) > 0)



@pytest.mark.parametrize('m_init, v_init, disruption_on', EROSION_CASES)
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
