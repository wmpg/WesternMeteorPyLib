""" Tests of the shape change coefficient of MetSim.

The cross-section of the main fragment and the fragments goes as m^mu, where the shape change coefficient mu
is 0 when the cross-section is kept and MetSim's 2/3 when the shape is kept, from the mass of the fragment at
its birth. The grains keep the shape. The tests check that a single body follows the equations of motion with
mu = 0 and 1/3, that the grains keep the shape, and that the fragmentation entries keep the shape of the main
fragment, so that a small release of mass does not change its light.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimShapeChange.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry
from wmpl.MetSim.Tests.DefaultFragment import initFragment
from wmpl.MetSim.Tests.test_MetSimGravityDrop import bodyConstants, compareWithMotion



def testShapeChangeFollowsTheEquationsOfMotion():
    """ Check a 1 g meteor at 30 km/s which keeps its cross-section or changes it halfway, and which ends
        at least 3 km higher than with the shape kept.
    """

    end_heights = []
    for shape_change_coeff in [0.0, 1/3.0, 2/3.0]:

        const = bodyConstants(1e-3, 30000.0, 45.0, 30000.0)
        const.sigma = 0.01/1e6
        const.shape_change_coeff = shape_change_coeff

        dh_time, dh_length, dv_time = compareWithMotion(const, fractions=(0.25, 0.5, 0.75, 0.9, 1.0))

        print("Shape change coefficient: {:.3f}".format(shape_change_coeff))
        print("Height differences at the same time (m):", dh_time)
        print("Speed differences (m/s):", dv_time)

        assert np.all(np.abs(dh_time) < 0.5)
        assert np.all(np.abs(dh_length) < 0.5)
        assert np.all(np.abs(dv_time) < 1.0)

        # Height at which the meteor ends
        _, results_list, _ = MetSimErosion.runSimulation(const)
        end_heights.append(results_list[-1][17])

    # The more of its cross-section the meteor keeps, the higher it ends
    assert end_heights[0] > end_heights[1] + 3000.0
    assert end_heights[1] > end_heights[2] + 3000.0



def testGrainsKeepTheShape():
    """ Check that a grain which has lost half of its mass is not slowed down more when the cross-section is
        kept, and that a fragment is.
    """

    steps = {}
    for grain in [True, False]:
        for shape_change_coeff in [0.0, 2/3.0]:

            # A fragment which had the shape of the shape factor at twice its mass
            frag, const = initFragment(MetSimErosion)
            frag.grain = grain
            frag.m_shape = 2*frag.m
            const.shape_change_coeff = shape_change_coeff

            # Take one time step
            MetSimErosion.ablateAll([frag], const)
            steps[(grain, shape_change_coeff)] = (frag.m, frag.v)

    assert steps[(True, 0.0)] == steps[(True, 2/3.0)]
    assert steps[(False, 0.0)][1] < steps[(False, 2/3.0)][1]



def testFragmentationEntriesKeepTheShape():
    """ Check that the fragments of an entry are born with the shape of the shape factor, and that the main
        fragment keeps its shape when an entry takes mass from it or changes its parameters.
    """

    for frag_type in ['M', 'A', 'F', 'EF', 'D']:

        # A main fragment which had the shape of the shape factor at twice its mass
        frag, const = initFragment(MetSimErosion)
        frag.main = True
        frag.m_shape = 2*frag.m

        # An entry above the fragment
        const.fragmentation_entries = [FragmentationEntry(frag_type, 200000.0, 2, 20.0, 0.02e-6, 0.8, \
            0.3e-6, 1e-10, 5e-10, 2.0)]

        frag_children_all = []
        MetSimErosion.applyFragmentationEntries(const, frag, [frag], frag_children_all, 0.0)

        # The fragments and the grains start with the shape of the shape factor
        for frag_child in frag_children_all:
            assert frag_child.m_shape == frag_child.m

        # The main fragment keeps its shape, also if the entry took mass from it
        assert np.isclose(frag.m_shape, 2*frag.m, rtol=1e-12, atol=0)



def testSmallReleaseDoesNotChangeTheLight():
    """ Check that a fragmentation entry which takes 0.01% of the mass does not change the light of the main
        fragment by more than 0.1%, also if the cross-section is kept.
    """

    for shape_change_coeff in [0.0, 1/3.0, 2/3.0]:

        luminosity = []
        for entries in [[], [FragmentationEntry("F", 50000.0, 1, 0.01, None, None, None, None, None, None)]]:

            const = bodyConstants(1.0, 18000.0, 45.0, 30000.0)
            const.sigma = 0.03/1e6
            const.shape_change_coeff = shape_change_coeff
            const.fragmentation_on = len(entries) > 0
            const.fragmentation_entries = entries

            _, results_list, _ = MetSimErosion.runSimulation(const)

            # Take the light of the main fragment just below the entry
            luminosity.append([entry[2] for entry in results_list if entry[17] < 50000.0][2])

        assert np.isclose(luminosity[1], luminosity[0], rtol=1e-3, atol=0), shape_change_coeff



def testOldPicklesHaveTheShapeAtTheirMass():
    """ Check that a fragment pickled without m_shape has the shape of the shape factor at its present
        mass, as an older version of wmpl kept the shape.
    """

    # State of a fragment which lost half of its mass, without m_shape
    frag, _ = initFragment(MetSimErosion)
    frag.m = frag.m/2
    state = frag.toDict()
    del state['m_shape']

    # Load the fragment from the state
    frag_loaded = MetSimErosion.Fragment()
    frag_loaded.__setstate__(state)

    assert frag_loaded.m_shape == frag.m



if __name__ == "__main__":

    testShapeChangeFollowsTheEquationsOfMotion()
    testGrainsKeepTheShape()
    testFragmentationEntriesKeepTheShape()
    testSmallReleaseDoesNotChangeTheLight()
    testOldPicklesHaveTheShapeAtTheirMass()

    print('All tests passed.')
