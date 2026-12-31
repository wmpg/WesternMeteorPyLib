""" Tests of the dynamic pressure of the fragments in MetSim.

The dynamic pressure at the end of a time step is computed from the air density at the height and the speed
at the end of the step, so that the fragmentation entries record it at their heights and the disruption
happens less than one step after the dynamic pressure exceeds the compressive strength.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimDynamicPressure.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import copy
import io

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults
from wmpl.MetSim.Tests.test_MetSimFragmentationParent import fragmentingConstants
from wmpl.MetSim.Tests.test_MetSimLoopReference import tableConstants



def runResults(const):
    """ Run the simulation without printing.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        [SimulationResults object] Results of the simulation.
    """

    with contextlib.redirect_stdout(io.StringIO()):
        frag_main, results_list, wake_results = MetSimErosion.runSimulation(const, compute_wake=False)

    return SimulationResults(const, frag_main, results_list, wake_results)



def testDynamicPressureAtTheEndOfTheStep():
    """ Check that the dynamic pressure of the main and of the leading fragment is the air density times the
        speed squared at the height and the speed of the same time step, with the density polynomial and the
        table.
    """

    const_poly = fragmentingConstants([FragmentationEntry("F", 50000.0, 2, 20.0, None, None, None, None, \
        None, None)])

    for const in (const_poly, tableConstants(copy.deepcopy(const_poly))):

        sr = runResults(const)

        for ht_arr, vel_arr, dyn_press_arr in ((sr.main_height_arr, sr.main_vel_arr, sr.main_dyn_press_arr), \
            (sr.leading_frag_height_arr, sr.leading_frag_vel_arr, sr.leading_frag_dyn_press_arr)):

            ht_arr, vel_arr, dyn_press_arr = [np.array(arr, dtype=np.float64) for arr in (ht_arr, vel_arr, \
                dyn_press_arr)]

            # Take the steps in which the fragment moves
            mask = np.isfinite(ht_arr) & np.isfinite(vel_arr) & (ht_arr > 0) & (vel_arr > 0)
            assert np.count_nonzero(mask) > 100

            rho_arr = np.array([MetSimErosion.atmDensity(ht, const) for ht in ht_arr[mask]])
            assert np.allclose(dyn_press_arr[mask], rho_arr*vel_arr[mask]**2, rtol=1e-12, atol=0)



def testFragmentationEntryRecordsThePressureAtItsHeight():
    """ Check that a fragmentation entry records the dynamic pressure at its height, where the time step ends.
    """

    const = fragmentingConstants([FragmentationEntry("F", 50000.0, 2, 20.0, None, None, None, None, \
        None, None)])
    runResults(const)
    frag_entry = const.fragmentation_entries[0]

    dyn_press = MetSimErosion.atmDensity(frag_entry.height, const)*frag_entry.velocity**2
    assert abs(frag_entry.dyn_pressure/dyn_press - 1) < 1e-6



def testDisruptionInTheFirstStepAboveTheStrength():
    """ Check that the disruption happens at the end of the first time step at which the air density times the
        speed squared exceeds the compressive strength, with the density polynomial and the table.
    """

    const_poly = fragmentingConstants([])
    const_poly.fragmentation_on = False
    const_poly.disruption_on = True

    for strength in (2e5, 1e6, 3e6):
        for const in (copy.deepcopy(const_poly), tableConstants(copy.deepcopy(const_poly))):

            const.compressive_strength = strength
            sr = runResults(const)
            assert const.disruption_height is not None

            ht_arr = np.array(sr.main_height_arr, dtype=np.float64)
            vel_arr = np.array(sr.main_vel_arr, dtype=np.float64)

            # Find the step at the end of which the main fragment disrupted
            i = np.flatnonzero(ht_arr == const.disruption_height)[0]

            dyn_press_before, dyn_press_at = [MetSimErosion.atmDensity(ht_arr[j], const)*vel_arr[j]**2 \
                for j in (i - 1, i)]
            assert dyn_press_before <= strength < dyn_press_at
