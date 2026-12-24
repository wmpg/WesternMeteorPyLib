""" Tests of the heights at which a fragment changes within a time step.

The time step in which a fragment passes the start or the change of the erosion, or the height of a
fragmentation entry, is taken in parts which end at these heights, so that a simulation is a smooth function
of the heights and does not depend on the time step. The grains are released in the middle of the step, and
the light of all fragments is in the light curves and in the wake.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimReleaseHeights.py -v
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults
from wmpl.MetSim.Tests.test_MetSimFragmentationParent import fragmentingConstants, runAndTrackEntries
from wmpl.MetSim.Tests.test_MetSimLoopReference import tableConstants


# Largest distance from a height at which a part of a step may end (m)
HEIGHT_TOLERANCE = 0.2



def erodingConstants():
    """ Make the constants of a fireball which erodes from 60 km, with a change of the erosion at 50 km.

    Return:
        const: [Constants object] Constants of the fireball.
    """

    const = fragmentingConstants([])
    const.fragmentation_on = False
    const.erosion_on = True
    const.erosion_height_start = 60000.0
    const.erosion_height_change = 50000.0
    const.erosion_coeff = 0.01/1e6
    const.erosion_coeff_change = 0.02/1e6
    const.erosion_mass_index = 2.0
    const.erosion_mass_min = 1e-5
    const.erosion_mass_max = 1e-3

    return const



def runAndTrackParts(const):
    """ Run the simulation and track the parts of the time steps.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        (results_list, parts):
            - results_list: [list] Results of every time step.
            - parts: [ndarray] Length of every part of a step (s), the time (s) and the height of the main
                fragment (m) at its end.
    """

    parts = []
    ablate_all_cy = MetSimErosion.ablateAllCy

    def ablateAllCy(fragments, const, dt, *args):
        results = ablate_all_cy(fragments, const, dt, *args)
        parts.append((dt, const.total_time, results[18]))
        return results

    MetSimErosion.ablateAllCy = ablateAllCy

    try:
        _, results_list, _ = MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.ablateAllCy = ablate_all_cy

    return results_list, np.array(parts)



def testPartEndsAtTheHeights():
    """ Check that a part of a step ends just below the start and the change of the erosion and every entry,
        at different time steps and for both models of the atmosphere.
    """

    for dt in [0.002, 0.005, 0.04]:
        for use_table in [False, True]:

            # Fragment the eroding fireball at irregular heights, two of them within one step
            const = erodingConstants()
            const.dt = dt
            const.fragmentation_on = True
            const.fragmentation_entries = [ \
                FragmentationEntry("F", 55123.4, 1, 10.0, None, None, None, None, None, None), \
                FragmentationEntry("EF", 52654.3, 1, 10.0, None, None, 0.1e-6, 1e-5, 1e-3, 2.0), \
                FragmentationEntry("M", 48001.2, None, None, 0.01e-6, 0.9, None, None, None, None), \
                FragmentationEntry("D", 47999.9, None, 10.0, None, None, None, 1e-5, 1e-3, 2.0)]

            if use_table:
                const = tableConstants(const)

            _, parts = runAndTrackParts(const)

            heights = [const.erosion_height_start, const.erosion_height_change] \
                + [frag_entry.height for frag_entry in const.fragmentation_entries]
            for height in heights:
                distance = height - parts[(parts[:, 2] > 0) & (parts[:, 2] < height), 2][0]
                assert distance < HEIGHT_TOLERANCE, (dt, use_table, height)

            # The time of an entry is the end of the part in which it was applied
            for frag_entry in const.fragmentation_entries:
                assert frag_entry.done
                height = parts[parts[:, 1] == frag_entry.time, 2][0]
                assert 0 < frag_entry.height - height < HEIGHT_TOLERANCE



def testPartEndsAtTheHeightsOfAParent():
    """ Check that a part of a step ends at the heights at which the fragments of an entry are fragmented
        again.
    """

    entries = [ \
        FragmentationEntry("F", 60000.0, 2, 30.0, None, None, None, None, None, None, name="G"), \
        FragmentationEntry("F", 48765.4, 1, 50.0, None, None, None, None, None, None, name="H", parent="G"), \
        FragmentationEntry("D", 44321.0, None, 100.0, None, None, None, 1e-5, 1e-3, 2.0, parent="H")]

    const = fragmentingConstants(entries)
    const.dt = 0.02
    _, _, applied = runAndTrackEntries(const)

    # Every fragment is fragmented just below the height of its entry
    heights = {None: 60000.0, 0: 48765.4, 1: 44321.0}
    assert len(applied) > 2
    for frag, height, _, _, _, _ in applied:
        assert 0 < heights[None if frag.main else frag.complex_id] - height < HEIGHT_TOLERANCE



def testPartEndsAtTheHeightsOnTheWayUp():
    """ Check that a part of a step of an earthgrazer ends just above the height of an entry on the way up.
    """

    entries = [FragmentationEntry("F", height, 1, 10.0, None, None, None, None, None, None, \
        upward_only=upward_only) for height, upward_only in [(85000.0, False), (90000.0, True)]]

    # Take an earthgrazer with the lowest point near 80 km
    const = fragmentingConstants(entries)
    const.h_kill = 60000.0
    const.v_init = 20000.0
    const.zenith_angle = np.arcsin((const.r_earth + 80000.0)/(const.r_earth + const.h_init))
    const.dt = 0.05
    _, _, applied = runAndTrackEntries(const)

    assert len(applied) == 2
    assert 0 < 85000.0 - applied[0][1] < HEIGHT_TOLERANCE
    assert 0 < applied[1][1] - 90000.0 < HEIGHT_TOLERANCE



def testPartEndsAtTheHeightsOnAShallowPath():
    """ Check that a part of a step ends just below the heights also on a slow and shallow path, on which
        gravity bends the path as much as the curvature of the Earth.
    """

    # Fragment the fireball at heights where up to half of its descent is due to gravity
    heights = np.arange(90000.0, 55000.0, -3001.0)
    entries = [FragmentationEntry("F", height, 1, 5.0, None, None, None, None, None, None) \
        for height in heights]

    const = fragmentingConstants(entries)
    const.m_init = 100.0
    const.h_kill = 30000.0
    const.v_init = 12000.0
    const.zenith_angle = np.radians(84.0)
    const.len_kill = 2e6
    const.dt = 0.005
    _, _, applied = runAndTrackEntries(const)

    assert len(applied) == len(heights)
    for height, (_, applied_height, _, _, _, _) in zip(heights, applied):
        assert 0 < height - applied_height < 0.01



def testStepsInTheResultsAreEqual():
    """ Check that the results are given after every full time step, that the parts add up to it, and that a
        simulation which passes no such height has only full steps.
    """

    const = erodingConstants()
    results_list, parts = runAndTrackParts(const)

    assert const.dt == 0.005
    assert np.allclose([row[0] for row in results_list], const.dt*np.arange(1, len(results_list) + 1))

    # Each of the two heights splits one step
    assert np.sum(parts[:, 0] < const.dt - 1e-9) == 4
    assert np.isclose(np.sum(parts[:, 0]), results_list[-1][0])

    const.erosion_on = False
    _, parts = runAndTrackParts(const)
    assert np.all(parts[:, 0] == const.dt)



def testLightOfASplitStepIsItsAverage():
    """ Check that a step taken in parts has the average light of the parts, so that a release does not leave
        a spike in the light curve. The entry changes nothing, so the results must be the same as without it.
    """

    # Set the same drag coefficient by an entry
    entries = [FragmentationEntry("M", 50000.0, None, None, None, 1.0, None, None, None, None)]
    const = fragmentingConstants(entries)
    const.gamma = 1.0
    const.dt = 0.02
    results = np.array(runAndTrackParts(const)[0], dtype=np.float64)
    assert entries[0].done

    const.fragmentation_on = False
    results_whole = np.array(runAndTrackParts(const)[0], dtype=np.float64)

    # Compare all but the dynamic pressure, which is taken at the beginning of a step or its part
    columns = [i for i in range(results.shape[1]) if i not in (14, 20)]
    assert np.allclose(results[:, columns], results_whole[:, columns], rtol=1e-4, atol=1e-9)



def lightAtTimes(const, time_data):
    """ Simulate the meteoroid and take the light radiated until the given times.

    Arguments:
        const: [Constants object] Constants, which are not changed.
        time_data: [ndarray] Times from the beginning of the simulation (s).

    Return:
        [ndarray] Radiated energy (J).
    """

    _, results_list, _ = MetSimErosion.runSimulation(copy.deepcopy(const))
    time_arr = np.array([0.0] + [row[0] for row in results_list])
    lum_arr = np.array([row[1] for row in results_list])

    return np.interp(time_data, time_arr, np.append(0.0, np.cumsum(lum_arr*np.diff(time_arr))))



def testLightIsSmoothInTheHeights():
    """ Check that the light changes evenly when the height of a fragmentation is moved in steps which are
        much shorter than the path in a time step.
    """

    time_data = np.arange(3.0, 6.0, 0.1)
    energies = []
    for shift in np.arange(0.0, 200.0, 20.0):

        const = fragmentingConstants([FragmentationEntry("EF", 50000.0 + shift, 1, 30.0, None, None, 0.3e-6, \
            1e-5, 1e-3, 2.0)])
        const.dt = 0.02

        energies.append(lightAtTimes(const, time_data))

    # Take the changes of the light at the time at which it changes the most
    changes = np.diff(energies, axis=0)
    changes = changes[:, np.argmax(np.abs(np.sum(changes, axis=0)))]

    # Without the shorter steps, the light would change only once in about 13 shifts
    assert np.max(np.abs(changes)) < 1.5*np.min(np.abs(changes))



def testReleaseDoesNotDependOnTheTimeStep():
    """ Check that a fragmentation happens at the same time, speed and mass with a long and a short time step.
    """

    const = fragmentingConstants([FragmentationEntry("EF", 50000.0, 1, 30.0, None, None, 0.3e-6, 1e-5, 1e-3, \
        2.0)])

    releases = []
    for dt in [0.04, 0.001]:

        const.dt = dt
        MetSimErosion.runSimulation(const)

        frag_entry = const.fragmentation_entries[0]
        releases.append([frag_entry.time, frag_entry.velocity, frag_entry.parent_mass])

    # Compare the time to 0.1 ms, and the speed and the mass to 1 part in 10^5
    assert abs(releases[0][0] - releases[1][0]) < 1e-4
    assert np.allclose(releases[0][1:], releases[1][1:], rtol=1e-5)



def testLightOfErodedGrainsIsNotLate():
    """ Check that the light which an eroding meteoroid gives until any time does not depend on the time step,
        as the grains are released in the middle of the step in which they erode.
    """

    energy_list = []
    time_data = np.arange(0, 12, 0.01)

    for dt in [0.01, 0.001]:

        const = erodingConstants()
        const.dt = dt
        _, results_list, _ = MetSimErosion.runSimulation(const)

        # Add up the light until the end of every step
        times, luminosity = np.array([results[:2] for results in results_list]).T
        energy_list.append(np.interp(time_data, times, np.cumsum(luminosity)*dt))

    # With the grains released at the end of the step, the difference is 0.7 % of all light
    assert np.max(np.abs(energy_list[0] - energy_list[1])) < 0.002*energy_list[1][-1]



def testGrainsKeepTheAblationCoefficientFromBeforeTheChange():
    """ Check that the grains eroded above the height of the erosion change do not get the ablation
        coefficient from after the change, wherever in a step this height is.
    """

    time_data = np.arange(0, 12, 0.02)

    for shift in (0.0, 100.0):

        frame_light = []
        for dt in (0.01, 0.002):

            const = erodingConstants()
            const.dt = dt
            const.erosion_height_change = 50000.0 + shift
            const.erosion_coeff = const.erosion_coeff_change = 0.1/1e6
            const.erosion_sigma_change = 5*const.sigma
            frame_light.append(np.diff(lightAtTimes(const, time_data)))

        # With the new coefficient for the grains of the last step before the change, the light of a frame is
        #   up to 7 % of the peak wrong
        assert np.max(np.abs(frame_light[0] - frame_light[1])) < 0.01*np.max(frame_light[1])



def testLightOfTheFragmentsAddsUp():
    """ Check that the light of the main fragment, of the eroded grains and of the fragmentation entries adds
        up to all light, also in the steps in which the fragments end.
    """

    entries = [FragmentationEntry("EF", 55000.0, 1, 30.0, None, None, 0.3e-6, 1e-10, 1e-8, 2.0)]
    const = fragmentingConstants(entries)
    const.fragmentation_show_individual_lcs = True

    # Erode into very fine grains, which end soon after they are released
    const.erosion_on = True
    const.erosion_height_start = 50000.0
    const.erosion_height_change = 45000.0
    const.erosion_coeff = const.erosion_coeff_change = 0.05/1e6
    const.erosion_mass_index = 2.0
    const.erosion_mass_min = 1e-10
    const.erosion_mass_max = 1e-8

    sr = SimulationResults(const, *MetSimErosion.runSimulation(const))
    frag_entry = sr.const.fragmentation_entries[0]

    # Add the light of the entry to the main fragment and the eroded grains
    luminosity = sr.luminosity_main_arr + sr.luminosity_eroded_arr
    for time_data, lum_data in ((frag_entry.main_time_data, frag_entry.main_luminosity), \
        (frag_entry.grains_time_data, frag_entry.grains_luminosity)):

        luminosity[np.searchsorted(sr.time_arr, np.array(time_data) - 1e-9)] += lum_data

    assert np.allclose(luminosity, sr.luminosity_arr, rtol=1e-6)



def testWakeHasAllLight():
    """ Check that the light of the fragments in the wake adds up to the light curve, also of the grains which
        are released or which end in the same step.
    """

    const = erodingConstants()
    const.dt = 0.02
    const.wake_extension = 1e6

    # Include the fractions of a grain which fly far in front of the leading fragment
    const.wake_psf, const.wake_psf_weights = [1e5], [1.0]
    _, results_list, wake_results = MetSimErosion.runSimulation(const, compute_wake=True)

    luminosity = np.array([row[1] for row in results_list])
    wake_luminosity = np.array([0.0 if wake is None else np.sum(wake.luminosity_points) \
        for wake in wake_results])

    # Leave out the steps which are taken in parts, where the wake is from the last part
    same = np.isclose(luminosity, wake_luminosity, rtol=1e-3, atol=1e-3*np.max(luminosity))
    assert np.sum(~same) <= 2



def testWakeDoesNotDependOnTheTimeStep():
    """ Check that the wake is the same with a long and a short time step, as it has the light of the grains
        of all ages where they are at the mean time of the light.
    """

    profiles = []
    for dt in (0.01, 0.001):

        const = erodingConstants()
        const.dt = dt
        const.erosion_mass_min = 1e-7
        const.erosion_mass_max = 1e-5
        const.wake_psf, const.wake_psf_weights = [10.0], [1.0]
        const.wake_extension = 500.0
        const.wake_heights = [48000.0]
        _, _, wake_results = MetSimErosion.runSimulation(const, compute_wake=True)
        wake = [wake for wake in wake_results if wake is not None][0]
        profiles.append(wake.wake_luminosity_profile)

    # Without the grains released in the last step, the difference is 27 % of the peak
    assert np.max(np.abs(profiles[0] - profiles[1])) < 0.03*np.max(profiles[1])



def testLightCurvesOfTheEntriesAreOnTheTimesOfTheSimulation():
    """ Check that the light curves and the lengths of the fragments of an entry are given at the ends of the
        steps, so that the length at a time is the integral of the speed also with uneven steps.
    """

    entries = [FragmentationEntry("F", 60000.0, 1, 90.0, None, None, None, None, None, None), \
        FragmentationEntry("D", 45000.0, None, 5.0, None, None, None, 1e-5, 1e-3, 2.0)]
    const = fragmentingConstants(entries)
    const.fragmentation_show_individual_lcs = True
    const.dt = 0.02

    sr = SimulationResults(const, *MetSimErosion.runSimulation(const))
    frag_entry = sr.const.fragmentation_entries[0]

    assert np.all(np.isin(frag_entry.main_time_data, sr.time_arr))

    # Compare the length with the speed over every step
    speed = np.diff(frag_entry.main_length_data)/np.diff(frag_entry.main_time_data)
    assert np.allclose(speed, (frag_entry.main_vel_data[1:] + frag_entry.main_vel_data[:-1])/2, rtol=1e-3)
