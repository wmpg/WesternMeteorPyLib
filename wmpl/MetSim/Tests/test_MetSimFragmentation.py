""" Tests of the erosion into grains and of the fragmentation entries of MetSim.

The tests check that:
    - the eroded mass goes into grains in full, with the same distribution of grain masses at any time step,
    - the total mass counts the mass in the mass bins which is not released as grains yet,
    - the erosion coefficient of an "M" entry is kept below its height,
    - "EF" and "D" entries without a mass index take 2.0,
    - the count of active fragments stays right through a disruption,
    - the mass of an entry is limited to 100 %,
    - small values of an entry are kept in the fragmentation file,
    - the fragmentations are performed again in every run with the same constants,
    - the constants can be saved after a run with the wake,
    - the wake has the light of all fractions of a grain in front of the leading fragment.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFragmentation.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import os
import tempfile
from types import SimpleNamespace

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationContainer, FragmentationEntry, saveConstants



def erodingConstants(m_init):
    """ Make the default eroding constants with the given initial mass.

    Arguments:
        m_init: [float] Initial mass (kg).

    Return:
        const: [Constants object] Constants of the meteoroid.
    """

    const = MetSimErosion.Constants()
    const.erosion_on = True
    const.m_init = m_init

    return const



def runAndTrackGrains(const):
    """ Run the simulation and track the mass eroded into grains, and every grain which was made.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        (eroded_mass, grains, n_active):
            - eroded_mass: [float] Total mass eroded into grains (kg).
            - grains: [dict] Mass of one grain and the number of grains, for every grain fragment ID.
            - n_active: [list] The count of active fragments, and the number of active fragments, after
                every step.
    """

    eroded_mass = [0.0]
    grains = {}
    n_active = []

    erode_into_grains = MetSimErosion.erodeIntoGrains
    ablate_all = MetSimErosion.ablateAll

    def erodeIntoGrains(const, frag, mass):
        eroded_mass[0] += mass
        return erode_into_grains(const, frag, mass)

    def ablateAll(fragments, const, *args, **kwargs):
        results = ablate_all(fragments, const, *args, **kwargs)

        # Take also the grains which were made and ended within the step
        for frag in fragments + results[0]:
            if frag.grain and (frag.id not in grains):
                grains[frag.id] = (frag.m_init, frag.n_grains)

        n_active.append((const.n_active, sum([frag.active for frag in results[0]])))
        return results

    MetSimErosion.erodeIntoGrains = erodeIntoGrains
    MetSimErosion.ablateAll = ablateAll

    try:
        MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.erodeIntoGrains = erode_into_grains
        MetSimErosion.ablateAll = ablate_all

    return eroded_mass[0], grains, n_active



def testErodedMassGoesIntoGrains():
    """ Check that the grains carry all of the eroded mass, including the fractions of grains left in the mass
        bins when the meteoroid is exhausted.
    """

    eroded_mass, grains, _ = runAndTrackGrains(erodingConstants(1e-7))
    grain_mass = sum([m*n for m, n in grains.values()])

    assert eroded_mass > 0
    assert abs(grain_mass - eroded_mass)/eroded_mass < 1e-9



def testGrainMassesDoNotDependOnTheTimeStep():
    """ Check that the mean mass of the grains, weighted by mass, is the same with a 5 and a 0.5 ms step,
        which it was not when every step rounded the number of grains down and moved the rest to smaller
        grains.
    """

    mean_masses = []
    for dt in [0.005, 0.0005]:

        const = erodingConstants(1e-7)
        const.dt = dt

        _, grains, _ = runAndTrackGrains(const)
        masses = np.array([m for m, _ in grains.values()])
        numbers = np.array([n for _, n in grains.values()])
        mean_masses.append(np.sum(masses**2*numbers)/np.sum(masses*numbers))

    print("Mean grain masses (kg):", mean_masses)

    assert abs(mean_masses[0] - mean_masses[1])/mean_masses[1] < 0.02



def testGrainFractionsCarryAllOfTheErodedMass():
    """ Check that the fractions of a grain released in every step carry all of the eroded mass, and give
        nearly the same light as whole grains.
    """

    energies = []
    for grain_fractions in [False, True]:

        const = erodingConstants(1e-5)
        const.disruption_on = False
        const.erosion_mass_min = 1e-10
        const.erosion_mass_max = 1e-7
        const.erosion_grain_fractions = grain_fractions

        eroded_mass, grains, n_active = runAndTrackGrains(const)
        grain_mass = sum([m*n for m, n in grains.values()])

        # The grains carry the eroded mass, and all of them end
        assert abs(grain_mass - eroded_mass)/eroded_mass < 1e-9
        assert all([count == active for count, active in n_active])

        # There are fractions among the grains
        assert any([n%1 != 0 for _, n in grains.values()]) or (not grain_fractions)

        _, results_list, _ = MetSimErosion.runSimulation(const)
        energies.append(np.sum(np.array(results_list, dtype=np.float64)[:, 1]))

    print("Energy with whole grains and fractions:", energies)

    assert abs(energies[0] - energies[1])/energies[1] < 0.02



def testGrainFractionsMakeTheSimulationSmooth():
    """ Check that with the fractions of a grain, the light curve changes smoothly with the initial mass, and
        that it jumps with whole grains, whose release times jump.
    """

    roughness = []
    for grain_fractions in [False, True]:

        # Make the light curves for small changes of the mass
        light_curves = []
        for scale in np.linspace(1.0, 1.002, 11):

            const = erodingConstants(1e-5*scale)
            const.disruption_on = False
            const.erosion_mass_min = 1e-9
            const.erosion_mass_max = 1e-6
            const.erosion_grain_fractions = grain_fractions

            _, results_list, _ = MetSimErosion.runSimulation(const)
            light_curves.append(np.array(results_list, dtype=np.float64)[:, 1])

        # The second difference is close to zero if the light changes smoothly
        n_steps = min([len(light_curve) for light_curve in light_curves])
        light_curves = np.array([light_curve[:n_steps] for light_curve in light_curves])
        roughness.append(np.max(np.abs(np.diff(light_curves, 2, axis=0)))/np.max(light_curves))

    print("Largest jump of the light with whole grains and fractions:", roughness)

    assert roughness[1] < 0.1*roughness[0]



def testWakeKeepsTheFractionsInFront():
    """ Check that the wake has the light of all fractions of a grain which fly in front of the leading
        fragment, however far they are.
    """

    const = erodingConstants(1e-6)
    const.v_init = 60000.0
    const.disruption_on = False
    const.erosion_mass_min = 1e-10
    const.erosion_mass_max = 1e-7
    const.erosion_grain_fractions = True
    const.wake_extension = 1e6

    _, results_list, wake_results = MetSimErosion.runSimulation(const, compute_wake=True)
    luminosity = np.array(results_list, dtype=np.float64)[:, 1]

    # Compare the light in the wake to all light of the meteor, except in the step which is split at the
    #   height of the erosion change
    lum_wake = [np.sum(wake.luminosity_points) for wake in wake_results if wake is not None]
    lum_total = [lum for lum, wake in zip(luminosity, wake_results) if wake is not None]
    assert np.sum(~np.isclose(lum_wake, lum_total, rtol=1e-6)) <= 1

    # Some of the light is in front of the leading fragment, beyond the usual end of the wake
    front = max([np.max(wake.length_points) for wake in wake_results if wake is not None])
    assert front > 3*const.wake_psf[0]



def testTotalMassIncludesTheMassBins():
    """ Check that the total mass of the active fragments stays the initial mass while the meteoroid erodes
        and nothing ablates, as the grains are heavier than the mass it erodes in one step, so the eroded mass
        waits in the mass bins.
    """

    const = erodingConstants(1e-7)
    const.sigma = 0.0
    const.erosion_mass_max = 1e-7
    const.erosion_mass_min = 1e-8

    _, results_list, _ = MetSimErosion.runSimulation(const)
    results = np.array(results_list, dtype=np.float64)

    # Total mass of the active fragments while the meteoroid is eroding
    eroding = results[:, 16] > 0
    mass_total = results[eroding, 15]

    print("Total mass, smallest and largest (kg):", np.min(mass_total), np.max(mass_total))

    assert np.allclose(mass_total, const.m_init, rtol=1e-9)



def testMainEntryKeepsTheErosionCoefficient():
    """ Check that the erosion coefficient of an "M" entry is kept below its height, and is not replaced by
        the one of the height in the next step.
    """

    const = erodingConstants(1e-4)
    const.erosion_height_start = 110000.0
    const.erosion_coeff = 0.1e-6
    const.fragmentation_on = True
    const.fragmentation_entries = [FragmentationEntry("M", 95000.0, None, None, None, None, 0.6e-6, None, \
        None, None)]

    coeffs = []
    ablate_all = MetSimErosion.ablateAll

    def ablateAll(fragments, const, *args, **kwargs):
        results = ablate_all(fragments, const, *args, **kwargs)
        if fragments[0].active:
            coeffs.append((fragments[0].h, fragments[0].erosion_coeff))
        return results

    MetSimErosion.ablateAll = ablateAll

    try:
        MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.ablateAll = ablate_all

    coeffs = np.array(coeffs)
    below = coeffs[:, 0] < 94000.0

    assert np.any(below)
    assert np.allclose(coeffs[below, 1], 0.6e-6)



def testNewFragmentsTakeTheDefaultMassIndex():
    """ Check that "EF" and "D" entries without a mass index take 2.0, as the header of the fragmentation file
        says, and that "M" keeps None, which means no change.
    """

    entries = [FragmentationEntry("EF", 95000.0, 2, 30.0, None, None, 0.3e-6, 1e-10, 5e-10, None), \
        FragmentationEntry("D", 90000.0, None, 20.0, None, None, None, 1e-10, 5e-10, None), \
        FragmentationEntry("M", 85000.0, None, None, None, None, 0.3e-6, None, None, None)]

    assert [entry.mass_index for entry in entries] == [2.0, 2.0, None]

    const = erodingConstants(1e-3)
    const.fragmentation_on = True
    const.fragmentation_entries = entries

    _, results_list, _ = MetSimErosion.runSimulation(const)

    assert np.all(np.isfinite(np.array(results_list, dtype=np.float64)))



def testFragmentationsRunAgainInEveryRun():
    """ Check that a second run with the same constants performs the fragmentations again, as the automated
        fits run the simulation many times with copies of the constants of the last run.
    """

    const = erodingConstants(1e-3)
    const.fragmentation_on = True
    const.fragmentation_entries = [FragmentationEntry("EF", 95000.0, 2, 30.0, None, None, 0.3e-6, 1e-10, \
        5e-10, None)]

    _, results_first, _ = MetSimErosion.runSimulation(const)
    time_first = const.fragmentation_entries[0].time

    _, results_second, _ = MetSimErosion.runSimulation(const)

    assert time_first is not None
    assert const.fragmentation_entries[0].time == time_first
    assert np.allclose(np.array(results_first, dtype=np.float64), np.array(results_second, dtype=np.float64), \
        equal_nan=True)



def testActiveCountThroughDisruption():
    """ Check that the count of active fragments is the number of active fragments after a disruption, which
        counted the disrupted fragment twice.
    """

    const = erodingConstants(1e-3)
    const.disruption_on = True
    const.compressive_strength = 2000.0

    _, _, n_active = runAndTrackGrains(const)

    assert const.n_active == 0
    assert all([count == active for count, active in n_active])



def testEntryMassIsLimitedTo100Percent():
    """ Check that the mass of an entry is limited to 100 % of the parent, so it does not make mass. """

    entry = FragmentationEntry("F", 90000.0, 1, 150.0, None, None, None, None, None, None)

    assert entry.mass_percent == 100.0



def testFileKeepsSmallValues():
    """ Check that the fragmentation file does not round away a small mass, ablation coefficient or erosion
        coefficient of an entry, which the fixed decimals of the file would show as zero.
    """

    entry = FragmentationEntry("EF", 90000.0, 1, 0.0004, 0.00002e-6, None, 3.2e-10, 1e-11, 5e-10, 2.0)

    # Write the entry to the file and read it back
    container = FragmentationContainer(SimpleNamespace(const=SimpleNamespace()), None)
    container.loadFromString(entry.toString())
    entry_read = container.fragmentation_entries[0]

    assert np.isclose(entry_read.mass_percent, 0.0004, rtol=1e-6)
    assert np.isclose(entry_read.sigma, 0.00002e-6, rtol=1e-6)
    assert np.isclose(entry_read.erosion_coeff, 3.2e-10, rtol=1e-6)



def testConstantsCanBeSavedAfterTheWake():
    """ Check that the wake does not change the PSF weights of the constants, so they can be saved. """

    const = erodingConstants(MetSimErosion.Constants().m_init)
    const.wake_psf_weights = [0.9, 0.1]

    MetSimErosion.runSimulation(const, compute_wake=True)

    assert const.wake_psf_weights == [0.9, 0.1]

    dir_path = tempfile.mkdtemp()
    saveConstants(const, dir_path, 'const.json')

    with open(os.path.join(dir_path, 'const.json')) as f:
        assert json.load(f)['wake_psf_weights'] == [0.9, 0.1]



if __name__ == "__main__":

    testErodedMassGoesIntoGrains()
    testGrainMassesDoNotDependOnTheTimeStep()
    testTotalMassIncludesTheMassBins()
    testMainEntryKeepsTheErosionCoefficient()
    testNewFragmentsTakeTheDefaultMassIndex()
    testFragmentationsRunAgainInEveryRun()
    testActiveCountThroughDisruption()
    testEntryMassIsLimitedTo100Percent()
    testFileKeepsSmallValues()
    testConstantsCanBeSavedAfterTheWake()

    print("All tests passed")
