""" Tests of the simulation of a meteor fitted on the Earth on another planet.

All atmospheres are synthetic and exponential. The tests check that:
    - the example density profile of the guide is read and follows its formula,
    - the same planet gives back the same heights and the same light curve, for all conditions,
    - the heights agree with the ones computed from the exponential atmosphere and the energy conservation,
    - the pressure at every fragmentation, as MetSim computes it, is the same on both planets,
    - a condition which is not reached and a height which was not active on the Earth change nothing,
    - entries at the same height stay together,
    - the first of the two heights with the same pressure is taken,
    - the saved simulation gives the same light curve in the GUI,
    - the command line script writes its files.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_PlanetMeteor.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize

from wmpl.MetSim.GUI import FragmentationEntry, loadConstants, saveConstants, savedFitWarnings
from wmpl.MetSim.MetSimErosion import Constants, atmDensity, energyReceivedBeforeErosion, runSimulation
from wmpl.MetSim.PlanetMeteor import CONDITIONS, H_INIT, peakOfLightCurve, planetConstants, simulateOnPlanet
from wmpl.MetSim.Tests.ExampleGUI import openGUI, qtApp
from wmpl.Utils.AtmosphereDensity import atmDensTable, loadPlanetAtmosphere
from wmpl.Utils.PlanetEncounter import PLANETS


# Density at the ground (kg/m^3) and scale height (m) of the synthetic atmospheres
EARTH_ATMOSPHERE = (1.3, 7000.0)
MARS_ATMOSPHERE = (0.015, 10500.0)

# Example density profile, and the density at the ground (kg/m^3) and the scale height (m) of its formula
EXAMPLE_PROFILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples', \
    'mars_atmosphere_example.csv')
EXAMPLE_ATMOSPHERE = (0.02, 11000.0)



def exponentialTable(rho_0, scale_height):
    """ Make the density table of an exponential atmosphere.

    Arguments:
        rho_0: [float] Density at the ground (kg/m^3).
        scale_height: [float] Scale height (m).

    Return:
        (table_ht, table_log10_rho): [tuple] Heights (m) and log10 of the densities (kg/m^3).
    """

    table_ht = np.linspace(0, 200000.0, 101)

    return table_ht.tolist(), (np.log10(rho_0) - table_ht/scale_height/np.log(10)).tolist()



def fittedConstants(entries=None, **kwargs):
    """ Make the constants of a meteor on the Earth with the synthetic atmosphere.

    Keyword arguments:
        entries: [list] Fragmentation entries. None by default, when the meteoroid erodes instead.
        **kwargs: [dict] Names and values of the constants to change.

    Return:
        const: [Constants object] Constants.
    """

    const = Constants()
    const.atm_table_ht, const.atm_table_log10_rho = exponentialTable(*EARTH_ATMOSPHERE)
    const.disruption_on = False
    const.h_kill = 0.0
    const.v_init = 20000.0

    # Take the radius and the gravity which the planet Earth has
    const.r_earth = 1000*PLANETS['earth'][3]
    const.g0 = 1000*PLANETS['earth'][2]/PLANETS['earth'][3]**2

    # Set the erosion of a small meteor
    const.m_init = 1e-4
    const.erosion_height_start = 95000.0
    const.erosion_height_change = 89000.0
    const.erosion_coeff_change = 0.6e-6

    # Set a fireball which only fragments by the entries
    if entries is not None:
        const.m_init = 50.0
        const.erosion_bins_per_10mass = 2
        const.rho = 3000.0
        const.sigma = 0.01e-6
        const.v_init = 15000.0
        const.erosion_on = False
        const.fragmentation_on = True
        const.fragmentation_entries = entries

    for name, value in kwargs.items():
        setattr(const, name, value)

    return const



def entry(frag_type, height, mass_percent, number=None, name=None, parent=None, erosion_coeff=None):
    """ Make a fragmentation entry in the units of the fragmentation file.

    Arguments:
        frag_type: [str] Type of the fragmentation.
        height: [float] Height (km).
        mass_percent: [float] Mass of the fragments (percent), None to keep it.

    Keyword arguments:
        number: [int] Number of fragments. None by default.
        name: [str] Name of the fragments. None by default.
        parent: [str] Name of the fragments which break. None by default, for the main fragment.
        erosion_coeff: [float] Erosion coefficient (s^2/km^2). None by default.

    Return:
        [FragmentationEntry object] The entry.
    """

    grains = (1e-5, 1e-3) if (frag_type in ('EF', 'D')) else (None, None)

    return FragmentationEntry(frag_type, height, number, mass_percent, None, None, erosion_coeff, grains[0], \
        grains[1], None, normalize_units=True, name=name, parent=parent)



def fireballEntries():
    """ Make fragmentation entries of the main fragment, of its fragments and of their fragments, at the same
        and at close heights, before and after the peak of the dynamic pressure.

    Return:
        [list] FragmentationEntry objects.
    """

    return [entry('EF', 60.0, 20.0, number=1, erosion_coeff=0.5), \
        entry('F', 55.0, 30.0, number=3, name='A'), \
        entry('D', 55.0, 10.0), \
        entry('F', 54.99, 30.0, number=2, name='B'), \
        entry('EF', 50.0, 40.0, number=1, name='A1', parent='A', erosion_coeff=0.3), \
        entry('D', 45.0, 100.0, parent='A'), \
        entry('D', 48.0, 50.0, parent='A1'), \
        entry('D', 40.0, 60.0, parent='B'), \
        entry('M', 38.0, None, erosion_coeff=0.1), \
        entry('D', 32.0, 50.0)]



def entryPressures(const):
    """ Simulate a meteor, and compute the pressure at every fragmentation from the speeds which MetSim gives.

    Arguments:
        const: [Constants object] Constants of the simulation.

    Return:
        [dict] Dynamic pressure (Pa) of every entry which was applied, by its type, name, parent and mass.
    """

    runSimulation(const)

    return {(item.frag_type, item.name, item.parent, item.mass_percent): \
        atmDensity(item.height, const)*item.velocity**2 for item in const.fragmentation_entries if item.done}



@pytest.mark.parametrize('condition', sorted(CONDITIONS))
@pytest.mark.parametrize('fireball', [False, True])
def testTheSamePlanetGivesTheSameMeteor(condition, fireball):
    """ Move a meteor from the Earth to the Earth, and check the heights and the light curve. """

    const = fittedConstants(fireballEntries()) if fireball else fittedConstants()

    sr_earth, sr_planet, events = simulateOnPlanet(const, 'earth', exponentialTable(*EARTH_ATMOSPHERE), \
        const.v_init, condition=condition)

    differences = [event.height_planet - event.height for event in events]
    print(condition, "largest change of height: {:.6f} m".format(np.max(np.abs(differences))))

    assert len(events) == (10 if fireball else 2)
    assert np.max(np.abs(differences)) < 0.01

    # Check that the event below the peak of the pressure was recognized
    if fireball and (condition == 'dynamic_pressure'):
        assert [event.height for event in events if event.falling and (event.parent is None)] == [32000.0]

    lit = np.isfinite(sr_earth.abs_magnitude)
    assert np.allclose(sr_planet.abs_magnitude[lit], sr_earth.abs_magnitude[lit], atol=1e-4)
    assert np.allclose(sr_planet.leading_frag_height_arr, sr_earth.leading_frag_height_arr, atol=0.1)



@pytest.mark.parametrize('condition', sorted(CONDITIONS))
def testHeightsInAnExponentialAtmosphere(condition):
    """ Compare the heights at which a body and its fragment break, which the air does not slow down, with the
        exact ones, computed with the speed from the conservation of the energy.
    """

    v_planet = 12000.0
    entries = [entry('F', 70.0, 10.0, number=1, name='A'), entry('D', 60.0, 10.0, parent='A')]
    const = fittedConstants(entries, m_init=1e10, zenith_angle=0.0)

    sr_earth, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), \
        v_planet, condition=condition)


    def exactCondition(ht, planet, atmosphere, v_init):
        """ Compute the condition at a height on a vertical path without drag. """

        gm_planet, radius = 1e9*PLANETS[planet][2], 1000*PLANETS[planet][3]
        density = lambda h: atmosphere[0]*np.exp(-h/atmosphere[1])
        velSquared = lambda h: v_init**2 + 2*gm_planet*(1/(radius + h) - 1/(radius + H_INIT))

        if condition == 'density':
            return density(ht)

        if condition == 'dynamic_pressure':
            return density(ht)*velSquared(ht)

        return scipy.integrate.quad(lambda h: 0.5*density(h)*velSquared(h), ht, H_INIT, epsrel=1e-10)[0]


    for event in events:

        value = exactCondition(event.height, 'earth', EARTH_ATMOSPHERE, const.v_init)
        height_exact = scipy.optimize.brentq(lambda h: exactCondition(h, 'mars', MARS_ATMOSPHERE, v_planet) \
            - value, 0, 150000.0)

        print("{:s}: {:.2f} m, exact {:.2f} m".format(condition, event.height_planet, height_exact))

        assert np.isclose(event.value, value, rtol=1e-3)
        assert abs(event.height_planet - height_exact) < 1.0

    # Check that MetSim breaks them there
    assert [item.height for item in sr_planet.const.fragmentation_entries] == \
        [event.height_planet for event in events]
    assert all([item.done for item in sr_planet.const.fragmentation_entries])



def testEnergyAgreesWithMetSim():
    """ Compare the energy received before the erosion with energyReceivedBeforeErosion() of MetSim, which
        takes a constant speed and a flat Earth.
    """

    const = fittedConstants(m_init=1.0)
    events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 15000.0, \
        condition='energy')[2]

    assert np.isclose(events[0].value, energyReceivedBeforeErosion(const)[0], rtol=0.02)



def testPressureOnTheFragmentsIsTheSame():
    """ Check the pressure at which the main fragment, its fragments and their fragments break in the
        simulation on the planet, as it depends on all the mass lost before.
    """

    const = fittedConstants(fireballEntries())
    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 16000.0)

    pressures = entryPressures(const)
    pressures_planet = entryPressures(sr_planet.const)

    assert len(pressures) == 10
    assert len(pressures_planet) == 10
    for key, pressure in pressures_planet.items():
        print(key, pressures[key], pressure)
        assert np.isclose(pressure, pressures[key], rtol=1e-4)

    # Check that the pressure on the fragments is not the one on the main fragment
    height = [event.height_planet for event in events if event.parent == 'B'][0]
    main_pressure = np.interp(height, sr_planet.main_height_arr[::-1], sr_planet.main_dyn_press_arr[::-1])
    print("Main fragment:", main_pressure)
    assert abs(pressures[('D', None, 'B', 60.0)]/main_pressure - 1) > 0.05



@pytest.mark.parametrize('condition', sorted(CONDITIONS))
def testEntriesAtTheSameHeightStayTogether(condition):
    """ Check that entries at the same height stay at the same height and in the same order, as each one takes
        its percentage of the mass left by the one before.
    """

    entries = [entry('EF', 45.0, 80.0, number=1, erosion_coeff=0.5), \
        entry('F', 45.0, 40.0, number=1, name='A'), entry('D', 45.0, 50.0)]
    const = fittedConstants(entries)
    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 18000.0, \
        condition=condition)

    print(condition, [event.height_planet for event in events])

    assert len(set([event.height_planet for event in events])) == 1
    assert [item.frag_type for item in sr_planet.const.fragmentation_entries] == ['EF', 'F', 'D']



def testTheFirstHeightWithThePressureIsTaken():
    """ Check that an event before the peak of the pressure stays before it, and one after it after it. """

    for height, falling in ((45.0, False), (28.0, True)):

        const = fittedConstants([entry('D', height, 1.0)], m_init=5.0, v_init=18000.0)
        _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(0.2, 9000.0), 18000.0)

        # Find the two heights with the pressure
        pressure, ht_arr = sr_planet.main_dyn_press_arr, sr_planet.main_height_arr
        ht_peak = ht_arr[np.argmax(pressure)]
        ht_higher = ht_arr[pressure > events[0].value]

        print(height, events[0].height_planet, ht_higher[0], ht_peak, ht_higher[-1])

        assert ht_higher[0] > ht_peak > ht_higher[-1]
        assert events[0].falling == falling
        assert abs(events[0].height_planet - (ht_higher[-1] if falling else ht_higher[0])) < 200.0



def testConditionsWhichAreNotReached():
    """ Check that an event does not happen if its condition is not reached, nor the events of the fragments
        it would make, and that the others still do.
    """

    entries = [entry('D', 60.0, 10.0), entry('F', 35.0, 50.0, number=1, name='A'), \
        entry('D', 30.0, 100.0, parent='A')]
    const = fittedConstants(entries)

    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 5000.0)

    print([(event.label, event.height_planet, event.reason) for event in events])

    assert events[0].height_planet is not None
    assert [event.height_planet for event in events[1:]] == [None, None]
    assert events[1].reason.startswith("not reached, at most")
    assert events[2].reason == "no fragments A are made"
    assert [item.height for item in sr_planet.const.fragmentation_entries] == [events[0].height_planet]

    # Check that the erosion does not change if it does not start
    _, sr_planet, events = simulateOnPlanet(fittedConstants(), 'mars', exponentialTable(1e-9, 10500.0), \
        5000.0)

    assert [event.height_planet for event in events] == [None, None]
    assert events[1].reason == "the erosion does not start"
    assert sr_planet.const.erosion_beg_vel is None



@pytest.mark.parametrize('height_change', [1.0, 30000.0])
def testInactiveHeightsStayInactive(height_change):
    """ Check that a change of the erosion at 1 m or below the end of the meteor on the Earth, and an entry
        for the fragments which are never made, do not happen on the planet.
    """

    const = fittedConstants(erosion_height_change=height_change, erosion_rho_change=100.0, \
        fragmentation_on=True, fragmentation_entries=[entry('D', 92.0, 50.0, parent='A')])

    # Let the meteor get lower on the planet than the height on the Earth
    sr_earth, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(1e-3, 7000.0), 10000.0)

    assert np.nanmin(sr_earth.leading_frag_height_arr) > 60000.0
    assert np.nanmin(sr_planet.main_height_arr[sr_planet.main_vel_arr > 0]) < 60000.0
    assert events[0].height_planet is not None
    assert [event.height_planet for event in events[1:]] == [None, None]
    assert all([event.reason == "not active on the Earth" for event in events[1:]])
    assert sr_planet.const.mass_at_erosion_change is None
    assert sr_planet.const.fragmentation_entries == []

    # Check that the meteoroid keeps its density
    assert sr_planet.frag_main.rho == const.rho



def testErosionFromTheBeginningAndEntriesForTheWayUp():
    """ Check that an erosion which starts above the beginning of the simulation starts at once also on the
        planet, and that an entry for the way up is reported and left out.
    """

    entry_up = FragmentationEntry('D', "U120", None, 10.0, None, None, None, 1e-9, 1e-8, None, \
        normalize_units=True)
    const = fittedConstants(erosion_height_start=190000.0, erosion_bins_per_10mass=2, fragmentation_on=True, \
        fragmentation_entries=[entry_up])

    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(1.0, 9000.0), 20000.0)

    assert sr_planet.const.erosion_height_start == H_INIT
    assert events[1].reason == "only on the way up, not moved"
    assert sr_planet.const.fragmentation_entries == []



def testChangeAboveTheStartOfTheErosion():
    """ Check that a change of the erosion above its start happens with the start, as MetSim does it. """

    const = fittedConstants(erosion_height_change=97000.0)
    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 20000.0)

    assert events[0].height_planet is not None
    assert events[1].height_planet == events[0].height_planet
    assert sr_planet.const.mass_at_erosion_change is not None



def testDisruptionKeepsItsStrength():
    """ Check that MetSim disrupts the meteoroid at the same pressure on the planet, and that nothing happens
        to it afterwards.
    """

    const = fittedConstants(disruption_on=True, compressive_strength=2000.0, erosion_height_change=80000.0)
    _, sr_planet, events = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 20000.0)

    pressures = [np.max(sr_planet.main_dyn_press_arr), events[0].value]
    print(sr_planet.const.disruption_height, pressures)

    assert np.isclose(pressures[0], 2000.0, rtol=0.02)
    assert events[0].height_planet > sr_planet.const.disruption_height
    assert events[1].height_planet is None



def testConstantsOfThePlanet():
    """ Check the constants of Mars, and that the properties of the meteoroid are kept. """

    const = fittedConstants(v_rotation=300.0, v_kill=9000.0, erosion_beg_vel=1.0, len_kill=1000.0, P_0m=935.0)
    atm_table = exponentialTable(*MARS_ATMOSPHERE)
    const_planet = planetConstants(const, 'mars', atm_table, 12000.0)

    assert np.isclose(const_planet.g0, 3.728, atol=0.001)
    assert const_planet.r_earth == 3389500.0
    assert const_planet.planet == 'mars'
    assert const_planet.v_init == 12000.0
    assert const_planet.v_rotation == 0.0
    assert const_planet.v_kill == 3000.0
    assert const_planet.h_kill == 0.0
    assert const_planet.erosion_beg_vel is None
    assert const_planet.len_kill < 0
    assert const_planet.atm_table_ht == atm_table[0]

    for name in ('m_init', 'rho', 'sigma', 'gamma', 'erosion_coeff', 'P_0m', 'dt'):
        assert getattr(const_planet, name) == getattr(const, name)

    # Compute the zenith angle at 100 km from the one at the beginning, on both planets
    angles = [np.arcsin(np.sin(item.zenith_angle)*(item.r_earth + item.h_init)/(item.r_earth + 100000.0)) \
        for item in (const, const_planet)]
    assert np.isclose(angles[0], angles[1], rtol=1e-12)

    # Check the values which can be given
    const_planet = planetConstants(const, 'mars', atm_table, 12000.0, zenith_angle=np.radians(60.0), \
        P_0m=1500.0)
    assert const_planet.P_0m == 1500.0
    assert np.isclose(np.sin(const_planet.zenith_angle), np.sin(np.radians(60.0))*3489.5/3569.5)

    # Check that the constants of the fit are not changed
    assert (const.v_rotation, const.erosion_height_start, const.planet) == (300.0, 95000.0, None)



def testTheGUIKeepsThePlanet(qtApp, tmp_path):
    """ Open the saved simulation in the GUI with the trajectory of a meteor, and check that it gives the same
        light curve, in the atmosphere of the planet and without the rotation of the Earth.
    """

    const = fittedConstants(fragmentation_on=True, \
        fragmentation_entries=[entry('D', 92.0, 20.0)])
    _, sr_planet, _ = simulateOnPlanet(const, 'mars', exponentialTable(*MARS_ATMOSPHERE), 18000.0)

    saveConstants(sr_planet.const, str(tmp_path), "event_sim_fit_mars.json")
    json_path = os.path.join(str(tmp_path), "event_sim_fit_mars.json")

    gui = openGUI(str(tmp_path), const_json_file=json_path)
    gui.runSimulationGUI()

    assert gui.const.planet == 'mars'
    assert gui.const.v_rotation == 0.0
    assert np.allclose(peakOfLightCurve(gui.simulation_results), peakOfLightCurve(sr_planet), rtol=1e-6)

    # Check that the file is not taken for a fit
    warnings = savedFitWarnings(loadConstants(json_path)[0], gui.atm_info_event)
    assert len(warnings) == 1
    assert "Mars" in warnings[0]



def testExampleDensityProfile():
    """ Compare the example density profile with its formula, and simulate a meteor with both of them. """

    atm_table = loadPlanetAtmosphere(EXAMPLE_PROFILE, ht_top=H_INIT)

    # Check the density at the heights of the table and between them
    ht_arr = np.array([0.0, 34000.0, 100000.0, 125000.0, H_INIT, 200000.0])
    dens_arr = EXAMPLE_ATMOSPHERE[0]*np.exp(-ht_arr/EXAMPLE_ATMOSPHERE[1])
    assert np.allclose(atmDensTable(ht_arr, *atm_table), dens_arr, rtol=1e-3, atol=0)

    # Simulate the meteor on Mars
    peaks = []
    for table in (atm_table, exponentialTable(*EXAMPLE_ATMOSPHERE)):
        _, sr_planet, events = simulateOnPlanet(fittedConstants(), 'mars', table, 15000.0)
        peaks.append(peakOfLightCurve(sr_planet))
        assert all([event.height_planet is not None for event in events])

    print("Peak with the file and with the formula:", peaks)
    assert np.allclose(peaks[0], peaks[1], rtol=1e-3)



def testCommandLineScript(tmp_path):
    """ Run the script on a saved fit with a density profile in a file, and check its output and files. """

    dir_path = str(tmp_path)
    saveConstants(fittedConstants(), dir_path, "event_sim_fit.json")

    atm_path = os.path.join(dir_path, "atmosphere.csv")
    table_ht, table_log10_rho = exponentialTable(*MARS_ATMOSPHERE)
    with open(atm_path, 'w') as f:
        f.write("height (km),density (kg/m^3)\n")
        for ht, log10_rho in zip(table_ht, table_log10_rho):
            f.write("{:.3f},{:.6e}\n".format(ht/1000, 10**log10_rho))

    command = [sys.executable, '-m', 'wmpl.MetSim.PlanetMeteor', \
        os.path.join(dir_path, "event_sim_fit.json"), '--atmosphere', atm_path]

    output = subprocess.run(command + ['--orbit', '2.6', '0.6', '20'], stdout=subprocess.PIPE, \
        stderr=subprocess.STDOUT, universal_newlines=True)
    print(output.stdout)

    assert output.returncode == 0
    assert "hypothetical" in output.stdout
    assert "Erosion start" in output.stdout
    assert os.path.isfile(os.path.join(dir_path, "event_sim_fit_mars.png"))

    # Check that the saved simulation is on Mars with the printed speed
    const, _ = loadConstants(os.path.join(dir_path, "event_sim_fit_mars.json"))
    assert const.planet == 'mars'
    assert "Mars: {:.2f} km/s, peak".format(const.v_init/1000) in output.stdout

    # Check that an orbit which does not reach Mars is refused
    output = subprocess.run(command + ['--orbit', '1.1', '0.1', '2'], stdout=subprocess.PIPE, \
        stderr=subprocess.STDOUT, universal_newlines=True)
    assert output.returncode != 0
    assert "does not reach the orbit of Mars" in output.stdout
