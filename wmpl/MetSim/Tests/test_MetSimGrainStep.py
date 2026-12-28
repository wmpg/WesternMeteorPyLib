""" Tests of the step of a grain in MetSim, which is taken from the solution of its motion.

The tests check that:
    - the step gives the same mass, speed, length, light and ionization as an accurate numerical integration
      of the equations of ablation, for faint meteors and fireballs, for a grain which loses almost nothing or
      ends in the step, without ablation, and where the exponential integrals of the closed solution overflow,
    - the error of a step decreases with the time step as it should,
    - the tabulated efficiencies are the ones of luminousEfficiency and ionizationEfficiency, for all types,
    - a meteor gives the same light with this step and with the Runge-Kutta integration of the grains,
    - the light is the luminous efficiency times the kinetic energy of the meteoroid, and no mass is lost
      without ablation.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimGrainStep.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest
import scipy.integrate

import wmpl.MetSim.MetSimErosion as MetSimErosion
import wmpl.MetSim.Tests.MetSimErosionReference as MetSimErosionReference
from wmpl.MetSim.MetSimErosionCyTools import ablationStepRK4, atmDensityPoly, AtmDensityTableCy, \
    grainStep, ionizationEfficiency, luminousEfficiency


# Constants of the simulations, which the steps use too
CONST = MetSimErosion.Constants()
DENS_CO = np.ascontiguousarray(CONST.dens_co, dtype=np.float64)

# Shape-density coefficient of a sphere of 3000 kg/m^3 (m^2/kg^(2/3))
K_GRAIN = 1.21*3000**(-2/3.0)

# Time step (s) and cosine of the zenith angle of the steps
DT = 0.005
COS_ZC = np.cos(np.radians(45.0))

# Grains with the mass (kg), the speed (m/s), the ablation coefficient (s^2/m^2) and the height (m)
GRAINS = {
    'faint meteor': (1e-10, 40000.0, 0.02e-6, 100000.0),
    'loses almost nothing': (1e-6, 40000.0, 0.02e-6, 140000.0),
    'ends by its mass': (1e-11, 60000.0, 0.1e-6, 85000.0),
    'ends by its speed': (3e-10, 17000.0, 0.0065e-6, 38000.0),
    'fireball': (1e-6, 15000.0, 0.02e-6, 45000.0),
    'without ablation': (1e-8, 20000.0, 0.0, 65000.0),
    'low ablation coefficient': (1e-7, 20000.0, 1e-13, 60000.0),
    'overflow of the exponential integral': (1e-8, 70000.0, 0.3e-6, 105000.0)
}



def takeGrainStep(m, v, sigma, ht, dt=DT, lum_eff_type=5, lum_eff=0.7):
    """ Take a grain at the beginning of its path through one time step.

    Arguments:
        m: [float] Mass (kg).
        v: [float] Speed (m/s).
        sigma: [float] Ablation coefficient (s^2/m^2).
        ht: [float] Height (m).

    Keyword arguments:
        dt: [float] Time step (s). 5 ms by default.
        lum_eff_type: [int] Type of the luminous efficiency. 5 by default.
        lum_eff: [float] Constant luminous efficiency (%). 0.7 by default.

    Return:
        [tuple] Results of grainStep.
    """

    return grainStep(dt, K_GRAIN, sigma, m, v, 0.0, ht, np.arccos(COS_ZC), CONST.r_earth, 0.0, None, \
        DENS_CO, lum_eff_type, lum_eff, CONST.mu, CONST.m_kill, CONST.v_kill)



def integrateGrain(m, v, sigma, ht):
    """ Integrate the equations of ablation of a grain over a time step, until the grain ends.

    Arguments:
        m: [float] Mass (kg).
        v: [float] Speed (m/s).
        sigma: [float] Ablation coefficient (s^2/m^2).
        ht: [float] Height (m).

    Return:
        (m_end, v_end, length, energy, electrons):
            - m_end: [float] Mass at the end (kg).
            - v_end: [float] Speed at the end (m/s).
            - length: [float] Length passed (m).
            - energy: [float] Radiated energy (J).
            - electrons: [float] Electron line density multiplied by the time (s/m).
    """

    def derivatives(t, state):
        """ Compute the derivatives of the cube root of the mass, the speed, the length, the light and the
            electrons.
        """

        size, speed, length = state[:3]
        ht_now = np.sqrt((ht + CONST.r_earth)**2 - 2*length*COS_ZC*(ht + CONST.r_earth) + length**2) \
            - CONST.r_earth
        rho_atm = atmDensityPoly(ht_now, DENS_CO)

        # Compute the ablation and the deceleration
        dm = -K_GRAIN*sigma*size**2*rho_atm*speed**3
        dv = -K_GRAIN*rho_atm*speed**2/size

        # Compute the light of the lost kinetic energy
        lum = -luminousEfficiency(5, 0.7, speed, size**3)*(speed**2/2*dm + size**3*speed*dv)

        return [dm/(3*size**2), dv, speed, lum, -ionizationEfficiency(speed)*dm/(CONST.mu*speed)]


    def massLeft(t, state):
        """ Compute the size left until the grain ends. """

        return state[0] - np.cbrt(CONST.m_kill)


    def speedLeft(t, state):
        """ Compute the speed left until the grain ends. """

        return state[1] - CONST.v_kill


    # Stop when the grain ends
    massLeft.terminal = True
    speedLeft.terminal = True

    result = scipy.integrate.solve_ivp(derivatives, (0, DT), [np.cbrt(m), v, 0, 0, 0], method='DOP853', \
        rtol=1e-11, atol=[1e-16, 1e-7, 1e-7, 1e-22, 1e-3], events=(massLeft, speedLeft))

    size, v_end, length, energy, electrons = result.y[:, -1]

    return size**3, v_end, length, energy, electrons



@pytest.mark.parametrize('name', sorted(GRAINS))
def testStepAgainstIntegration(name):
    """ Check the step of a grain against an accurate integration of the equations of ablation. """

    m, v, sigma, ht = GRAINS[name]

    dm, dv, dl, energy, electrons, tau, rho_atm = takeGrainStep(m, v, sigma, ht)
    m_end, v_end, length, energy_ref, electrons_ref = integrateGrain(m, v, sigma, ht)

    # Compare the light and the ionization
    assert np.isclose(energy, energy_ref, rtol=2e-4)
    assert np.isclose(electrons, electrons_ref, rtol=2e-4)

    # Compare the motion, if the grain does not end in the step
    if (m_end > 1.001*CONST.m_kill) and (v_end > 1.001*CONST.v_kill):
        assert abs(m + dm - m_end) < 1e-4*m
        assert abs(v + dv - v_end) < 0.5
        assert abs(dl - length) < 0.01

    # Check otherwise that it ends in the step, close to where the integration ended
    else:
        assert (m + dm <= CONST.m_kill) or (v + dv < CONST.v_kill)
        assert abs(dl - length) < 0.03*length + 0.01

    # Compare the mass with the closed solution of the ablation at the final speed
    assert np.isclose(m + dm, m*np.exp(sigma/2*((v + dv)**2 - v**2)), rtol=1e-6)

    # Compare the light with the kinetic energy lost until the grain ends
    energy_lost = (m*v**2 - m_end*v_end**2)/2
    assert np.isclose(energy, tau*energy_lost, rtol=3e-4)



def testOrderOfTheStep():
    """ Check that the error of the speed and of the length decreases with the 5th power of the time step at a
        constant air density, as the series has 4 terms.
    """

    # Take the same density at all heights
    atm_table = AtmDensityTableCy(np.array([0.0, 200000.0]), np.log10([2e-3, 2e-3]))

    def takeSteps(dt, n_steps):
        """ Take a grain through several time steps and return its speed and length. """

        m, v, length = 1e-6, 17000.0, 0.0
        for _ in range(n_steps):
            dm, dv, dl = grainStep(dt, K_GRAIN, 0.02e-6, m, v, length, 50000.0, np.arccos(COS_ZC), \
                CONST.r_earth, 0.0, atm_table, DENS_CO, 5, 0.7, CONST.mu, CONST.m_kill, CONST.v_kill)[:3]
            m, v, length = m + dm, v + dv, length + dl

        return np.array([v, length])


    # Compare a step with many short ones, in which the grain loses 7% and 3.5% of its speed
    errors = [np.abs(takeSteps(dt, 1) - takeSteps(dt/100, 100)) for dt in [0.004, 0.002]]

    # The error of the length is the integral of the one of the speed over the step
    assert 28 < errors[0][0]/errors[1][0] < 36
    assert 56 < errors[0][1]/errors[1][1] < 72



@pytest.mark.parametrize('lum_eff_type', range(11))
def testTabulatedEfficiencies(lum_eff_type):
    """ Check that the efficiencies of a grain are the ones of the functions for all types of the luminous
        efficiency, also outside of the table and after the type was changed.
    """

    rng = np.random.default_rng(lum_eff_type)

    # Use another type, and then the same type with another value, whose tables cannot be used again
    takeGrainStep(1e-8, 30000.0, 0.02e-6, 90000.0, lum_eff_type=(lum_eff_type + 1)%11, lum_eff=1.3)
    takeGrainStep(1e-8, 30000.0, 0.02e-6, 90000.0, lum_eff_type=lum_eff_type, lum_eff=5.0)

    # Take a very short step high in the atmosphere, in which the grain does not change
    for _ in range(300):

        m = 10**rng.uniform(-13.9, 3)
        v = rng.uniform(3010.0, 120000.0)
        dm, _, _, _, electrons, tau, _ = takeGrainStep(m, v, 0.02e-6, 110000.0, dt=1e-9, \
            lum_eff_type=lum_eff_type, lum_eff=1.3)

        assert np.isclose(tau, luminousEfficiency(lum_eff_type, 1.3, v, m), rtol=1e-3), (v, m)

        # Compare the ionization, if the change of the mass is not lost in the rounding
        if (abs(dm) > 1e-8*m) and (v > 12000.0):
            assert np.isclose(electrons, -dm*ionizationEfficiency(v)/(CONST.mu*v), rtol=2e-3), (v, m)



def erodingConstants(**kwargs):
    """ Make the constants of a meteoroid which erodes into grains.

    Keyword arguments:
        **kwargs: Constants which are changed.

    Return:
        const: [Constants object] Constants of the simulation.
    """

    const = MetSimErosion.Constants()
    const.dt = DT
    const.m_init = 1e-4
    const.v_init = 35000.0
    const.erosion_height_start = 100000.0
    const.erosion_coeff = 0.3e-6
    const.erosion_mass_min = 1e-10
    const.erosion_mass_max = 1e-7

    for name, value in kwargs.items():
        setattr(const, name, value)

    return const



def rungeKuttaStep(dt, K, sigma, m, v, length, h_init, zenith_angle, r_earth, h_drop, atm_table, dens_co, \
    lum_eff_type, lum_eff, mu, m_kill, v_kill):
    """ Take a grain through one time step with the Runge-Kutta integration of the other fragments, with the
        same arguments and results as grainStep, but without the air density.
    """

    dm, dv, dl, energy, electrons = ablationStepRK4(dt, K, sigma, m, v, length, h_init, zenith_angle, \
        r_earth, h_drop, atm_table, dens_co, 1.0, lum_eff_type, lum_eff, mu, v_kill)

    return dm, dv, dl, energy, electrons, luminousEfficiency(lum_eff_type, lum_eff, v, m), 0.0



def testMeteorAgainstRungeKutta(monkeypatch):
    """ Check that a meteor whose light comes from the grains has the same light, ionization and length as
        with the Runge-Kutta integration of the grains, in every time step.
    """

    # Run the loop with the solution, and the Python reference with the integration of the grains
    results = np.array(MetSimErosion.runSimulation(erodingConstants())[1], dtype=np.float64)
    monkeypatch.setattr(MetSimErosionReference, 'grainStep', rungeKuttaStep)
    results_ref = np.array(MetSimErosionReference.runSimulation(erodingConstants())[1], dtype=np.float64)

    # Take the total and the eroded luminosity, the electron density and the leading length
    lum, lum_eroded, electrons, length = results.T[[1, 3, 4, 12]]
    lum_ref, lum_eroded_ref, electrons_ref, length_ref = results_ref.T[[1, 3, 4, 12]]

    # Check that most of the light comes from the grains
    assert np.sum(lum_eroded) > 0.8*np.sum(lum)

    # Compare the light and the ionization with the peak, and the length while there is light
    assert len(results) == len(results_ref)
    assert np.max(np.abs(lum - lum_ref)) < 1e-3*np.max(lum_ref)
    assert np.max(np.abs(electrons - electrons_ref)) < 1e-3*np.max(electrons_ref)

    bright = lum_ref > 0.01*np.max(lum_ref)
    assert np.max(np.abs(length - length_ref)[bright]) < 0.1



@pytest.mark.parametrize('limits', [{'m_kill': 1e-10}, {'v_kill': 34500.0}])
def testLightUntilGrainsEnd(limits):
    """ Check that the light does not depend on the time step if the grains end while they are bright, as the
        light is taken only until the mass or the speed at which a grain ends.
    """

    light = []
    for dt in [0.0005, 0.005]:
        const = erodingConstants(dt=dt, disruption_on=False, erosion_grain_fractions=True, **limits)
        light.append(np.sum([result[3] for result in MetSimErosion.runSimulation(const)[1]])*dt)

    assert np.isclose(light[0], light[1], rtol=5e-4)



@pytest.mark.parametrize('dt', [0.001, 0.005, 0.01])
def testEnergyBalance(dt):
    """ Check that the light of a meteor is the luminous efficiency times its kinetic energy and the energy
        from gravity, at any time step.
    """

    # Release all eroded mass, also the parts of a grain
    const = erodingConstants(dt=dt, lum_eff_type=0, lum_eff=0.7, erosion_grain_fractions=True)
    results = np.array(MetSimErosion.runSimulation(const)[1], dtype=np.float64)
    lum, ht_lead = results[:, 1], results[:, 11]

    # Take the fall from the beginning to the mean height of the light
    ht_mean = np.sum(lum*ht_lead)/np.sum(lum)
    energy = const.m_init*(const.v_init**2/2 + MetSimErosion.G0*(const.h_init - ht_mean))

    # Only a very small part of the energy is left in the slow fragments
    assert np.isclose(np.sum(lum)*dt, 0.7/100*energy, rtol=3e-4)



def testMassBalance():
    """ Check that the grains keep the mass of the meteoroid if nothing ablates. """

    # Erode without ablation, from which the main fragment ends before all grains slow down
    const = erodingConstants(sigma=0.0, erosion_sigma_change=0.0)
    results = np.array(MetSimErosion.runSimulation(const)[1], dtype=np.float64)
    mass_active, mass_main, ht_lead = results[:, 15], results[:, 16], results[:, 11]

    # Check that most of the mass is in the grains, before the smallest grains stop
    ht_check = 85000.0
    assert mass_main[ht_lead > ht_check][-1] < 0.5*const.m_init

    # Compare the active mass with the initial one
    assert np.allclose(mass_active[ht_lead > ht_check], const.m_init, rtol=1e-3)
