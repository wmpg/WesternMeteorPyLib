""" Tests of drag_initial_velocity_method for faint-meteor early-deceleration reconstruction, automatic
    upgrade to full_drag_fit on gated events and on meteors which decelerate from their first point,
    photometric-mass fallback, Monte Carlo propagation, and correlator wiring.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_DragInitialVelocityMethod.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

from wmpl.Trajectory.CorrelateEngine import TrajectoryConstraints, TrajectoryCorrelator
from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, JDT_REF, STATIONS, observeMeteor, \
    observeStraightMeteor
from wmpl.Trajectory.Trajectory import (
    DRAG_AUTO_MAX_ENTRY_ANGLE,
    DRAG_EARLY_ZERO_FRAC,
    DRAG_INITIAL_VELOCITY_METHODS,
    DRAG_LATE_K_MAX,
    DRAG_PHOTOMETRIC_K_MAX,
    DRAG_PHOTOMETRIC_K_MIN,
    Trajectory,
)


# High-altitude steep faint meteor (above 50 km, > 10 deg entry angle, < 2 s duration) so dragFitNeeded() is
#   False and the faint-meteor early-deceleration methods are exercised directly
def _makeFaintMeteor(k0=0.8, k1=1.6, v_init=30000.0, ht_beg=105.0, elev=45.0, duration=0.9):
    """ Build a synthetic high-altitude eroding faint meteor.

    Keyword arguments:
        k0: [float] Initial ballistic coefficient (m^2/kg). 0.8 by default.
        k1: [float] Late ballistic coefficient (m^2/kg). 1.6 by default.
        v_init: [float] Initial speed at ht_beg (m/s). 30000.0 by default.
        ht_beg: [float] Beginning height (km). 105.0 by default.
        elev: [float] Entry elevation angle (deg). 45.0 by default.
        duration: [float] Observed duration (s). 0.9 by default.

    Return:
        meteor: [DragMeteor object] Synthetic meteor instance.
    """

    return DragMeteor(v_init, ht_beg, elev, k0, k1, 0.45, duration, ground_drag=True)



def _attachSyntheticMagnitudes(traj, app_mag=1.5):
    """ Attach synthetic apparent magnitudes to all observations of a trajectory before running.

    Arguments:
        traj: [Trajectory object] Trajectory instance populated with observations.

    Keyword arguments:
        app_mag: [float] Constant apparent magnitude to assign to every point. 1.5 by default.
    """

    for obs in traj.observations:
        obs.magnitudes = np.full(len(obs.time_data), float(app_mag), dtype=np.float64)



def testInvalidMethodRaisesValueError():
    """ An unrecognized drag_initial_velocity_method raises ValueError on initialization. """

    with pytest.raises(ValueError, match='drag_initial_velocity_method'):
        Trajectory(JDT_REF, drag_initial_velocity_method='not_a_valid_method')

    assert 'full_drag_fit' in DRAG_INITIAL_VELOCITY_METHODS
    assert 'constant_early_velocity' in DRAG_INITIAL_VELOCITY_METHODS
    assert 'early_decel_from_late_drag' in DRAG_INITIAL_VELOCITY_METHODS
    assert 'early_decel_from_photometric_mass' in DRAG_INITIAL_VELOCITY_METHODS



def testConstantEarlyVelocityZeroesEarlyDragWithoutBackCorrection():
    """ constant_early_velocity masks drag over the initial prefix, keeps physical rho intact, and applies
        no back-correction.
    """

    meteor = _makeFaintMeteor()
    traj = observeMeteor(meteor, noise=15.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='constant_early_velocity')

    assert not traj.dragFitNeeded()
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    assert traj is not None
    assert traj.drag_initial_velocity_method_used == 'constant_early_velocity'
    assert traj.drag_dv_early == 0.0
    assert traj.drag_k_early is None
    assert traj.drag_timing_fit.zero_drag_frac == pytest.approx(DRAG_EARLY_ZERO_FRAC)

    # Physical rho remains strictly positive everywhere while rho_fit is masked over the initial prefix
    assert np.all(traj.drag_timing_fit.rho > 0.0)
    assert traj.drag_timing_fit.rho_fit[0] == 0.0
    assert traj.drag_timing_fit.rho_fit[-1] == pytest.approx(traj.drag_timing_fit.rho[-1])
    assert traj.pre_atm_info['applied'] is False



def testEarlyDecelFromLateDragRecoversDeceleratingMeteorWithoutPhotometry():
    """ early_decel_from_late_drag requires no photometry, caps K_early, and reduces the constant-velocity
        deceleration underestimate on a decelerating faint meteor.
    """

    v_true = 28000.0
    meteor = _makeFaintMeteor(k0=0.9, k1=1.8, v_init=v_true, ht_beg=100.0, elev=40.0, duration=0.95)
    traj_const = observeMeteor(meteor, noise=10.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='constant_early_velocity')
    traj_late = observeMeteor(meteor, noise=10.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='early_decel_from_late_drag')

    with contextlib.redirect_stdout(io.StringIO()):
        traj_const = traj_const.run()
        traj_late = traj_late.run()

    assert traj_late is not None
    assert traj_late.drag_initial_velocity_method_used == 'early_decel_from_late_drag'
    assert traj_late.drag_k_early is not None
    assert 0.0 < traj_late.drag_k_early <= DRAG_LATE_K_MAX
    assert traj_late.drag_dv_early > 0.0
    assert traj_late.v_init > traj_const.v_init
    assert abs(traj_late.v_init - v_true) < abs(traj_const.v_init - v_true)



def testEarlyDecelFromPhotometricMassAndMissingPhotometryFallback():
    """ early_decel_from_photometric_mass uses photometric-mass K_body when magnitudes are present and
        falls back cleanly to the late-drag estimate when magnitudes are absent.
    """

    meteor = _makeFaintMeteor(k0=0.8, k1=1.6, v_init=30000.0, ht_beg=100.0, elev=45.0, duration=0.9)

    # With synthetic magnitudes attached: uses photometric mass scaling
    traj_phot = observeMeteor(meteor, noise=10.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='early_decel_from_photometric_mass')
    _attachSyntheticMagnitudes(traj_phot, app_mag=2.5)
    with contextlib.redirect_stdout(io.StringIO()):
        traj_phot = traj_phot.run()

    assert traj_phot is not None
    assert traj_phot.drag_initial_velocity_method_used == 'early_decel_from_photometric_mass'
    assert traj_phot.drag_k_early is not None
    assert DRAG_PHOTOMETRIC_K_MIN <= traj_phot.drag_k_early <= DRAG_PHOTOMETRIC_K_MAX
    assert traj_phot.drag_dv_early > 0.0

    # Without magnitudes: falls back to the photometry-free late-drag estimate identically
    traj_nomag = observeMeteor(meteor, noise=10.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='early_decel_from_photometric_mass')
    traj_late = observeMeteor(meteor, noise=10.0, fps=25.0, stations=STATIONS, \
        drag_initial_velocity_method='early_decel_from_late_drag')
    with contextlib.redirect_stdout(io.StringIO()):
        traj_nomag = traj_nomag.run()
        traj_late = traj_late.run()

    assert traj_nomag is not None
    assert traj_nomag.drag_k_early == pytest.approx(traj_late.drag_k_early)
    assert traj_nomag.v_init == pytest.approx(traj_late.v_init)



def testGatedEventsAutomaticallyUpgradeToFullDragFit():
    """ Shallow entry angles (<= 10 deg), unobserved gaps, and long deep meteors automatically upgrade to
        full_drag_fit even when early_decel_from_late_drag is configured.
    """

    # 1. Shallow entry angle below DRAG_AUTO_MAX_ENTRY_ANGLE
    traj_shallow, _, _ = observeStraightMeteor(duration=0.8, elevation=DRAG_AUTO_MAX_ENTRY_ANGLE - 3.0, \
        drag_fit_timing=True, drag_initial_velocity_method='early_decel_from_late_drag')
    assert traj_shallow.dragFitNeeded()
    with contextlib.redirect_stdout(io.StringIO()):
        traj_shallow = traj_shallow.run()
    assert traj_shallow.drag_initial_velocity_method_used == 'full_drag_fit'
    assert traj_shallow.drag_timing_fit.zero_drag_frac == 0.0

    # 2. Unobserved middle gap across all stations
    traj_gap, _, _ = observeStraightMeteor(duration=0.8, drag_fit_timing=True, \
        drag_initial_velocity_method='early_decel_from_late_drag')
    for obs in traj_gap.observations:
        gap = (obs.time_data > 0.3) & (obs.time_data < 0.5)
        obs.ignore_list = np.where(gap, 1, obs.ignore_list)
    assert traj_gap.dragFitNeeded()
    with contextlib.redirect_stdout(io.StringIO()):
        traj_gap = traj_gap.run()
    assert traj_gap.drag_initial_velocity_method_used == 'full_drag_fit'
    assert traj_gap.drag_timing_fit.zero_drag_frac == 0.0

    # 3. Long deep meteor (> 2 s, end height < 50 km)
    traj_deep, _, _ = observeStraightMeteor(duration=2.5, drag_fit_timing=True, \
        drag_initial_velocity_method='early_decel_from_late_drag')
    assert traj_deep.dragFitNeeded()
    with contextlib.redirect_stdout(io.StringIO()):
        traj_deep = traj_deep.run()
    assert traj_deep.drag_initial_velocity_method_used == 'full_drag_fit'
    assert traj_deep.drag_timing_fit.zero_drag_frac == 0.0



def testDecelerationFromFirstPointUsesFullDragFit():
    """ A short meteor which is first seen at 68 km, when it already decelerates strongly, is solved with
        full_drag_fit, and keeps it in the Monte Carlo runs.
    """

    meteor = DragMeteor(17000.0, 105.0, 45.0, 0.1, 0.1, 4.4, 5.4, ground_drag=True)
    v_true = meteor.velocityAtTime(0.0)

    traj = observeMeteor(meteor, noise=30.0, stations=STATIONS, monte_carlo=True, mc_runs=5, mc_cores=1, \
        drag_initial_velocity_method='early_decel_from_late_drag')
    assert not traj.dragFitNeeded()
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    assert traj.drag_initial_velocity_method_used == 'full_drag_fit'
    assert traj.drag_timing_fit.zero_drag_frac == 0.0
    assert abs(traj.v_init - v_true) < 200.0

    for mc_traj in traj.uncertainties.mc_traj_list:
        assert mc_traj.drag_initial_velocity_method_used == 'full_drag_fit'
        assert mc_traj.drag_timing_fit.zero_drag_frac == 0.0



def testUnrealisticEarlyDragKeepsFaintMeteorMethod():
    """ A high meteor with an error at its first points, which would need an unrealistic drag there, keeps the
        faint-meteor method.
    """

    # Pick the first points of all stations behind the meteor
    delays = {station[0]: (lambda time_arr: 0.02*np.exp(-np.asarray(time_arr)/0.08)) for station in STATIONS}
    traj = observeMeteor(_makeFaintMeteor(k0=0.1, k1=0.1), noise=10.0, stations=STATIONS, delays=delays, \
        drag_initial_velocity_method='early_decel_from_late_drag')
    traj_full = observeMeteor(_makeFaintMeteor(k0=0.1, k1=0.1), noise=10.0, stations=STATIONS, \
        delays=delays, drag_initial_velocity_method='full_drag_fit')
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()
        traj_full = traj_full.run()

    print("K at the first point:", traj_full.drag_timing_fit.ballisticCoeffAtFrac(0.0))
    print("Initial speeds:", traj.v_init, traj_full.v_init)
    assert traj_full.drag_timing_fit.ballisticCoeffAtFrac(0.0) > DRAG_LATE_K_MAX
    assert traj.drag_initial_velocity_method_used == 'early_decel_from_late_drag'



def testMonteCarloPropagatesEarlyDecelCorrectionAndReport(tmp_path):
    """ Monte Carlo runs preserve the nominal early-deceleration method, produce positive v_init
        uncertainty, and record the method in the text report.
    """

    meteor = _makeFaintMeteor(k0=0.8, k1=1.6, v_init=30000.0, ht_beg=100.0, elev=45.0, duration=0.9)
    traj = observeMeteor(meteor, noise=15.0, fps=25.0, stations=STATIONS, monte_carlo=True, mc_runs=4, \
        mc_runs_max=8, mc_cores=1, geometric_uncert=True, output_dir=str(tmp_path), \
        drag_initial_velocity_method='early_decel_from_late_drag')

    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    assert traj is not None
    assert traj.drag_initial_velocity_method_used == 'early_decel_from_late_drag'
    assert traj.uncertainties is not None
    assert traj.uncertainties.v_init > 0.0

    # Verify saveReport writes the Early v_init summary line cleanly
    traj.saveReport(str(tmp_path), 'test_faint_report.txt', verbose=False)
    report_path = os.path.join(str(tmp_path), 'test_faint_report.txt')
    with open(report_path, 'r') as f:
        report_txt = f.read()
    assert 'Early v_init' in report_txt
    assert 'early_decel_from_late_drag' in report_txt



def testCorrelateConstraintsForwardMethod():
    """ TrajectoryConstraints defaults to photometry-free early_decel_from_late_drag and forwards the
        configured method to Trajectory objects created by initTrajectory().
    """

    tc_cfg = TrajectoryConstraints()
    assert tc_cfg.drag_fit_timing is True
    assert tc_cfg.drag_initial_velocity_method == 'early_decel_from_late_drag'

    tc_cfg.drag_initial_velocity_method = 'early_decel_from_photometric_mass'
    corr = TrajectoryCorrelator(None, tc_cfg, 0.4)
    traj = corr.initTrajectory(JDT_REF, 10, verbose=False)
    assert traj.drag_fit_timing is True
    assert traj.drag_initial_velocity_method == 'early_decel_from_photometric_mass'
