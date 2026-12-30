""" Tests that the plots and the fits of the MetSim GUI use the same observed points, and that the stations of
the fits can be chosen.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_VisiblePoints.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import os
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.MetSim.VisiblePoints import visibleLightCurves, visibleLengths, fitInputRows
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.Tests.OptionalModules import missingModuleReason
from wmpl.Utils.TrajConversions import altAz2RADec_vect


# A solved trajectory shipped with the repository (2019-10-23)
EXAMPLE_PICKLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), \
    "Dynesty", "examples", "20191023_091225", "20191023_091225_trajectory.pickle")

# Skip the tests of the window without PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
needsGUI = pytest.mark.skipif(PYQT5_MISSING is not None, reason=str(PYQT5_MISSING))



def makeObservations(station_id="A", magnitudes=(1.0, 0.0, 9.0, np.inf, np.nan, -1.0), \
    ignore_list=(0, 0, 0, 0, 0, 1)):
    """ Make the observations of one station of a trajectory.

    Keyword arguments:
        station_id: [str] Name of the station. "A" by default.
        magnitudes: [tuple of floats] Absolute magnitudes. By default two good ones, then a faint, an
            infinite, a missing and an ignored one.
        ignore_list: [tuple of ints] 1 for the ignored points. Only the last one by default.

    Return:
        [SimpleNamespace] Observations with the attributes which the GUI plots.
    """

    time_data = 0.1*np.arange(len(magnitudes))

    return SimpleNamespace(station_id=station_id, time_data=time_data, model_ht=90000 - 10000*time_data, \
        absolute_magnitudes=np.array(magnitudes), ignore_list=np.array(ignore_list), \
        state_vect_dist=15000*time_data, lag=-10*time_data)



def makeContainer(site="B", n_points=3, **kwargs):
    """ Make additional observations from a file.

    Keyword arguments:
        site: [str] Name of the station. "B" by default.
        n_points: [int] Number of points. 3 by default.
        kwargs: [dict] Other attributes of the container.

    Return:
        [SimpleNamespace] Container with the attributes which the GUI plots.
    """

    time_data = 0.1*np.arange(n_points)

    return SimpleNamespace(sites=[site], time_data={site: time_data}, \
        height_data={site: 90000 - 10000*time_data}, abs_mag_data={site: np.full(n_points, 9.0)}, \
        state_vect_dist_data={site: 15000*time_data}, lag_data={site: 0*time_data}, \
        used_data={site: np.ones(n_points, dtype=bool)}, **kwargs)



def testOnlyShownMagnitudesAreTaken():
    """ Faint and invalid magnitudes of the trajectory are left out, while their lengths stay, an ignored
        point only gives its magnitude, and the other files have no limit of the magnitude.
    """

    traj = SimpleNamespace(observations=[makeObservations()])

    light_curves = visibleLightCurves(traj, ecsv_obs=makeContainer())
    lengths = visibleLengths(traj, ecsv_obs=makeContainer())

    assert [points.key() for points in light_curves] == [('trajectory', "A", 0), ('ECSV', "B", 0)]
    assert list(light_curves[0].abs_mag_data) == [1.0, 0.0, -1.0]
    assert len(light_curves[1].abs_mag_data) == 3

    assert [len(points.len_data) for points in lengths] == [5, 3]



def testUnusedECSVPointsOnlyGiveTheirMagnitudes():
    """ The points of an ECSV file which are not used in the trajectory are in the light curve, but not in the
        lengths.
    """

    traj = SimpleNamespace(observations=[makeObservations()])
    ecsv_obs = makeContainer()
    ecsv_obs.used_data["B"][1] = False

    lengths = visibleLengths(traj, ecsv_obs=ecsv_obs)[1]

    assert len(visibleLightCurves(traj, ecsv_obs=ecsv_obs)[1].abs_mag_data) == 3
    assert np.allclose(lengths.time_data, [0.0, 0.2])
    assert np.allclose(lengths.len_data, [0.0, 3000.0])



def testLightCurveFileReplacesTheMagnitudes():
    """ A separate light curve file replaces the magnitudes of the trajectory, but not its lengths. """

    traj = SimpleNamespace(observations=[makeObservations()])

    light_curves = visibleLightCurves(traj, lc_data=makeContainer(n_points=4))
    rows = fitInputRows(light_curves, visibleLengths(traj))

    assert [points.key() for points in light_curves] == [('light curve', "B", 0)]
    assert np.sum(np.isfinite(rows[:, 1])) == 4
    assert np.sum(np.isfinite(rows[:, 3])) == 5

    # The rows are sorted from the top
    assert np.all(np.diff(rows[:, 0]) <= 0)



def testIgnoredPointsAreShownAtTheHeightsOfTheirTimes():
    """ The magnitude of a point which was ignored in the trajectory is shown at the height at which the
        meteor was at its time, and a station which was ignored as a whole is not shown.
    """

    obs = makeObservations(magnitudes=(1.0, -5.0, 0.0), ignore_list=(0, 1, 0))
    heights = np.array(obs.model_ht)
    obs.model_ht[1] += 3000.0
    rejected = makeObservations("rejected", ignore_list=6*(1,))

    light_curves = visibleLightCurves(SimpleNamespace(observations=[obs, rejected]))

    assert [points.station_id for points in light_curves] == ["A"]
    assert list(light_curves[0].abs_mag_data) == [1.0, -5.0, 0.0]
    assert np.allclose(light_curves[0].height_data, heights)



@pytest.mark.parametrize('mirfit', [False, True])
def testOnlyMirfitLengthsAreTaken(mirfit):
    """ The lengths of a .met file are only used if they were measured with mirfit. """

    traj = SimpleNamespace(observations=[makeObservations()])
    met_obs = makeContainer(met=SimpleNamespace(mirfit=mirfit))

    assert len(visibleLightCurves(traj, met_obs=met_obs)) == 2
    assert len(visibleLengths(traj, met_obs=met_obs)) == (2 if mirfit else 1)



def testRepeatedStationsAreSeparate():
    """ Two observations of the same station have different keys, which are the same for the magnitudes and
        the lengths also if the first one has no magnitudes.
    """

    traj = SimpleNamespace(observations=[makeObservations(magnitudes=6*[np.nan]), makeObservations()])

    assert [points.key() for points in visibleLengths(traj)] == [('trajectory', "A", 0), \
        ('trajectory', "A", 1)]
    assert [points.key() for points in visibleLightCurves(traj)] == [('trajectory', "A", 1)]



@needsGUI
@pytest.mark.parametrize('t_late', [0.0, 0.5])
def testLagOfAnECSVFileDoesNotDependOnItsReferenceTime(t_late):
    """ The times in ECSV files are relative to the first frame of the files, which can be later than the
        reference time of the trajectory. The station then gets the same times, lengths and lags as in the
        trajectory.
    """

    from wmpl.MetSim.GUI import ECSVObservations

    # Take one station of the trajectory as if it was loaded from an ECSV file
    traj = loadPickle(*os.path.split(EXAMPLE_PICKLE))
    obs = traj.observations[0]
    ra_data, dec_data = altAz2RADec_vect(obs.azim_data, obs.elev_data, obs.JD_data, obs.lat, obs.lon)
    meteor = SimpleNamespace(station_id=obs.station_id, time_data=obs.time_data - t_late, ra_data=ra_data, \
        dec_data=dec_data, mag_data=np.zeros(len(ra_data)), latitude=obs.lat, longitude=obs.lon, \
        height=obs.ele, ignore_list=np.arange(len(ra_data)) == 3)

    ecsv_obs = ECSVObservations((traj.jdt_ref + t_late/86400, [meteor]), traj)

    assert list(np.flatnonzero(~ecsv_obs.used_data[obs.station_id])) == [3]

    assert np.allclose(ecsv_obs.time_data[obs.station_id], obs.time_data, atol=1e-4)
    assert np.allclose(ecsv_obs.state_vect_dist_data[obs.station_id], obs.state_vect_dist, atol=5)
    assert np.allclose(ecsv_obs.lag_data[obs.station_id], obs.lag, atol=5)



def testObservationsWithoutLengths():
    """ USG data have a lag to plot but no lengths to fit, and no points give an empty input. """

    obs = makeObservations()
    obs.state_vect_dist = None
    lengths = visibleLengths(SimpleNamespace(observations=[obs]))

    assert len(lengths[0].lag_data) == 5
    assert fitInputRows([], lengths).shape == (0, 4)



@needsGUI
def testStationsOfTheFitsCanBeChosen(tmp_path):
    """ The fit gets the points which are drawn, and unchecking the length of a station removes its lengths
        from the fit, draws them faint and fits the time offset without them. A station with all points
        ignored is skipped.
    """

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    from wmpl.MetSim.FitWindow import STATION_LEN
    from wmpl.MetSim.GUI import MetSimGUI, UNUSED_POINTS_ALPHA

    app = QApplication.instance() or QApplication([])

    # Add a station which the solver rejected
    traj = loadPickle(*os.path.split(EXAMPLE_PICKLE))
    rejected = copy.deepcopy(traj.observations[0])
    rejected.station_id = "rejected"
    rejected.ignore_list = np.ones(len(rejected.time_data), dtype=int)
    traj.observations.append(rejected)

    savePickle(traj, str(tmp_path), "event_trajectory.pickle")
    gui = MetSimGUI(str(tmp_path/"event_trajectory.pickle"))


    # Every point of the fit is drawn in the plot of the magnitudes or of the lag
    rows = gui.fitInputData()
    light_curves, lengths = gui.visiblePoints()
    names = [points.station_id for points in light_curves]
    drawn = [line for line in gui.magnitudePlot.canvas.axes.lines if line.get_label() in names]

    assert len(drawn) == len(light_curves) > 1
    assert sum(len(line.get_xdata()) for line in drawn) == np.sum(np.isfinite(rows[:, 1]))

    names = [points.station_id for points in lengths]
    drawn = [line for line in gui.lagPlot.canvas.figure.axes[0].lines if line.get_label() in names]

    assert len(drawn) == len(lengths) > 1
    assert sum(len(line.get_xdata()) for line in drawn) == np.sum(np.isfinite(rows[:, 3]))


    # Run a simulation with a fitted time offset
    if not gui.checkBoxLagTimeOffset.isChecked():
        gui.checkBoxLagTimeOffset.click()

    gui.runSimulationGUI()


    # Uncheck the length of one station in the fit window
    gui.fitWindowButton.click()
    window = gui.fit_window
    row = window.station_keys.index(lengths[0].key())

    time_offset = gui.sim_time_offset
    window.station_table.item(row, STATION_LEN).setCheckState(Qt.Unchecked)

    rows_chosen = gui.fitInputData()
    assert np.sum(np.isfinite(rows_chosen[:, 1])) == np.sum(np.isfinite(rows[:, 1]))
    assert len(rows_chosen) == len(rows) - len(lengths[0].len_data)
    assert gui.sim_time_offset != time_offset

    lag_lines = gui.lagPlot.canvas.figure.axes[0].lines
    assert [line.get_alpha() for line in lag_lines if line.get_label() == lengths[0].station_id] \
        == [UNUSED_POINTS_ALPHA]

    # The line at the height of the wake is drawn again
    assert gui.lagPlotWakeLines[0] in list(lag_lines)


    # Check it again
    window.station_table.item(row, STATION_LEN).setCheckState(Qt.Checked)
    assert len(gui.fitInputData()) == len(rows)
    assert gui.sim_time_offset == time_offset

    gui.close()
    app.processEvents()
