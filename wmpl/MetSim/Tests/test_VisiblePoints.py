""" Tests that the plots and the fits of the MetSim GUI use the same observed points, and that the stations of
the fits can be chosen.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_VisiblePoints.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.MetSim.VisiblePoints import visibleLightCurves, visibleLengths, fitInputRows
from wmpl.Utils.Tests.OptionalModules import missingModuleReason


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
        state_vect_dist_data={site: 15000*time_data}, lag_data={site: 0*time_data}, **kwargs)



def testOnlyShownMagnitudesAreTaken():
    """ Ignored, faint and invalid magnitudes of the trajectory are left out, while their lengths stay, and
        the other files have no limit of the magnitude.
    """

    traj = SimpleNamespace(observations=[makeObservations()])

    light_curves = visibleLightCurves(traj, ecsv_obs=makeContainer())
    lengths = visibleLengths(traj, ecsv_obs=makeContainer())

    assert [points.key() for points in light_curves] == [('trajectory', "A"), ('ECSV', "B")]
    assert list(light_curves[0].abs_mag_data) == [1.0, 0.0]
    assert len(light_curves[1].abs_mag_data) == 3

    assert [len(points.len_data) for points in lengths] == [5, 3]



def testLightCurveFileReplacesTheMagnitudes():
    """ A separate light curve file replaces the magnitudes of the trajectory, but not its lengths. """

    traj = SimpleNamespace(observations=[makeObservations()])

    light_curves = visibleLightCurves(traj, lc_data=makeContainer(n_points=4))
    rows = fitInputRows(light_curves, visibleLengths(traj))

    assert [points.key() for points in light_curves] == [('light curve', "B")]
    assert np.sum(np.isfinite(rows[:, 1])) == 4
    assert np.sum(np.isfinite(rows[:, 3])) == 5

    # The rows are sorted from the top
    assert np.all(np.diff(rows[:, 0]) <= 0)



@pytest.mark.parametrize('mirfit', [False, True])
def testOnlyMirfitLengthsAreTaken(mirfit):
    """ The lengths of a .met file are only used if they were measured with mirfit. """

    traj = SimpleNamespace(observations=[makeObservations()])
    met_obs = makeContainer(met=SimpleNamespace(mirfit=mirfit))

    assert len(visibleLightCurves(traj, met_obs=met_obs)) == 2
    assert len(visibleLengths(traj, met_obs=met_obs)) == (2 if mirfit else 1)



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
        from the fit, draws them faint and fits the time offset without them.
    """

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    from PyQt5.QtWidgets import QApplication
    from wmpl.MetSim.GUI import MetSimGUI, UNUSED_POINTS_ALPHA

    app = QApplication.instance() or QApplication([])

    traj_path = str(tmp_path/"event_trajectory.pickle")
    shutil.copy(EXAMPLE_PICKLE, traj_path)
    gui = MetSimGUI(traj_path)


    # Every point of the fit is drawn in the plot of the magnitudes or of the lag
    rows = gui.fitInputData()
    light_curves, lengths = gui.visiblePoints()
    names = [points.station_id for points in light_curves]
    drawn = [line for line in gui.magnitudePlot.canvas.axes.lines if line.get_label() in names]

    assert len(drawn) == len(light_curves) > 1
    assert sum(len(line.get_xdata()) for line in drawn) == np.sum(np.isfinite(rows[:, 1]))
    assert sum(len(points.len_data) for points in lengths) == np.sum(np.isfinite(rows[:, 3]))


    # Run a simulation with a fitted time offset
    if not gui.checkBoxLagTimeOffset.isChecked():
        gui.checkBoxLagTimeOffset.click()

    gui.runSimulationGUI()


    # Uncheck the length of one station
    gui.fitStationsButton.click()
    time_offset = gui.sim_time_offset
    key = ('len',) + lengths[0].key()
    gui.fit_stations_window.checkboxes[key].click()

    rows_chosen = gui.fitInputData()
    assert np.sum(np.isfinite(rows_chosen[:, 1])) == np.sum(np.isfinite(rows[:, 1]))
    assert len(rows_chosen) == len(rows) - len(lengths[0].len_data)
    assert gui.sim_time_offset != time_offset

    lag_lines = gui.lagPlot.canvas.figure.axes[0].lines
    assert [line.get_alpha() for line in lag_lines if line.get_label() == lengths[0].station_id] \
        == [UNUSED_POINTS_ALPHA]


    # Check it again
    gui.fit_stations_window.checkboxes[key].click()
    assert len(gui.fitInputData()) == len(rows)
    assert gui.sim_time_offset == time_offset

    gui.close()
    app.processEvents()
