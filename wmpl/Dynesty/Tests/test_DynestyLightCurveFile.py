""" Tests the light curve from a separate CSV file of the MetSim GUI.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyLightCurveFile.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import shutil

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.Likelihood import integrateLuminosity, logLikelihoodLum, runSimulationDynesty
from wmpl.Dynesty.Observations import NoLagError, NoLightCurveError, loadLightCurveFile
from wmpl.Dynesty.Tests.test_DynestyCameras import ignoreStations, loadExample
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs
from wmpl.Dynesty.Tests.test_DynestySampleChecks import SAMPLE, logLikelihood
from wmpl.MetSim.GUI import LightCurveContainer
from wmpl.Utils.Pickling import loadPickle, savePickle



def writeLightCurve(file_path, stations):
    """ Write a light curve file in the format of the MetSim GUI.

    Arguments:
        file_path: [str] Path to the file.
        stations: [dict] Lists of the times (s), heights (m) and absolute magnitudes of every station.

    Return:
        file_path: [str] Path to the file.
    """

    with open(file_path, 'w') as f:
        for station, columns in stations.items():
            f.write("# Station: {:s},,\n# Time (s), Height (km), Abs Magnitude\n".format(station))
            for time_value, height, mag in zip(*columns):
                f.write("{:.8f},{:.8f},{:.8f}\n".format(time_value, height/1000, mag))

    return str(file_path)



def exampleLightCurve(tmp_path, mag_offset=0.0):
    """ Write the light curve of the EMCCD cameras of the example event to a file.

    Arguments:
        tmp_path: [Path object] Folder for the file.

    Keyword arguments:
        mag_offset: [float] Value added to the magnitudes. 0 by default.

    Return:
        [str] Path to the file.
    """

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    stations = {obs.station_id: (obs.time_data, obs.model_ht, \
        np.array(obs.absolute_magnitudes) + mag_offset) for obs in traj.observations if 'G' in obs.station_id}

    return writeLightCurve(tmp_path/'lc.csv', stations)



def testStationNames(tmp_path):
    """ Check that the letters of the label in front of the station name are not taken out of the name. """

    columns = ([0, 1, 2], [9e4, 8e4, 7e4], [1, 0, 1])
    names = ['Sunshine', 'Valpovo', 'Station: S', 'on']
    lc_file = writeLightCurve(tmp_path/'lc.csv', {name: columns for name in names})

    assert LightCurveContainer(*os.path.split(lc_file)).sites == names



def testLoadLightCurveFile(tmp_path):
    """ Check the values of the light curve, and that the points and stations which cannot be used are left
        out.
    """

    lc_file = writeLightCurve(tmp_path/'lc.csv', { \
        'A': ([0.0, 0.1, 0.2, 0.3], [9e4, 8.8e4, 8.6e4, 8.4e4], [0.0, -5.0, np.nan, -2.5]), \
        'Marks': ([0.0, 9.0], [1e5, 2e4], [0.0, 0.0]), \
        'B': ([0.0, 0.5, 1.0], [9e4, 8e4, 7e4], [1.0, -1.0, 1.0])})

    lum_data, fps_stations = loadLightCurveFile(lc_file, 1000.0)

    assert list(lum_data['flag_station']) == 3*['A'] + 3*['B']
    assert np.allclose(lum_data['luminosity'][:3], [1e3, 1e5, 1e4])
    assert np.allclose(lum_data['height'][:3], [9e4, 8.8e4, 8.4e4])
    assert set(fps_stations) == {'A', 'B'} and np.isclose(fps_stations['B'], 2.0)



@pytest.mark.parametrize("n_points", [3, 20])
def testClocksOfTheStations(tmp_path, n_points):
    """ Check that stations with different clocks are aligned, also if one has only a few points. """

    time_data = np.linspace(0, 2, 60)
    heights = 110e3 - 10e3*time_data
    points = np.linspace(20, 50, n_points).astype(int)
    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': (time_data, heights, 0*time_data - 2.0), \
        'B': (time_data[points] + 5.0, heights[points] - 1.0, 0*time_data[points] - 2.0)})

    obs = loadExample(lc_file=lc_file, P_0m_prior=1500.0)
    assert set(obs.stations_lum) == {'A', 'B'}
    assert np.allclose(obs.height_lum, 110e3 - 10e3*obs.time_lum, atol=5.0)



def testStationWithoutCommonHeights(tmp_path, capsys):
    """ Check that there is a warning if the clock of a station cannot be compared. """

    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': ([0, 1, 2], [9e4, 8e4, 7e4], [0, 0, 0]), \
        'B': ([3, 4, 5], [6e4, 5e4, 4e4], [0, 0, 0])})
    loadLightCurveFile(lc_file, 1000.0)

    assert "B has no heights in common with A" in capsys.readouterr().out



def testPickPositionAtGaps(tmp_path):
    """ Check that the pick position moves a point after a gap by a part of one frame, and not of the gap. """

    time_data = np.delete(np.arange(0, 2, 0.04), np.arange(10, 30))
    heights = 110e3 - 10e3*time_data
    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': (time_data, heights, 0*time_data - 2.0)})

    obs = loadExample(lc_file=lc_file, P_0m_prior=1500.0, pick_position=0.5)
    assert np.allclose(obs.height_lum - heights, -0.5*400, atol=0.1)



@pytest.mark.parametrize("pick_position", [0.0, 0.5, 1.0])
def testPickPositionOfTheFrames(tmp_path, pick_position):
    """ Check that a simulation fits its own light curve for every pick position in the frames. """

    obs = loadExample()
    sr = runSimulationDynesty(list(SAMPLE.values()), obs, list(SAMPLE), {})

    # Average the light over frames in the bright part of the light curve
    exposure = 0.04
    time_end = np.arange(0.7, 1.2, exposure)
    luminosity, _ = integrateLuminosity(sr.time_arr, time_end, sr.luminosity_arr, sr.const.dt, 1/exposure, \
        obs.P_0m)

    # Take the height which the meteor had at the picked position, 0 for the end of the frame
    heights = np.interp(time_end - pick_position*exposure, sr.time_arr, sr.leading_frag_height_arr)
    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': (time_end, heights, \
        -2.5*np.log10(luminosity/obs.P_0m))})

    obs_file = loadExample(lc_file=lc_file, P_0m_prior=obs.P_0m, pick_position=pick_position)
    assert np.allclose(obs_file.luminosity, luminosity)
    obs_file.noise_lum = 0.01*np.max(luminosity)

    # Compare with the likelihood of a perfect fit
    log_likelihood = logLikelihoodLum(sr, obs_file)
    chi2 = -2*log_likelihood - len(luminosity)*np.log(2*np.pi*obs_file.noise_lum**2)
    assert chi2 < 0.01



@pytest.mark.parametrize("text, message", [("# Station: A\n1,2\n", "could not be read"), \
    ("# Station: A\n1,90,x\n", "could not be read"), ("1,90,0\n2,80,0\n3,70,0\n", "at least 3 points"), \
    ("# Station: A\n1,90,0\n2,80,0\n", "at least 3 points"), \
    (2*"# Station: A\n1,90,0\n2,80,0\n3,70,0\n", "more than once")])
def testErrorsInLightCurveFile(tmp_path, text, message):
    """ Check that a file which cannot be used gives a message. """

    lc_file = tmp_path/'lc.csv'
    lc_file.write_text(text)
    with pytest.raises(NoLightCurveError, match=message):
        loadLightCurveFile(str(lc_file), 1000.0)

    with pytest.raises(NoLightCurveError, match="not found"):
        loadLightCurveFile(str(tmp_path/'other.csv'), 1000.0)



def testSameAsInTheTrajectory(tmp_path):
    """ Check that the light curve of the trajectory gives the same likelihood if it is read from a file. """

    obs, obs_file = loadExample(), loadExample(lc_file=exampleLightCurve(tmp_path), P_0m_prior=935.0)

    assert np.allclose(obs_file.luminosity, obs.luminosity)
    assert np.allclose(obs_file.height_lum, obs.height_lum)
    assert np.allclose(obs_file.time_lum, obs.time_lum, atol=1e-6)
    assert np.array_equal(obs_file.lag, obs.lag)
    assert np.isclose(obs_file.m_init, obs.m_init, rtol=1e-3)

    # The default frame rate of the EMCCD cameras is rounded
    assert np.isclose(obs_file.fps_lum, obs.fps_lum, rtol=0.02)
    obs_file.fps_lum = obs.fps_lum
    obs_file.__dict__.pop('fps_lum_points', None)

    assert np.isclose(logLikelihood(SAMPLE, obs_file), logLikelihood(SAMPLE, obs), rtol=1e-5)



def testNoLightCurveInTheTrajectory(tmp_path):
    """ Check that an event without a light curve in the trajectory can be used with a file. """

    lc_file = exampleLightCurve(tmp_path, mag_offset=-5.0)

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs in traj.observations:
        obs.absolute_magnitudes = None
    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    with pytest.raises(NoLightCurveError, match="--lc"):
        loadExample(folder=str(tmp_path))

    obs = loadExample(folder=str(tmp_path), lc_file=lc_file, P_0m_prior=1500.0)
    assert obs.P_0m == 1500.0
    assert np.isclose(np.min(obs.absolute_magnitudes), np.min(loadExample().absolute_magnitudes) - 5.0)
    assert np.isclose(np.max(obs.luminosity), 1500*10**(-0.4*np.min(obs.absolute_magnitudes)))



def testAllLagPointsIgnored(tmp_path):
    """ Check that an event with a light curve from a file, but with all points ignored, is a clear error. """

    lc_file = exampleLightCurve(tmp_path)
    ignoreStations(tmp_path, ['01T', '02T', '01G', '02G'])

    for use_all_cameras in (False, True):
        with pytest.raises(NoLagError, match="used for the lag are ignored"):
            loadExample(folder=str(tmp_path), lc_file=lc_file, use_all_cameras=use_all_cameras)



def testLightCurveNoise(tmp_path):
    """ Check that the noise is computed from the scatter of the points, and not from flares. """

    rng = np.random.default_rng(1)
    time_data = np.arange(0, 6, 0.03)
    lum = 2e5*np.exp(-0.5*((time_data - 3)/1.0)**2) + 1e6*(np.abs(time_data - 4) < 0.05)
    lum = np.maximum(lum + rng.normal(0, 3000, len(lum)), 10.0)

    heights = np.linspace(115e3, 95e3, len(time_data))
    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': (time_data, heights, -2.5*np.log10(lum/1500))})
    obs = loadExample(lc_file=lc_file, P_0m_prior=1500.0, lum_noise_prior=np.nan)

    assert 2000 < obs.noise_lum < 4000

    # Use a part of the luminosity if there is no scatter
    lc_file = writeLightCurve(tmp_path/'lc.csv', {'A': (time_data, heights, 0*time_data - 5.0)})
    obs = loadExample(lc_file=lc_file, P_0m_prior=1500.0, lum_noise_prior=np.nan)
    assert np.isclose(obs.noise_lum, 0.1*1500*100)



def testCameraFileAndLightCurveFile(tmp_path):
    """ Check that the camera file then only chooses the stations of the lag. """

    lc_file = exampleLightCurve(tmp_path)
    obs = loadExample(tmp_path, "ID = 02T\nP_0m = 1000\nfps = 90\ndata = lag\n", lc_file=lc_file)

    assert set(obs.stations_lag) == {'02T'} and obs.fps_lag == 90.0
    assert set(obs.stations_lum) == {'01G', '02G'}
    assert obs.available_data == ('lum', 'lag')
    assert "02T lag" in obs.camera_settings and "light curve file" in obs.camera_settings

    # The power of the camera does not belong to the light curve in the file
    assert obs.P_0m == 840
    assert "P_0m=840" in obs.camera_settings



def testChangedFileIsAnotherRun(tmp_path):
    """ Check that a run is only resumed with the same content of the light curve file, under any name. """

    settings = [loadExample(lc_file=exampleLightCurve(tmp_path, offset)).camera_settings \
        for offset in (0.0, 0.0, 0.1)]

    assert settings[0] == settings[1] != settings[2]

    renamed_file = shutil.copy(str(tmp_path/'lc.csv'), str(tmp_path/'other.txt'))
    assert loadExample(lc_file=renamed_file).camera_settings == settings[2]



def testKillHeight():
    """ Check that the simulations do not end above the lowest fitted observation. """

    obs = makeObs(height_lum=np.array([9e4, 3e4]), height_lag=np.array([9e4, 4e4]), fit_data=('lum', 'lag'))

    assert DynestyMetSim.lowerKillHeight(obs, {'h_kill': 35e3, 'rho': 1.0}) == {'h_kill': 29e3, 'rho': 1.0}
    assert DynestyMetSim.lowerKillHeight(obs, {'h_kill': 29.9e3}) == {'h_kill': 29.9e3}
    assert DynestyMetSim.lowerKillHeight(obs, {'rho': 1.0}) == {'rho': 1.0}

    obs.fit_data = ('lag',)
    assert DynestyMetSim.lowerKillHeight(obs, {'h_kill': 35e3}) == {'h_kill': 35e3}



def testRunWithLightCurveFile(tmp_path):
    """ Check that the light curve file is used and saved by a run, and only for one event. """

    pytest.importorskip('dynesty')

    lc_file = exampleLightCurve(tmp_path)
    prior_file = os.path.join(EXAMPLE_DIR, 'stony_meteoroid.prior')
    for name in ('one', 'two'):
        os.makedirs(str(tmp_path/'in'/name))
        shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), str(tmp_path/'in'/name))

    DynestyMetSim.setupDirAndRunDynesty(str(tmp_path/'in'/'one'), output_dir=str(tmp_path/'out'), \
        prior=prior_file, only_plot=True, cores=1, lc_file=lc_file)
    assert len(list((tmp_path/'out').glob('**/lc.csv'))) == 1

    with pytest.raises(SystemExit, match="only for one event"):
        DynestyMetSim.setupDirAndRunDynesty("{},{}".format(tmp_path/'in'/'one', tmp_path/'in'/'two'), \
            output_dir=str(tmp_path/'out2'), prior=prior_file, only_plot=True, cores=1, lc_file=lc_file)

    with pytest.raises(SystemExit, match="not found"):
        DynestyMetSim.setupDirAndRunDynesty(str(tmp_path/'in'/'one'), only_plot=True, lc_file="none.csv")
