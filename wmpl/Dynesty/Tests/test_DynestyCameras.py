""" Tests the camera files, which set the zero-magnitude power, the frame rate and the use of every station.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyCameras.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import os

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.Cameras import readCameraFile, matchCamera, findCameraFile, medianFrameRate
from wmpl.Dynesty.Likelihood import integrateLuminosity
from wmpl.Dynesty.Observations import ObservationData
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs
from wmpl.Dynesty.Tests.test_DynestySampleChecks import SAMPLE, logLikelihood


# Camera file with the settings used without a camera file
EMCCD_CAMO_FILE = os.path.join(os.path.dirname(os.path.abspath(DynestyMetSim.__file__)), 'cameras', \
    'EMCCD_CAMO.camera')



def loadExample(tmp_path=None, text=None, camera_file="", **kwargs):
    """ Load the example event with the given camera file.

    Keyword arguments:
        tmp_path: [Path object] Folder for the camera file. None by default.
        text: [str] Content of the camera file. None by default, when camera_file is used.
        camera_file: [str] Path to a camera file. Empty string by default.
        **kwargs: Options of ObservationData.

    Return:
        obs: [ObservationData object] Observations, ready for the likelihood.
    """

    if text is not None:
        camera_file = str(tmp_path/'test.camera')
        with open(camera_file, 'w') as f:
            f.write(text)

    obs = ObservationData([os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE)], camera_file=camera_file, **kwargs)

    # Set the options of a run
    obs.dt = 0.005
    obs.disruption_on = False
    obs.lum_eff_type = 5
    obs.fit_lag_time_offset = True
    obs.h_kill = min(np.min(obs.height_lum), np.min(obs.height_lag)) - 1000
    obs.v_kill = DynestyMetSim.defaultKillVelocity(obs.velocities, obs.time_lag, obs.v_init)

    return obs



def testReadCameraFile(tmp_path):
    """ Check that all settings are read, in any case and with comments. """

    camera_file = tmp_path/'test.camera'
    camera_file.write_text("# Comment\nID = 1G, 2G # EMCCD\np_0m = 935\nFPS = 32.5\ndata = LUM\nID = 01T\n" \
        "data = lag,lum\n\nID = 1K\ndata = none\n")

    assert readCameraFile(str(camera_file)) == [
        {'ids': ['1G', '2G'], 'P_0m': 935.0, 'fps': 32.5, 'data': ('lum', )},
        {'ids': ['01T'], 'P_0m': None, 'fps': None, 'data': ('lum', 'lag')},
        {'ids': ['1K'], 'P_0m': None, 'fps': None, 'data': ()},
        ]



@pytest.mark.parametrize('text, message', [
    ("", "no cameras"),
    ("P_0m = 840\n", "before the first ID"),
    ("ID = 1T\nP0m = 840\n", "cannot read the line"),
    ("ID = 1T\n840\n", "cannot read the line"),
    ("ID = 1T\nfps = 80\nfps = 32\n", "given twice"),
    ("ID =\nfps = 80\n", "no ID"),
    ("ID = 1T\nP_0m = -840\n", "not a positive number"),
    ("ID = 1T\nfps = fast\n", "not a positive number"),
    ("ID = 1T\ndata = lum,wake\n", "use lum, lag"),
    ("ID = 1T\ndata = none,lum\n", "use lum, lag"),
    ])
def testErrorsInCameraFile(tmp_path, text, message):
    """ Check that a mistake in the file is an error with a message which names the file. """

    camera_file = tmp_path/'test.camera'
    camera_file.write_text(text)

    with pytest.raises(ValueError, match=message) as error:
        readCameraFile(str(camera_file))

    assert 'test.camera' in str(error.value)



def testMatchCamera():
    """ Check that the full name goes before a part of it, and that two equal matches are an error. """

    cameras = [{'ids': ['1F', '2F']}, {'ids': ['HR001F']}, {'ids': ['HR']}]

    assert matchCamera('01F', cameras) is cameras[0]
    assert matchCamera('hr001f', cameras) is cameras[1]
    assert matchCamera('HR0002', cameras) is cameras[2]
    assert matchCamera('US0001', cameras) is None

    with pytest.raises(ValueError, match="HR002F matches several blocks"):
        matchCamera('HR002F', cameras)



def testFindCameraFile(tmp_path):
    """ Check that the given file is taken first, then the only one in the folder. """

    folder = str(tmp_path)
    given = tmp_path/'given.txt'
    given.write_text("")

    assert findCameraFile("", folder, ['a.prior']) == ""
    assert findCameraFile("", folder, ['a.prior', 'a.camera']) == os.path.join(folder, 'a.camera')
    assert findCameraFile(str(given), folder, ['a.camera']) == str(given)

    with pytest.raises(ValueError, match="several camera files"):
        findCameraFile("", folder, ['a.camera', 'b.camera'])

    with pytest.raises(ValueError, match="not found"):
        findCameraFile(os.path.join(folder, 'missing.camera'), folder, [])



def testMedianFrameRate():
    """ Check that missing and repeated frames do not change the frame rate. """

    assert np.isclose(medianFrameRate(np.array([0, 1, 2, 2, 3, 9, 10, 11])/25.0), 25.0)
    assert np.isnan(medianFrameRate(np.array([1.0])))



def testSameAsWithoutCameraFile():
    """ Check that the file with the default EMCCD and CAMO settings gives the same observations. """

    obs = loadExample()
    obs_camera = loadExample(camera_file=EMCCD_CAMO_FILE)

    for name, value in vars(obs).items():
        np.testing.assert_equal(getattr(obs_camera, name), value, err_msg=name)

    assert logLikelihood(SAMPLE, obs_camera) == logLikelihood(SAMPLE, obs)
    assert not hasattr(obs_camera, 'fps_lum_points')



def testChosenStations(tmp_path):
    """ Check that only the chosen stations are used, with the frame rate computed if it is not given. """

    obs = loadExample(tmp_path, "ID = 02T\nP_0m = 1000\n")

    assert set(obs.stations_lum) == {'02T'}
    assert set(obs.stations_lag) == {'02T'}
    assert obs.P_0m == 1000.0
    assert np.isclose(obs.fps_lum, 99.82, atol=0.01)
    assert np.isclose(obs.fps_lag, obs.fps_lum)
    assert np.allclose(obs.luminosity, 1000*10**(-0.4*obs.absolute_magnitudes))

    # The camera file goes before the prior file
    obs = loadExample(tmp_path, "ID = 02T\nfps = 50\n", fps_prior=25.0, P_0m_prior=500.0)
    assert obs.fps_lum == 50.0

    with pytest.raises(ValueError, match="None of the stations"):
        loadExample(tmp_path, "ID = US0001\n")



def testDifferentCamerasInTheLightCurve(tmp_path):
    """ Check that every station keeps its luminosity and its exposure. """

    text = "ID = 01G\nP_0m = {:d}\nfps = 32\ndata = lum\nID = 02T\nP_0m = 840\nfps = {:d}\n"
    obs = loadExample(tmp_path, text.format(935, 100))

    # The light curve of each station alone
    obs_emccd = loadExample(tmp_path, "ID = 01G\nP_0m = 935\nfps = 32\n")
    obs_camo = loadExample(tmp_path, "ID = 02T\nP_0m = 840\nfps = 100\n")
    for station, obs_station in (('01G', obs_emccd), ('02T', obs_camo)):
        mask = obs.stations_lum == station
        assert np.allclose(np.sort(obs.luminosity[mask]), np.sort(obs_station.luminosity))

    # The magnitudes are converted to the power of the station with more points
    assert obs.P_0m == 840.0
    assert np.allclose(obs.luminosity, 840*10**(-0.4*obs.absolute_magnitudes))
    assert np.array_equal(obs.fps_lum_points, np.where(obs.stations_lum == '01G', 32.0, 100.0))

    # The same exposure for all points gives the same likelihood as one frame rate
    log_likelihood = logLikelihood(SAMPLE, obs)
    assert np.isfinite(log_likelihood)
    obs_equal = loadExample(tmp_path, text.format(935, 32))
    obs_points = copy.deepcopy(obs_equal)
    obs_points.fps_lum_points = np.full(len(obs_points.time_lum), 32.0)
    assert logLikelihood(SAMPLE, obs_points) == logLikelihood(SAMPLE, obs_equal)
    assert logLikelihood(SAMPLE, obs_equal) != log_likelihood



def testExposureOfEveryFrame():
    """ Check that the light curve is averaged over the exposure of every frame. """

    time_arr = np.arange(0, 1, 0.001)
    time_frames = np.array([0.5, 0.5, 0.8])
    fps = np.array([10.0, 50.0, 20.0])

    luminosity, _ = integrateLuminosity(time_arr, time_frames, time_arr, 0.001, fps, 840.0)
    assert np.allclose(luminosity, time_frames - 0.5/fps, atol=0.001)

    for i in range(len(fps)):
        single, _ = integrateLuminosity(time_arr, time_frames[i:i + 1], time_arr, 0.001, fps[i], 840.0)
        assert single[0] == luminosity[i]



def testOnlyOneKindOfData(tmp_path):
    """ Check that data without a station is not available for the fit. """

    assert loadExample(tmp_path, "ID = 01G\ndata = lum\n").available_data == ('lum', )
    assert loadExample(tmp_path, "ID = 02T\n").available_data == ('lum', 'lag')

    # The initial mass is taken from the other stations if the station of the lag has no magnitudes
    obs = loadExample(tmp_path, "ID = 01T\ndata = lag\n")
    assert obs.available_data == ('lag', )
    assert set(obs.stations_lag) == {'01T'}
    assert '01T' not in obs.stations_lum
    assert obs.m_init > 0

    obs.fit_data = obs.available_data
    assert np.isfinite(logLikelihood(SAMPLE, obs))

    with pytest.raises(ValueError, match="has magnitudes"):
        loadExample(tmp_path, "ID = 01T\n")



def testRunKeepsItsCameras(tmp_path):
    """ Check that a run is not resumed with other stations, or with a camera file if it had none. """

    pytest.importorskip('dynesty')

    dynesty_file = tmp_path/'event.dynesty'
    assert DynestyMetSim.readRunCameras(str(dynesty_file)) is None

    marker_file = tmp_path/'event.dynesty.ground_frame'
    dynesty_file.write_text("")
    marker_text = "MetSim simulated relative to the ground\nFitted data: lum,lag\n"
    marker_file.write_text(marker_text)
    assert DynestyMetSim.readRunCameras(str(dynesty_file)) == ""

    with pytest.raises(ValueError, match="no camera file"):
        DynestyMetSim.dynestyMainRun(str(dynesty_file), makeObs(camera_settings="01T lag"), \
            [(1e4, 2e4)], {'v_init': []}, {})

    marker_file.write_text(marker_text + "Cameras: 01G lum; 01T lag\n")
    assert DynestyMetSim.readRunCameras(str(dynesty_file)) == "01G lum; 01T lag"

    with pytest.raises(ValueError, match="01G lum; 01T lag"):
        DynestyMetSim.dynestyMainRun(str(dynesty_file), makeObs(), [(1e4, 2e4)], {'v_init': []}, {})
