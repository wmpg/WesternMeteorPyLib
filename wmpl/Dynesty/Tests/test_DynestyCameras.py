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
from wmpl.Dynesty.Cameras import CameraFileError, readCameraFile, matchCamera, findCameraFile, medianFrameRate
from wmpl.Dynesty.Likelihood import integrateLuminosity
from wmpl.Dynesty.Observations import NoLagError, ObservationData
from wmpl.Dynesty.Plots import applyCameraExposures
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs
from wmpl.Dynesty.Tests.test_DynestySampleChecks import SAMPLE, logLikelihood
from wmpl.Utils.Pickling import loadPickle, savePickle


# Camera file with the settings used without a camera file
EMCCD_CAMO_FILE = os.path.join(os.path.dirname(os.path.abspath(DynestyMetSim.__file__)), 'cameras', \
    'EMCCD_CAMO.camera')

# Prior file with a value for all parameters
PRIOR_FILE = os.path.join(os.path.dirname(os.path.dirname(EMCCD_CAMO_FILE)), 'priors', \
    'stony_meteoroid_SingleBody.prior')



def loadExample(tmp_path=None, text=None, camera_file="", folder=EXAMPLE_DIR, **kwargs):
    """ Load the example event with the given camera file.

    Keyword arguments:
        tmp_path: [Path object] Folder for the camera file. None by default.
        text: [str] Content of the camera file. None by default, when camera_file is used.
        camera_file: [str] Path to a camera file. Empty string by default.
        folder: [str] Folder of the pickle file. The example of the repository by default.
        **kwargs: Options of ObservationData.

    Return:
        obs: [ObservationData object] Observations, ready for the likelihood.
    """

    if text is not None:
        camera_file = str(tmp_path/'test.camera')
        with open(camera_file, 'w') as f:
            f.write(text)

    obs = ObservationData([os.path.join(folder, EXAMPLE_PICKLE)], camera_file=camera_file, **kwargs)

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
    """ Check that the given file is taken first, then the only one in the folders. """

    folders = [str(tmp_path/'emccd'), str(tmp_path/'camo')]
    for folder in folders:
        os.mkdir(folder)

    given = tmp_path/'given.txt'
    given.write_text("")
    assert findCameraFile("", folders) == ""

    camera_file = tmp_path/'camo'/'a.camera'
    camera_file.write_text("ID = 1T")
    assert findCameraFile("", folders) == str(camera_file)
    assert findCameraFile(str(given), folders) == str(given)

    # The same file in both folders is not a problem
    (tmp_path/'emccd'/'b.camera').write_text("ID = 1T")
    assert findCameraFile("", folders) == str(tmp_path/'emccd'/'b.camera')

    (tmp_path/'emccd'/'b.camera').write_text("ID = 2T")
    with pytest.raises(CameraFileError, match="several camera files"):
        findCameraFile("", folders)

    with pytest.raises(CameraFileError, match="not found"):
        findCameraFile(str(tmp_path/'missing.camera'), folders)



def testMedianFrameRate():
    """ Check that missing and repeated frames, and files with other clocks do not change the frame rate. """

    time_data = np.array([0, 1, 2, 2, 3, 9, 10, 11])/25.0
    files = np.array(['a']*len(time_data))
    assert np.isclose(medianFrameRate(time_data, files), 25.0)

    for offset in (0, 1e-9, 0.003):
        assert np.isclose(medianFrameRate(np.concatenate([time_data, time_data + offset]), \
            np.concatenate([files, np.array(['b']*len(time_data))])), 25.0)

    # A file with one frame is not used
    assert np.isnan(medianFrameRate(np.array([1.0, 1.01]), np.array(['a', 'b'])))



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

    # The camera file goes before the prior file, and the prior file before the name of the station
    obs = loadExample(tmp_path, "ID = 02T\nfps = 50\nP_0m = 1000\n", fps_prior=25.0, P_0m_prior=500.0)
    assert (obs.fps_lum, obs.P_0m) == (50.0, 1000.0)
    obs = loadExample(tmp_path, "ID = 02T\n", fps_prior=25.0, P_0m_prior=500.0)
    assert (obs.fps_lum, obs.P_0m) == (25.0, 500.0)
    assert loadExample(tmp_path, "ID = 02T\n").P_0m == 840.0

    with pytest.raises(CameraFileError, match="None of the stations"):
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



def testMainStationHasMagnitudes(tmp_path):
    """ Check that a station without magnitudes does not give the settings of the light curve. """

    # 01T has more points than 01G, but no magnitudes
    obs = loadExample(tmp_path, "ID = 01G\nP_0m = 935\nfps = 32\nID = 01T\nP_0m = 840\nfps = 100\n")

    assert set(obs.stations_lum) == {'01G'}
    assert (obs.P_0m, obs.fps_lum, obs.fps_lag) == (935.0, 32.0, 100.0)

    obs_emccd = loadExample(tmp_path, "ID = 01G\nP_0m = 935\nfps = 32\n")
    assert np.array_equal(obs.absolute_magnitudes, obs_emccd.absolute_magnitudes)



@pytest.mark.parametrize("settings", [{}, {'use_all_cameras': True}, {'camera_file': EMCCD_CAMO_FILE}])
def testIgnoredPointsOnlyGiveTheirMagnitudes(tmp_path, settings):
    """ Check that the points which are ignored in the trajectory are not in the lag, but stay in the light
        curve, at the height at which the meteor was at their times instead of the one of their positions.
    """

    # Ignore every third point between the first and the last one, with positions far off
    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs_traj in traj.observations:
        obs_traj.ignore_list = np.array(obs_traj.ignore_list)
        obs_traj.ignore_list[1:-1:3] = 1
        obs_traj.model_ht = np.array(obs_traj.model_ht)
        obs_traj.model_ht[1:-1:3] += 5000.0

    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    obs_all = loadExample(**settings)
    obs = loadExample(folder=str(tmp_path), **settings)

    # Compare the light curves in the order of the stations and times
    order, order_all = [np.lexsort((data.time_lum, data.stations_lum)) for data in (obs, obs_all)]
    assert np.allclose(obs.absolute_magnitudes[order], obs_all.absolute_magnitudes[order_all])
    assert np.allclose(obs.height_lum[order], obs_all.height_lum[order_all], atol=200)
    assert np.isclose(obs.m_init, obs_all.m_init)

    # Count the points of the lag which are not ignored
    n_used = sum([np.count_nonzero(obs_traj.ignore_list == 0) for obs_traj in traj.observations \
        if obs_traj.station_id in obs.stations_lag])
    assert len(obs.lag) == n_used < len(obs_all.lag)

    # The frame rate does not depend on the ignored points
    assert (obs.fps_lum, obs.fps_lag) == (obs_all.fps_lum, obs_all.fps_lag)



def ignoreStations(tmp_path, stations):
    """ Save the example event with all points of the given stations ignored.

    Arguments:
        tmp_path: [Path object] Folder for the file.
        stations: [list of str] Names of the stations.
    """

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs_traj in traj.observations:
        if obs_traj.station_id in stations:
            obs_traj.ignore_list = np.ones(len(obs_traj.time_data), dtype=int)

    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)



@pytest.mark.parametrize("settings", [{}, {'camera_file': EMCCD_CAMO_FILE}])
def testIgnoredStationsAreNotInTheLightCurve(tmp_path, settings):
    """ Check that a station with all points ignored gives no magnitudes, neither for the initial mass. """

    ignoreStations(tmp_path, ['02G'])
    obs = loadExample(folder=str(tmp_path), **settings)
    assert set(loadExample(**settings).stations_lum) == {'01G', '02G'}
    assert set(obs.stations_lum) == {'01G'}

    # Take the light curve of the other station alone
    text = "ID = 1G\nP_0m = 935\nfps = 32\nID = 1T,2T\nP_0m = 840\nfps = 100\ndata = lag\n"
    assert np.isclose(obs.m_init, loadExample(tmp_path, text).m_init)



def testIgnoredStationsAreNotUsedForTheLag(tmp_path):
    """ Check that the frame rate of the lag is not taken from a station with all points ignored, and that the
        other stations are used alone.
    """

    # Ignore the station with the most points
    ignoreStations(tmp_path, ['02T'])
    text = "ID = 1G,2G\nP_0m = 935\nfps = 32\nID = 1T\nfps = 50\ndata = lag\nID = 2T\nfps = 100\ndata = lag\n"
    assert loadExample(tmp_path, text).fps_lag == 100

    obs = loadExample(tmp_path, text, folder=str(tmp_path))
    assert set(obs.stations_lag) == {'01G', '02G', '01T'}
    assert obs.fps_lag == 50

    # The stations chosen without a camera file are used in the same way
    assert set(loadExample(folder=str(tmp_path)).stations_lag) == {'01T'}



def testSpeedOfIgnoredStations(tmp_path):
    """ Check that the speed is not taken from a file in which all points of the lag are ignored. """

    # Save a second trajectory of the event with other stations and another speed
    ignoreStations(tmp_path, ['01T', '02T'])
    traj = loadPickle(str(tmp_path), EXAMPLE_PICKLE)
    traj.orbit.v_init += 1000.0
    for obs_traj in traj.observations:
        obs_traj.station_id = '1' + obs_traj.station_id[1:]
    savePickle(traj, str(tmp_path), 'other_trajectory.pickle')

    obs = ObservationData([os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), \
        str(tmp_path/'other_trajectory.pickle')])
    assert obs.v_init == loadExample().v_init
    assert set(obs.stations_lag) == {'01T', '02T'}
    assert '11G' in obs.stations_lum



@pytest.mark.parametrize("settings", [{}, {'camera_file': EMCCD_CAMO_FILE}])
def testAllLagPointsIgnored(tmp_path, settings):
    """ Check that an event with a light curve, but with all points of the lag ignored, is a clear error. """

    ignoreStations(tmp_path, ['01T', '02T'])

    with pytest.raises(NoLagError, match="used for the lag are ignored"):
        loadExample(folder=str(tmp_path), **settings)

    # The event is skipped, and does not stop the script
    finder = DynestyMetSim.autoSetupDynestyFiles(str(tmp_path/EXAMPLE_PICKLE), **settings)
    assert not finder.base_names



def testInitialMassOfDifferentCameras(tmp_path):
    """ Check that the same luminosity given with another zero-magnitude power gives the same mass. """

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    text = "ID = 1G,2G\nP_0m = 840\nfps = 32\ndata = lum\nID = 02T\nP_0m = {:d}\nfps = 100\n"
    m_init = loadExample(tmp_path, text.format(840)).m_init

    for obs in traj.observations:
        if obs.station_id == '02T':
            obs.absolute_magnitudes = np.array(obs.absolute_magnitudes) + 2.5*np.log10(2)
    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    obs = loadExample(tmp_path, text.format(1680), folder=str(tmp_path))
    assert np.isclose(obs.m_init, m_init)



def testInitialMassOfTheLagStations(tmp_path):
    """ Check that the initial mass is not computed from the lag stations if they have few magnitudes. """

    text = "ID = 02T\ndata = lag\n"
    assert set(loadExample(tmp_path, text).stations_lum) == {'02T'}

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs in traj.observations:
        if obs.station_id == '02T':
            obs.absolute_magnitudes = np.array(obs.absolute_magnitudes)
            obs.absolute_magnitudes[2:] = 9.0
    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    obs = loadExample(tmp_path, text, folder=str(tmp_path))
    assert set(obs.stations_lag) == {'02T'}
    assert {'01G', '02G'} <= set(obs.stations_lum)



def testFolderOfTheCopy(tmp_path):
    """ Check that a folder which is searched for observations in the next run is recognized. """

    files = [str(tmp_path/'in'/'emccd'/'a.pickle'), str(tmp_path/'in'/'camo'/'b.pickle')]

    for folder, files_used, expected in (('in/event_combined', files, True), ('in/emccd', files[:1], True), \
        ('in/emccd/out', files[:1], True), ('in/out', files[:1], False), ('out', files, False), \
        ('in2', files, False), ('out', [], False)):

        assert DynestyMetSim.isInInputFolder(str(tmp_path/folder), files_used) == expected



def testOldStationNames(tmp_path):
    """ Check that the old CAMO names are matched with and without the power in the prior file. """

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs in traj.observations:
        obs.station_id = obs.station_id.replace('01T', '1').replace('02T', '2')
    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    for P_0m_prior in (np.nan, 840.0):
        obs = loadExample(tmp_path, "ID = 1T,2T\n", folder=str(tmp_path), P_0m_prior=P_0m_prior)
        assert set(obs.stations_lag) == {'01T', '02T'}



def testSameStationInTwoFiles(tmp_path):
    """ Check that the frame rate is right if two files with the same station have different clocks. """

    file_paths = []
    for name, other_station, offset in (('a', '01G', 0.0), ('b', '02G', 0.003)):
        traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
        traj.observations = [obs for obs in traj.observations if obs.station_id in (other_station, '02T')]
        for obs in traj.observations:
            obs.time_data = np.array(obs.time_data) + offset

        savePickle(traj, str(tmp_path), name + '.pickle')
        file_paths.append(str(tmp_path/(name + '.pickle')))

    camera_file = tmp_path/'test.camera'
    camera_file.write_text("ID = 02T\n")
    obs = ObservationData(file_paths, camera_file=str(camera_file))
    assert np.isclose(obs.fps_lum, 99.82, atol=0.01)
    assert np.isclose(obs.fps_lag, 99.82, atol=0.01)



def testExposuresInThePlots(tmp_path):
    """ Check that the simulated points of the plots are the ones of the likelihood, also after the luminosity
        of the simulation was replaced.
    """

    obs = loadExample(tmp_path, "ID = 01G\nP_0m = 935\nfps = 32\ndata = lum\nID = 02T\nfps = 100\n")
    sim = DynestyMetSim.runSimulationDynesty(list(SAMPLE.values()), obs, list(SAMPLE), {})

    # Compute the points with each camera alone
    expected = np.zeros(len(obs.height_lum))
    for fps in (32.0, 100.0):
        luminosity, _ = integrateLuminosity(sim.time_arr, sim.time_arr, sim.luminosity_arr, sim.const.dt, \
            fps, obs.P_0m)
        mask = obs.fps_lum_points == fps
        n_descent = DynestyMetSim.leadingFragmentDescent(sim)
        expected[mask] = np.interp(obs.height_lum[mask], \
            np.flip(sim.leading_frag_height_arr[:n_descent]), np.flip(luminosity[:n_descent]))

    for _ in range(2):
        DynestyMetSim._maybe_integrate_luminosity(sim, obs)
        sim_lum, sim_mag = applyCameraExposures(np.zeros_like(expected), np.zeros_like(expected), sim, obs)
        assert np.allclose(sim_lum, expected)
        assert np.allclose(sim_mag, -2.5*np.log10(expected/obs.P_0m), atol=0.01)

    # Nothing changes if all cameras are the same
    del obs.fps_lum_points
    sim_lum, _ = applyCameraExposures(expected + 1, expected, sim, obs)
    assert np.array_equal(sim_lum, expected + 1)



def testEventsOfABatch(tmp_path):
    """ Check that the camera file is found next to the observations and goes before the prior file, and that
        an event which cannot be used with it does not stop the others.
    """

    pytest.importorskip('dynesty')

    for name, text in (('good', "ID = 02T\nP_0m = 1000\n"), ('other', "ID = US0001\n")):
        folder = tmp_path/name
        folder.mkdir()
        traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
        traj.jdt_ref += 1.0*(name == 'other')
        savePickle(traj, str(folder), name + '.pickle')
        (folder/'event.camera').write_text(text)

    prior_file = tmp_path/'test.prior'
    with open(PRIOR_FILE) as f:
        prior_file.write_text(f.read() + "\nP_0m,500,fix\n")

    finder = DynestyMetSim.autoSetupDynestyFiles(str(tmp_path), prior_file=str(prior_file))
    assert len(finder.base_names) == 1

    fixed_values = finder.input_folder_file[0][4]
    assert fixed_values['P_0m'] == 1000.0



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



def testLightOfAFrameWithUnevenSteps():
    """ Check that the light of a frame does not depend on how the simulation was split into steps, and that
        it changes evenly with the time of the frame.
    """

    def averageLight(step_ends, time_frames):
        """ Average the light L = t over the frames, given as its average over every step. """

        luminosity_arr = (step_ends + np.append(step_ends[0] - 0.01, step_ends[:-1]))/2

        return integrateLuminosity(step_ends, time_frames, luminosity_arr, 0.01, 25.0, 840.0)[0]

    # Split some of the steps in two, one of them just before its end
    step_ends = np.arange(1, 101)/100
    step_ends_split = np.sort(np.append(step_ends, [0.4537, 0.50999999, 0.7001]))

    # Move the frames by less than a step
    time_frames = np.arange(0.3, 0.9, 0.001)
    luminosity = averageLight(step_ends_split, time_frames)

    assert np.allclose(luminosity, time_frames - 0.02, atol=5e-4)
    assert np.allclose(luminosity, averageLight(step_ends, time_frames), atol=5e-4)
    assert np.allclose(np.diff(luminosity), 0.001, atol=3e-4)

    # Half of the frame is before the beginning of the simulation, or after its end where there is no light
    luminosity = averageLight(step_ends, np.array([0.02, 1.02, 1.05]))
    assert np.isclose(luminosity[0], 0.01)
    assert np.isclose(luminosity[1], 0.99/2)

    # The whole frame is after the end
    assert np.isnan(luminosity[2])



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
