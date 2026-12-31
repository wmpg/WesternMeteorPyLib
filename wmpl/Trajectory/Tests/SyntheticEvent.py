""" Events without noise and with a known truth, written to the ECSV files of four stations: a main fragment
    on a straight path at a constant speed, additional fragments displaced from it, and flares. Shared by the
    tests of the flares and of the fragments projected on the main trajectory.
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import os

import numpy as np

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.GenericFunctions import solveTrajectoryGeneric
from wmpl.Formats.Tests.SyntheticECSV import FRAGMENT, MAIN, editECSV
import wmpl.Trajectory.FragmentTrajectories as FragmentTrajectories
from wmpl.Trajectory.Trajectory import Trajectory
from wmpl.Utils.TrajConversions import ecef2ENU, latLonAlt2ECEF


# Metadata of a station
META = """# %ECSV 0.9
# ---
# meta: !!omap
# - {{obs_latitude: {lat:.6f}}}
# - {{obs_longitude: {lon:.6f}}}
# - {{obs_elevation: {ele:.1f}}}
# - {{camera_id: '{name}'}}
# - {{image_file: 'FF_{name}.fits'}}
"""

# Latitude (deg), longitude (deg) and elevation (m) of the stations
STATIONS = {'XX0001': (45.00, 10.00, 300.0), 'XX0002': (45.40, 10.70, 200.0), \
    'XX0003': (44.70, 10.80, 500.0), 'XX0004': (45.70, 10.00, 400.0)}

# Time of the first frame, frame rate (frames per second) and speed (m/s)
T0 = datetime.datetime(2026, 1, 30, 10, 25, 36, 0)
FPS = 25.0
SPEED = 20000.0

# The straight path of the main fragment, and the frame from which the additional ones are seen
BEGIN = np.array(latLonAlt2ECEF(np.radians(45.3), np.radians(10.1), 90000.0))
END = np.array(latLonAlt2ECEF(np.radians(45.05), np.radians(10.55), 60000.0))
DIRECTION = (END - BEGIN)/np.linalg.norm(END - BEGIN)
N_FRAMES = int(np.linalg.norm(END - BEGIN)/SPEED*FPS)
FRAGMENT_START = int(0.4*N_FRAMES)



def station(name):
    """ Compute the ECEF position of a station.

    Arguments:
        name: [str] Station code.

    Return:
        [ndarray] Position (m).
    """

    lat, lon, ele = STATIONS[name]

    return np.array(latLonAlt2ECEF(np.radians(lat), np.radians(lon), ele))



def azAlt(point, name):
    """ Compute the azimuth and altitude of a point seen from a station.

    Arguments:
        point: [ndarray] ECEF position of the point (m).
        name: [str] Station code.

    Return:
        (azim, alt): [tuple of floats] Azimuth, +E of due N, and altitude (deg).
    """

    lat, lon, _ = STATIONS[name]
    east, north, up = ecef2ENU(np.radians(lat), np.radians(lon), *(point - station(name)))

    return np.degrees(np.arctan2(east, north))%360, np.degrees(np.arctan2(up, np.hypot(east, north)))



def mainPoint(i, lag=0.0):
    """ Compute the position of the main fragment on a frame.

    Arguments:
        i: [int] Frame number.

    Keyword arguments:
        lag: [float] Size of the lag of the main fragment, lag*exp(2*t) (m). 0 by default, for a constant
            speed.

    Return:
        [ndarray] ECEF position (m).
    """

    return BEGIN + DIRECTION*(SPEED*i/FPS - lag*np.exp(2.0*i/FPS))



def onPath(i):
    """ Give the displacement of a fragment which stays with the main one, see writeEvent(). """

    return np.zeros(3)



def writeEvent(dir_path, fragments=None, main_stations=('XX0001', 'XX0002', 'XX0003'), clocks=None, lag=0.0):
    """ Write the ECSV files of an event without noise: the main fragment on all frames, and the additional
        fragments from the frame FRAGMENT_START on.

    Arguments:
        dir_path: [str] Directory of the files.

    Keyword arguments:
        fragments: [dict] Fragments every station sees under its own numbers, {station code: {number:
            offset}}. The function offset(i) gives the displacement of the fragment from the main one on
            frame i (m), None if it is not seen on it. None by default, for fragment 1 at the main one seen
            from XX0001.
        main_stations: [tuple] Stations which see the main fragment. XX0001 to XX0003 by default.
        clocks: [dict] Error of the clock of some stations, {station code: error (s)}. None by default.
        lag: [float] Size of the lag of the main fragment (m), see mainPoint(). 0 by default.

    Return:
        [list] Paths of the files.
    """

    if fragments is None:
        fragments = {'XX0001': {1: onPath}}

    paths = []
    for name in sorted(set(main_stations) | set(fragments)):

        lat, lon, ele = STATIONS[name]
        clock = (clocks or {}).get(name, 0.0)
        offsets = sorted(fragments.get(name, {}).items())

        rows = []
        for i in range(N_FRAMES):

            # Point of the main fragment, if the station sees it
            when = (T0 + datetime.timedelta(seconds=i/FPS + clock)).strftime("%Y-%m-%dT%H:%M:%S.%f")
            row = ['']*len(MAIN)
            if name in main_stations:
                azim, alt = azAlt(mainPoint(i, lag=lag), name)
                row = [when, '10.0', '-30.0', '{:.8f}'.format(azim), '{:.8f}'.format(alt), '100', '200', \
                    '2.0']

            # Frame number and flags
            row += [str(i), 'False', 'True']

            # Points of the additional fragments
            for _, offsetAt in offsets:

                offset = offsetAt(i) if (i >= FRAGMENT_START) else None
                if offset is None:
                    row += ['']*len(FRAGMENT)
                    continue

                azim, alt = azAlt(mainPoint(i, lag=lag) + offset, name)
                row += [when, '10.0', '-30.0', '{:.8f}'.format(azim), '{:.8f}'.format(alt), '100', '210']

            rows.append(",".join(row))

        # Write the file
        header = MAIN + ['frame_number', 'flare', 'trajectory_use'] \
            + [column + str(number) for number, _ in offsets for column in FRAGMENT]

        path = os.path.join(str(dir_path), name + '.ecsv')
        with open(path, 'w') as f:
            f.write(META.format(lat=lat, lon=lon, ele=ele, name=name) + ",".join(header) + "\n" \
                + "\n".join(rows) + "\n")

        paths.append(path)

    return paths



def flagFrames(paths, name, flares=(), unused=(), clicked=None):
    """ Flag frames of a station of an event as flares, or as not to be used in the trajectory.

    Arguments:
        paths: [list] Paths of the ECSV files of the event, from writeEvent().
        name: [str] Station code.

    Keyword arguments:
        flares: [list] Frames flagged as flares. Empty by default.
        unused: [list] Frames not to be used in the trajectory. Empty by default.
        clicked: [dict] Where the main fragment was measured on some frames instead of where it is, {frame:
            ECEF position (m)}. None by default.
    """

    def setFlags(table):
        """ Set the flags and the measured directions of the frames. """

        for k, frame in enumerate(table['frame_number']):

            if int(frame) in flares:
                table['flare'][k] = 'True'

            if int(frame) in unused:
                table['trajectory_use'][k] = 'False'

            if int(frame) in (clicked or {}):
                table['azimuth'][k], table['altitude'][k] = ['{:.8f}'.format(angle) for angle \
                    in azAlt(clicked[int(frame)], name)]


    editECSV([path for path in paths if path.endswith(name + '.ecsv')][0], setFlags)



def solveMain(paths, dir_path, **kwargs):
    """ Solve the main fragment of an event without the Monte Carlo runs.

    Arguments:
        paths: [list] Paths of the ECSV files.
        dir_path: [str] Output directory.

    Keyword arguments:
        **kwargs: Options of the solver to change. By default the orbit is not computed, and the time offsets
            of the stations are not estimated.

    Return:
        [Trajectory object] The solved trajectory.
    """

    options = dict(monte_carlo=False, save_results=False, show_plots=False, verbose=False, calc_orbit=False, \
        gravity_correction=False, estimate_timing_vel=False)
    options.update(kwargs)

    jdt_ref, meteor_list = loadECSVs(paths)

    return solveTrajectoryGeneric(jdt_ref, meteor_list, str(dir_path), solver='original', **options)



def solveMainWithRuns(paths, dir_path, monkeypatch, **kwargs):
    """ Solve the main fragment of an event with three Monte Carlo runs, save the results without the plots,
        and load the runs from them.

    Arguments:
        paths: [list] Paths of the ECSV files.
        dir_path: [str] Output directory.
        monkeypatch: [MonkeyPatch object] Fixture of pytest.

    Keyword arguments:
        **kwargs: Options of the solver to change (see solveMain()).

    Return:
        (traj, runs): [tuple] The solved trajectory, and the list of the trajectories of its runs.
    """

    monkeypatch.setattr(Trajectory, 'savePlots', lambda *args, **kwargs: None)

    traj = solveMain(paths, dir_path, monte_carlo=True, mc_runs=3, mc_cores=1, calc_orbit=True, \
        save_results=True, **kwargs)

    return traj, FragmentTrajectories.monteCarloRuns(traj)



def flaggedEvent(dir_path, flares, step=1, unpicked=(), frame_numbers=True):
    """ Write an event with flares flagged on frames of station XX0002, keep only every step-th frame of that
        station, and solve it with its orbit, which gives the Earth's rotation along the path.

    Arguments:
        dir_path: [Path] Directory of the files, made if it does not exist.
        flares: [list] Frames flagged as flares.

    Keyword arguments:
        step: [int] Keep only the frames of XX0002 which are a multiple of it. 1 by default, for all.
        unpicked: [list] Frames of XX0002 left without a point. Empty by default.
        frame_numbers: [bool] If False, the file of XX0002 does not give the frame numbers. True by default.

    Return:
        (paths, traj): [tuple] Paths of the ECSV files, and the solved trajectory.
    """

    dir_path.mkdir(exist_ok=True)
    paths = writeEvent(dir_path)
    flagFrames(paths, 'XX0002', flares=flares)


    def keepPicked(table):
        """ Keep only the picked frames, and the column of their numbers if it is wanted. """

        picked = [(int(frame)%step == 0) and (int(frame) not in unpicked) for frame in table['frame_number']]
        for column, values in table.items():
            table[column] = [value for value, keep in zip(values, picked) if keep]

        if not frame_numbers:
            del table['frame_number']


    editECSV([path for path in paths if path.endswith('XX0002.ecsv')][0], keepPicked)

    return paths, solveMain(paths, dir_path, calc_orbit=True)



def monteCarloRuns(traj, n=6):
    """ Make copies of a solution with a slightly different path and its points on it, standing in for its
        Monte Carlo runs.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        n: [int] Number of runs. 6 by default.

    Return:
        [list] The runs.
    """

    rng = np.random.default_rng(1)

    runs = []
    for _ in range(n):

        run = copy.copy(traj)
        run.observations = copy.deepcopy(traj.observations)
        run.state_vect_mini = traj.state_vect_mini + rng.normal(0, 20.0, 3)
        run.calcECIEqAltAz(run.state_vect_mini, run.radiant_eci_mini, run.observations)
        run.calcLLA(run.state_vect_mini, run.radiant_eci_mini, run.observations)
        runs.append(run)

    return runs



def flarePoint(station_id, frame, frame_dt=0.04, late=0.0):
    """ Make a flare point of a meteor descending at 10 km/s, as from flareHeights() with Monte Carlo runs.

    Arguments:
        station_id: [str] Station ID.
        frame: [int] Frame of the point, which is also its row, as every frame is picked.

    Keyword arguments:
        frame_dt: [float] Duration of a frame of the camera (s). 0.04 by default.
        late: [float] Time of the first frame (s). 0 by default.

    Return:
        [dict] The flare point.
    """

    t = frame*frame_dt + late

    return {'station_id': station_id, 'ecsv_file': station_id + '.ecsv', 'row': frame, 'starts': False, \
        'used': True, 'jd': 2461070.9 + t/86400, 't_rel': t, 'frame_dt': frame_dt, \
        'ht': 90000.0 - 10000.0*t, 'v': 15000.0, 'p': 50000.0, \
        't_std': 0.0115, 'ht_std': 115.0, 'v_std': 30.0, 'p_std': 900.0}
