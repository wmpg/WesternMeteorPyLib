""" Tests of the pairing of the long passes of objects bound to the Earth, which the correlator runs with
    --geocentric on the observations left unpaired by the normal pairing.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_CorrelateLongPasses.py -v
"""

from __future__ import print_function, division, absolute_import

import datetime
import glob
import json
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
import types

import pytest

from wmpl.Trajectory.GeocentricCorrelate import LONG_PASS_MAX_GAP, LONG_PASS_TRIED_FILE, QUEUE_DIR, \
    isLongPass, spansClose
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, stationsAlongTrack, writeRMSNights
from wmpl.Utils.Tests.LockTestHelpers import wmplEnv
from wmpl.Utils.TrajConversions import datetime2JD



# The RMS test data of the correlator, a night of four UK stations
UK_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'correlator')

# Time range of the runs of the correlator, which covers the UK night and the synthetic objects
TIME_RANGE = "(20260712-200000,20260713-040000)"

# Time of the entry of the synthetic re-entry, after the last UK meteor
JD_REENTRY = datetime2JD(datetime.datetime(2026, 7, 12, 23, 30, 0, tzinfo=datetime.timezone.utc))

# Parts of the re-entry seen by its stations, whose mean times are tens of seconds apart
REENTRY_PARTS = [(0.0, 0.4), (0.35, 0.7), (0.65, 1.0)]



def _observation(duration, ang_vel, n_points=20):
    """ An RMS observation moving along the equator at the given angular velocity.

    Arguments:
        duration: [float] Duration (s).
        ang_vel: [float] Angular velocity (deg/s).

    Keyword arguments:
        n_points: [int] Number of points. 20 by default.

    Return:
        [SimpleNamespace] The observation.
    """

    data = [types.SimpleNamespace(time_rel=duration*i/(n_points - 1), ra=10.0 + ang_vel*duration*i/(n_points \
        - 1), dec=0.0) for i in range(n_points)]

    return types.SimpleNamespace(reference_dt=datetime.datetime(2026, 7, 12, 23, 0, 0, \
        tzinfo=datetime.timezone.utc), data=data)



def _reentry():
    """ A re-entry at 7.8 km/s on a path 1 deg below the horizon, visible for 150 s from 100 to 75 km. """

    return GeocentricReentry(52.0, -3.0, 100.0, 1.0, 7.8, 0.005, jd_entry=JD_REENTRY)



def _runCorrelator(run_dir, geocentric):
    """ Run the correlator once with the candidates and the simple solutions (--mcmode 5).

    Arguments:
        run_dir: [str] Folder with data/, to which db/, out/ and log/ are written.
        geocentric: [bool] Route the objects bound to the Earth and pair the long passes.

    Return:
        (trajectories, paired, queued):
            - trajectories: [dict] Observation IDs of the trajectories in the database, by the name of the
                folder of the trajectory.
            - paired: [set] The paired observation IDs.
            - queued: [dict] Observation IDs of the queued objects of the geocentric pipeline, by their name.
    """

    args = [sys.executable, '-m', 'wmpl.Trajectory.CorrelateRMS', os.path.join(run_dir, 'data'), '--dbdir', \
        os.path.join(run_dir, 'db'), '--outdir', os.path.join(run_dir, 'out'), '--logdir', \
        os.path.join(run_dir, 'log'), '--mcmode', '5', '--timerange', TIME_RANGE]
    if geocentric:
        args.append('--geocentric')

    result = subprocess.run(args, env=wmplEnv(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode == 0, result.stdout[-3000:]

    con = sqlite3.connect(os.path.join(run_dir, 'db', 'trajectories.db'))
    trajectories = dict((os.path.basename(os.path.dirname(path)), sorted(json.loads(obs_ids))) \
        for path, obs_ids in con.execute('select traj_file_path, obs_ids from trajectories where status=1'))
    con.close()

    con = sqlite3.connect(os.path.join(run_dir, 'db', 'observations.db'))
    paired = set(row[0] for row in con.execute('select obs_id from paired_obs'))
    con.close()

    queued = {}
    for path in glob.glob(os.path.join(run_dir, 'out', 'geocentric', QUEUE_DIR, '*.pickle')):
        with open(path, 'rb') as f:
            queued[os.path.basename(path)] = sorted(pickle.load(f).obs_ids)

    return trajectories, paired, queued



def testLongOrSlowObservationsTakePart():
    """ Only long observations, or slow ones which are not too short, take part in the pairing of long
        passes, and the time spans of two observations may be up to LONG_PASS_MAX_GAP apart.
    """

    assert isLongPass(_observation(5.0, 10.0))
    assert isLongPass(_observation(2.5, 2.0))
    assert not isLongPass(_observation(2.5, 6.0))
    assert not isLongPass(_observation(1.0, 1.0))

    t0 = datetime.datetime(2026, 7, 12, 23, 0, 0)
    span = (t0, t0 + datetime.timedelta(seconds=40.0))
    assert spansClose(span, (t0 + datetime.timedelta(seconds=30.0), t0 + datetime.timedelta(seconds=80.0)))
    assert spansClose(span, (span[1] + datetime.timedelta(seconds=LONG_PASS_MAX_GAP - 1.0), \
        span[1] + datetime.timedelta(seconds=LONG_PASS_MAX_GAP + 30.0)))
    assert not spansClose(span, (span[1] + datetime.timedelta(seconds=LONG_PASS_MAX_GAP + 1.0), \
        span[1] + datetime.timedelta(seconds=LONG_PASS_MAX_GAP + 30.0)))



@pytest.fixture(scope='module')
def longPassRuns(tmp_path_factory):
    """ The correlator run without and with --geocentric on the UK test night, a re-entry seen in three parts
        by three stations, and a slow heliocentric meteor seen in two halves by two stations, none of which
        the normal pairing pairs. Then a fourth station of the re-entry uploads and the correlator runs again.
    """

    base = str(tmp_path_factory.mktemp("long_passes"))
    data_dir = os.path.join(base, 'data')
    for station in ['UK002F', 'UK008F', 'UK009M', 'UK00A4']:
        shutil.copytree(os.path.join(UK_DATA_DIR, station), os.path.join(data_dir, station))

    reentry = _reentry()
    writeRMSNights(reentry, stationsAlongTrack(reentry, REENTRY_PARTS), data_dir, seed=1)

    # A meteoroid at 12 km/s, 10 deg below the horizon, seen for 44 s
    grazer = GeocentricReentry(51.0, -1.0, 80.0, 10.0, 12.0, 0.0005, jd_entry=JD_REENTRY + 0.5/24)
    stations = [('XB' + stat[0][2:],) + stat[1:] for stat in stationsAlongTrack(grazer, [(0.0, 0.45), \
        (0.55, 1.0)])]
    writeRMSNights(grazer, stations, data_dir, seed=1)

    runs = {}
    for geocentric in [False, True]:
        run_dir = os.path.join(base, 'on' if geocentric else 'off')
        shutil.copytree(data_dir, os.path.join(run_dir, 'data'))
        runs[geocentric] = _runCorrelator(run_dir, geocentric)

    # A fourth station of the re-entry, which uploads after the object was queued
    run_dir = os.path.join(base, 'on')
    stations = stationsAlongTrack(reentry, REENTRY_PARTS + [(0.45, 0.8)], dist=150.0)
    writeRMSNights(reentry, stations[3:], os.path.join(run_dir, 'data'), seed=2)
    runs['extended'] = _runCorrelator(run_dir, True)
    runs['tried'] = json.load(open(os.path.join(run_dir, 'out', 'geocentric', LONG_PASS_TRIED_FILE)))

    return runs



def testNormalPairingIsUnchanged(longPassRuns):
    """ The trajectories of the normal meteors and their paired observations are the same with and without
        the pairing of long passes, and neither run publishes the synthetic objects.
    """

    trajectories_off, paired_off, queued_off = longPassRuns[False]
    trajectories_on, paired_on, _ = longPassRuns[True]

    assert len(trajectories_off) > 0
    assert trajectories_on == trajectories_off
    assert queued_off == {}

    # The only observations paired in addition are those of the queued re-entry
    assert set(obs_id[:2] for obs_id in paired_on - paired_off) == {'XA'}
    assert not any(obs_id.startswith('X') for obs_id in paired_off)
    assert not any(name.endswith('_XA') or name.endswith('_XB') for name in trajectories_on)



def testSplitLongPassIsPairedAndRouted(longPassRuns):
    """ The three parts of the re-entry are paired into one object, which is queued for the geocentric
        pipeline with all three stations.
    """

    _, _, queued = longPassRuns[True]

    assert len(queued) == 1
    obs_ids = list(queued.values())[0]
    assert sorted(set(obs_id[:6] for obs_id in obs_ids)) == ['XA0001', 'XA0002', 'XA0003']



def testSlowHeliocentricLeftoverStaysUnpaired(longPassRuns):
    """ The two halves of the slow heliocentric meteor are paired by the pairing of long passes, but solve
        unbound, so they are not saved anywhere, stay unpaired, and are not solved again.
    """

    _, paired, queued = longPassRuns[True]

    assert not any(obs_id.startswith('XB') for obs_id in paired)
    assert not any(obs_id.startswith('XB') for obs_ids in queued.values() for obs_id in obs_ids)
    assert any(key.startswith('XB') for key in longPassRuns['tried'])



def testQueuedObjectIsExtendedWithALateStation(longPassRuns):
    """ A station which uploads after the object was queued is added to it, and the object is queued again
        under its own ID.
    """

    _, _, queued = longPassRuns[True]
    _, paired, queued_extended = longPassRuns['extended']

    assert list(queued_extended) == list(queued)
    obs_ids = list(queued_extended.values())[0]
    assert sorted(set(obs_id[:6] for obs_id in obs_ids)) == ['XA0001', 'XA0002', 'XA0003', 'XA0004']
    assert all(obs_id in paired for obs_id in obs_ids)
