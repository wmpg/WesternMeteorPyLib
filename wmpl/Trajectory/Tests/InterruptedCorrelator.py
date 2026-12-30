""" Helpers of the tests which stop the correlator while it publishes a solution. Every change of a file and
    every commit to a database counts as a step, and the process can be stopped after any of them.
"""

from __future__ import print_function, division, absolute_import

import builtins
import datetime
import glob
import json
import os
import sqlite3
import types

import wmpl.Trajectory.CorrelateRMS as correlate_rms
from wmpl.Trajectory.CorrelateDB import ObservationsDatabase, TrajectoryDatabase, TrajectoryIDDatabase
from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2, \
    TrajectoryConstraints, TrajectoryCorrelator
from wmpl.Trajectory.CorrelateRMS import RMSDataHandle, TrajectoryReduced
from wmpl.Trajectory.Tests.test_CorrelateDistributed import FakeSFTP, _makeNodeHome, reportOfficialCode
from wmpl.Trajectory.Tests.test_CorrelateGeocentricRouting import _boundTraj
from wmpl.Trajectory.Tests.test_CorrelateVersions import setDatabaseValues
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import datetime2JD
from wmpl.Utils.remoteDataHandling import OfficialCommitChecker


# Reference time of the test meteor and the time range of the correlator
REF_DT = datetime.datetime(2026, 12, 3, 5, 0, 0, tzinfo=datetime.timezone.utc)
DT_RANGE = [REF_DT - datetime.timedelta(days=1), REF_DT + datetime.timedelta(days=1)]

# Observations of the test meteor, the last one from a station of another country
OBS_A, OBS_B, OBS_C, OBS_D = ['{}_20261203-050000.{}00000_{}'.format(station_id, i, name) \
    for i, (station_id, name) in enumerate([('CA0001', 'A'), ('CA0002', 'B'), ('CA0003', 'C'), \
    ('US0001', 'D')])]

# Functions of the os module which change files
OS_FUNCTIONS = ('rename', 'replace', 'remove', 'unlink', 'rmdir', 'mkdir', 'link')



class Killed(BaseException):
    """ Raised in place of a kill of the process, and not caught by the handlers of errors. """



class SortedEntries(object):
    def __init__(self, entries):
        """ Entries of a folder in place of the ones of os.scandir(), with the solution first, so a folder
            which is removed only in part has no solution on every file system.

        Arguments:
            entries: [iterator] Entries returned by os.scandir().
        """

        with entries:
            self.entries = iter(sorted(entries, key=lambda entry: (not entry.name.endswith('.pickle'), \
                entry.name)))



    def __iter__(self):
        return self



    def __next__(self):
        return next(self.entries)



    def __enter__(self):
        return self



    def __exit__(self, exc_type, exc_value, traceback):
        self.close()



    def close(self):
        """ The folder is closed already. """



class StepCounter(object):
    def __init__(self, monkeypatch, root):
        """ Counts the changes of files under a folder and the commits to databases, and stops the process
            after a given number of them.

        Arguments:
            monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
            root: [str] Folder of the test.
        """

        self.root = os.path.abspath(root)
        self.steps = []
        self.stop_after = None
        self.dead = False
        self.active = False
        self.connections = []

        for name in OS_FUNCTIONS:
            monkeypatch.setattr(os, name, self.countCalls(name, getattr(os, name)))

        real_scandir = os.scandir
        monkeypatch.setattr(os, 'scandir', lambda *args: SortedEntries(real_scandir(*args)))

        # Creating or emptying a file is a step too
        real_open = builtins.open

        def openCounted(file, mode='r', *args, **kwargs):
            if self.dead and ('w' in mode):
                raise Killed()
            f = real_open(file, mode, *args, **kwargs)
            if ('w' in mode) and isinstance(file, (str, os.PathLike)):
                self.addStep('open', file)
            return f

        monkeypatch.setattr(builtins, 'open', openCounted)

        counter = self

        class CountedConnection(sqlite3.Connection):
            """ Connection which counts the commits that change the database. """

            def commit(self):
                """ Commit and count the step. """

                if counter.dead:
                    raise Killed()
                in_transaction = self.in_transaction
                super(CountedConnection, self).commit()
                if in_transaction:
                    counter.addStep('commit', self.execute('pragma database_list').fetchone()[2])

            def __exit__(self, exc_type, exc_value, traceback):
                """ End a transaction as sqlite3 does. """

                if (exc_type is None) and (not counter.dead):
                    self.commit()
                else:
                    self.rollback()
                return False

        real_connect = sqlite3.connect

        def connectCounted(*args, **kwargs):
            con = real_connect(*args, factory=CountedConnection, **kwargs)
            self.connections.append(con)
            return con

        monkeypatch.setattr(sqlite3, 'connect', connectCounted)



    def countCalls(self, name, function):
        """ Wrap a function of the os module.

        Arguments:
            name: [str] Name of the function.
            function: [function] The function.

        Return:
            [function] The wrapped function.
        """

        def wrapped(*args, **kwargs):
            if self.dead:
                raise Killed()
            result = function(*args, **kwargs)
            self.addStep(name, args[-1] if name in ('rename', 'replace', 'link') else args[0])
            return result

        return wrapped



    def addStep(self, name, path):
        """ Count a step, and stop the process if it was the last one.

        Arguments:
            name: [str] What was done.
            path: [str] The file or the folder.
        """

        if not self.active:
            return

        path = str(path)
        if os.path.isabs(path) and (not os.path.abspath(path).startswith(self.root)):
            return

        self.steps.append((name, os.path.relpath(path, self.root) if os.path.isabs(path) else path))
        if (self.stop_after is not None) and (len(self.steps) >= self.stop_after):
            self.dead = True
            raise Killed()



    def run(self, function, stop_after=None):
        """ Run a function and stop it after a number of steps.

        Arguments:
            function: [function] The function.

        Keyword arguments:
            stop_after: [int] Number of steps, or None to run it to the end. None by default.

        Return:
            [bool] True if the function was stopped.
        """

        self.steps, self.stop_after, self.active = [], stop_after, True
        stopped = False
        try:
            if stop_after == 0:
                raise Killed()
            function()
        except Killed:
            stopped = True
        finally:
            self.active, self.dead = False, False

        # The connections of a killed process are closed and its open transactions are rolled back
        if stopped:
            for con in self.connections:
                con.close()
            self.connections = []

        return stopped



class LightTrajectory(types.SimpleNamespace):
    """ Solution with only what the correlator needs to publish it. """

    def generateFileName(self):
        """ The file name is set already. """



    def infillWithObs(self, obs):
        """ The observations are set already.

        Arguments:
            obs: [object] Observation.
        """



    def saveReport(self, dir_path, file_name, uncertainties=None, verbose=True):
        """ Save a report which tells which solution it is from.

        Arguments:
            dir_path: [str] Folder.
            file_name: [str] Name of the report.

        Keyword arguments:
            uncertainties: [object] Not used. None by default.
            verbose: [bool] Not used. True by default.
        """

        with open(os.path.join(dir_path, file_name), 'w') as f:
            f.write("{} {}".format(self.traj_id, self.phase_1_only))



    def savePlots(self, dir_path, file_name, show_plots=True):
        """ Save a plot of every station.

        Arguments:
            dir_path: [str] Folder.
            file_name: [str] Beginning of the names of the plots.

        Keyword arguments:
            show_plots: [bool] Not used. True by default.
        """

        for obs in self.observations:
            with open(os.path.join(dir_path, "{}_{}.png".format(file_name, obs.station_id)), 'w') as f:
                f.write(self.traj_id)



def makeSolution(obs_ids, phase_1_only=True, dt_ms=0, bound=False):
    """ Solve the meteor. The ID follows from the observations, as the ID of a real solution follows from its
        fit.

    Arguments:
        obs_ids: [list] Observations, whose first two characters are the country of the station.

    Keyword arguments:
        phase_1_only: [bool] Solution without the Monte Carlo phase. True by default.
        dt_ms: [int] Shift of the reference time (ms). 0 by default.
        bound: [bool] Object bound to the Earth. False by default.

    Return:
        [LightTrajectory] The solution.
    """

    ref_dt = REF_DT + datetime.timedelta(milliseconds=dt_ms)
    jdt_ref = datetime2JD(ref_dt)
    longname = ref_dt.strftime('%Y%m%d_%H%M%S.%f')[:-3] + '_' \
        + '_'.join(sorted(set(obs_id[:2] for obs_id in obs_ids)))

    traj = _boundTraj('ID_' + ''.join(obs_id[-1] for obs_id in obs_ids), obs_ids, bound=bound)
    for obs in traj.observations:
        obs.station_id = obs.obs_id[:6]
    traj.orbit.la_sun, traj.orbit.L_g, traj.orbit.B_g, traj.orbit.zc = 4.0, 1.0, 0.1, 0.5
    traj.orbit.fixMissingParameters = nothing

    traj.jdt_ref, traj.phase_1_only = jdt_ref, phase_1_only
    traj.longname, traj.pre_mc_longname, traj.file_name = longname, longname, longname[:15]
    traj.uncertainties, traj.output_dir = None, '.'
    setDatabaseValues(traj)

    return LightTrajectory(**vars(traj))



def nothing():
    """ Do nothing, in place of a method of the solution. """



class SmallCorrelator(object):

    # Run the trial of the permanent IDs, whose database is made at the first start
    trial_ids = False


    def __init__(self, base, monkeypatch, mc_mode, mc_shift=0):
        """ Correlator with light solutions of one meteor, which can be stopped and started again.

        Arguments:
            base: [str] Folder of the test.
            monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
            mc_mode: [int] Stages which run.

        Keyword arguments:
            mc_shift: [int] Shift of the reference time by the Monte Carlo run (ms). 0 by default.
        """

        self.base = str(base)
        self.mc_mode, self.mc_shift, self.bound = mc_mode, mc_shift, False
        self.db_dir, self.output_dir = os.path.join(self.base, 'db'), os.path.join(self.base, 'out')
        self.data_dir = os.path.join(self.base, 'data')
        os.makedirs(self.db_dir, exist_ok=True)

        self.constraints = TrajectoryConstraints()
        self.constraints.mc_cores = 1
        self.constraints.save_plots = True

        monkeypatch.setattr(correlate_rms, 'Trajectory', LightTrajectory)
        self.dh = None
        self.start()



    def start(self, mc_mode=None):
        """ Start the correlator, as the main program does at the beginning of its first pass.

        Keyword arguments:
            mc_mode: [int] Stages which run, or None for the ones given at first. None by default.
        """

        self.stop()
        if mc_mode is not None:
            self.mc_mode = mc_mode
        if self.trial_ids:
            TrajectoryIDDatabase(self.db_dir).closeIDDatabase()

        self.dh = RMSDataHandle(self.data_dir, dt_range=list(DT_RANGE), db_dir=self.db_dir, \
            output_dir=self.output_dir, mcmode=self.mc_mode, auto=1, clear_flags=True, \
            geocentric_dir=os.path.join(self.output_dir, 'geocentric') if self.bound else None, \
            trial_ids=self.trial_ids)

        self.correlator = TrajectoryCorrelator(self.dh, self.constraints, 0.4, enableOSM=False)
        self.correlator.last_heartbeat = 0

        # Solve the meteor without a fit
        self.correlator.candidateTrajectory = lambda matched, mc_runs, verbose=False: \
            makeSolution([entry[1].id for entry in matched], bound=self.bound)
        self.correlator.fitTrajectory = lambda traj, mc_runs, verbose=False: ('ok', traj)
        self.correlator.initTrajectory = self.makeMonteCarloRun



    def makeMonteCarloRun(self, jdt_ref, mc_runs, verbose=False):
        """ Make the object which is solved with the Monte Carlo phase.

        Arguments:
            jdt_ref: [float] Reference Julian date.
            mc_runs: [int] Number of Monte Carlo runs.

        Keyword arguments:
            verbose: [bool] Not used. False by default.

        Return:
            [object] The object, whose run() gives the solution.
        """

        obs_ids = []

        def run(**kwargs):
            """ Solve it. """

            return makeSolution(obs_ids, phase_1_only=False, dt_ms=self.mc_shift, bound=self.bound)

        return types.SimpleNamespace(infillWithObs=lambda obs: obs_ids.append(obs.obs_id), run=run)



    def stop(self):
        """ Close the databases of the running correlator. """

        if self.dh is None:
            return

        for db in (self.dh.trajectory_db, self.dh.observations_db, self.dh.candidate_db):
            if db is not None:
                db.dbhandle.close()
        self.dh = None



    def saveCandidate(self, obs_ids, rebuilt=None):
        """ Put a candidate into the queue of the simple stage, as the candidate stage does.

        Arguments:
            obs_ids: [list] Observation IDs.

        Keyword arguments:
            rebuilt: [str] ID of the trajectory which is solved again with a new observation. None by default.
        """

        rebuilds = None
        if rebuilt is not None:
            rebuilds = {0: self.makeRebuild(obs_ids, rebuilt)}

        self.dh.saveCandidates([makeMatched(obs_ids)], cand_rebuilds=rebuilds)



    def makeRebuild(self, obs_ids, traj_id):
        """ Describe which trajectory is solved again.

        Arguments:
            obs_ids: [list] Observation IDs of the candidate.
            traj_id: [str] ID of the trajectory.

        Return:
            [dict] Description used by the correlator.
        """

        traj_reduced, = [traj for traj in self.dh.getComputedTrajectories(datetime2JD(DT_RANGE[0]), \
            datetime2JD(DT_RANGE[1]), inc_processing=True) if traj.traj_id == traj_id]
        old_ids = list(traj_reduced.obs_ids)

        return {'traj_reduced': traj_reduced, 'unpair_ids': old_ids, 'old_active_ids': set(old_ids), \
            'old_all_ids': set(old_ids), 'new_obs_ids': set(obs_ids) - set(old_ids), 'replaced': False}



    def solve(self):
        """ Run the simple stage on the candidates, or the Monte Carlo stage on the simple solutions. """

        self.correlator.run(mcmode=self.mc_mode)



    def pairAndSolve(self, obs_ids):
        """ Make a candidate from the observations which are not paired and solve it, as one process for the
            candidates and the simple stage does.

        Arguments:
            obs_ids: [list] All observations of the meteor.
        """

        # The observations of the valid trajectories which get a new observation are solved again
        trajs = self.dh.getComputedTrajectories(datetime2JD(DT_RANGE[0]), datetime2JD(DT_RANGE[1]))
        used_ids = set(obs_id for traj in trajs for obs_id in traj.obs_ids)
        new_ids = [obs_id for obs_id in obs_ids if (obs_id not in used_ids) \
            and (not self.dh.checkIfObsPaired(obs_id))]
        if not new_ids:
            return

        rebuild, orig_traj = None, None
        if trajs:
            orig_traj = trajs[0]
            new_ids = sorted(orig_traj.obs_ids + new_ids)
            rebuild = self.makeRebuild(new_ids, orig_traj.traj_id)
            self.dh.observations_db.unpairObs(rebuild['unpair_ids'])

        if len(new_ids) < 2:
            return

        matched = makeMatched(new_ids)
        self.correlator.publishCandidate({'traj': self.correlator.candidateTrajectory(matched, 10), \
            'mc_runs': 10, 'matched_observations': matched, 'orig_traj': orig_traj, \
            'matched_rebuild': rebuild, 'cand_id': 'cand', 'cand_pickle_name': None}, self.mc_mode)



    def saveCandidates(self, obs_ids):
        """ Make a candidate from the observations which are not paired and give it to the simple stage, as a
            parent with only the candidate stage does. New observations of a trajectory which is being
            processed are held back.

        Arguments:
            obs_ids: [list] Observations of the meteor which have arrived so far.
        """

        trajs = self.dh.getComputedTrajectories(datetime2JD(DT_RANGE[0]), datetime2JD(DT_RANGE[1]), \
            inc_processing=True)
        used_ids = [obs_id for traj in trajs for obs_id in traj.obs_ids]
        new_ids = [obs_id for obs_id in obs_ids if (obs_id not in used_ids) \
            and (not self.dh.checkIfObsPaired(obs_id))]
        if (not new_ids) or any(traj.being_processed for traj in trajs):
            return

        if trajs:
            self.saveCandidate(sorted(trajs[0].obs_ids + new_ids), rebuilt=trajs[0].traj_id)
        elif len(new_ids) > 1:
            self.saveCandidate(sorted(new_ids))



    def runParent(self, obs_ids):
        """ Run a pass of a parent with only the candidate stage, whose child nodes solve the meteors.

        Arguments:
            obs_ids: [list] Observations of the meteor which have arrived so far.
        """

        self.start()
        self.matchToDisk()
        self.saveCandidates(obs_ids)
        self.dh.moveUploadedData()
        self.dh.checkAndRedistribCands()



    def matchToDisk(self):
        """ Match the database to the disk and remove the duplicates, as at the beginning of every bin. """

        self.dh.updateTrajectoryDatabase()



    def getState(self):
        """ Read what the correlator has on the disk and in the databases.

        Return:
            [dict] Solutions in the folders, rows of the databases and files in the queues.
        """

        folders, hidden = {}, []
        for dir_path, dir_names, file_names in os.walk(os.path.join(self.output_dir, 'trajectories')):
            hidden += [dir_name for dir_name in dir_names if dir_name.startswith('.')]
            if not file_names:
                continue

            files = {}
            for file_name in sorted(file_names):
                if file_name.endswith('.pickle'):
                    traj = loadPickle(dir_path, file_name)
                    files[file_name] = (traj.traj_id, traj.phase_1_only, tuple(traj.obs_ids))
                else:
                    with open(os.path.join(dir_path, file_name)) as f:
                        files[file_name] = f.read()

            folders[os.path.relpath(dir_path, self.output_dir).replace(os.sep, '/')] = files

        rows = self.dh.trajectory_db.dbhandle.execute('select traj_id, status, traj_file_path, ' \
            'phase_1_only, obs_ids, claim_owner from trajectories order by traj_id').fetchall()
        paired = readTable(os.path.join(self.db_dir, 'observations.db'), \
            'select obs_id from paired_obs where status=1 order by obs_id')

        queues = {}
        for name in ('phase1', 'phase1/processed', 'candidates', 'candidates/processed', 'geocentric/queue'):
            queues[name] = sorted(os.path.basename(path) for path in glob.glob(os.path.join( \
                self.output_dir, *(name.split('/') + ['*.pickle*']))))

        return {'folders': folders, 'hidden': hidden, 'rows': rows, 'paired': [row[0] for row in paired], \
            'queues': queues}



class ChildNode(SmallCorrelator):
    def __init__(self, base, monkeypatch, name, mc_mode, mc_shift=0):
        """ Child node of a small correlator, whose home folder on the parent is reached without a network.

        Arguments:
            base: [str] Folder of the test.
            monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
            name: [str] Name of the node.
            mc_mode: [int] Stage which the node runs.

        Keyword arguments:
            mc_shift: [int] Shift of the reference time by the Monte Carlo run (ms). 0 by default.
        """

        self.name = name
        self.home = _makeNodeHome(os.path.join(str(base), 'homes'), name)
        self.online = True
        node_dir = os.path.join(str(base), name)
        os.makedirs(os.path.join(node_dir, 'db'))

        # The key is not used
        cfg_path = os.path.join(node_dir, 'db', 'wmpl_remote.cfg')
        with open(cfg_path, 'w') as f:
            f.write('[mode]\nmode = child\n[sftp]\nhost = parent\nuser = {}\nkey = {}\n'.format(name, \
                cfg_path))

        real_connect = correlate_rms.RemoteDataHandler.getSFTPConnection

        def connect(handler, verbose=False):
            """ Open the home folder of the node on the parent. """

            if handler.user != name:
                return real_connect(handler, verbose=verbose)
            if self.online and (handler.sftp_client is None):
                handler.sftp_client = FakeSFTP(self.home)

            return self.online


        monkeypatch.setattr(correlate_rms.RemoteDataHandler, 'getSFTPConnection', connect)
        reportOfficialCode(monkeypatch)
        monkeypatch.setattr(OfficialCommitChecker, 'isOfficial', lambda self, commit: True)
        super().__init__(node_dir, monkeypatch, mc_mode, mc_shift=mc_shift)



    def runPass(self):
        """ Download, solve and upload, as the main program of a child does in one pass. """

        self.start()
        self.solve()
        self.upload()



    def upload(self):
        """ Upload the results, and delete them from the databases of the node if it succeeded. """

        handler = self.dh.remote_data_handler
        is_simple = self.mc_mode == MCMODE_PHASE1
        if not handler.pendingUpload(self.output_dir, db_dir=self.db_dir, check_phase1=is_simple):
            return

        if is_simple:
            self.dh.closeTrajectoryDatabase()
            self.dh.closeObservationsDatabase()

        uploaded = handler.uploadToRemote(self.output_dir, db_dir=self.db_dir, \
            db_names=(('trajectories',) if is_simple else ()), upload_phase1=is_simple)

        if is_simple:
            self.dh.trajectory_db = TrajectoryDatabase(self.db_dir, purge_records=bool(uploaded))
            self.dh.observations_db = ObservationsDatabase(self.db_dir, purge_records=bool(uploaded))



def connectNodes(small, nodes):
    """ Write the configuration of a parent with child nodes.

    Arguments:
        small: [SmallCorrelator] The parent.
        nodes: [list] ChildNode objects.
    """

    with open(os.path.join(small.db_dir, 'wmpl_remote.cfg'), 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\n')
        for node in nodes:
            f.write('{} = {},10,{}\n'.format(node.name, node.home, node.mc_mode))



def makeMatched(obs_ids):
    """ Make a candidate.

    Arguments:
        obs_ids: [list] Observation IDs.

    Return:
        [list] (observation, meteor, plane intersection) of every observation.
    """

    return [(types.SimpleNamespace(obs_id=obs_id, id=obs_id, ignore_station=False, \
        jdt_ref=datetime2JD(REF_DT)), types.SimpleNamespace(id=obs_id, station_code=obs_id[:6], \
        reference_dt=REF_DT, data=[0, 0, 0, 0]), types.SimpleNamespace(conv_angle=0.5)) \
        for obs_id in obs_ids]



def readTable(db_path, query):
    """ Read from a database without changing it.

    Arguments:
        db_path: [str] Path to the database.
        query: [str] SQL query.

    Return:
        [list] The rows.
    """

    con = sqlite3.connect(db_path)
    rows = con.execute(query).fetchall()
    con.close()

    return rows



def findProblems(state, obs_ids):
    """ Check that the files and the databases fit together.

    Arguments:
        state: [dict] State read by getState().
        obs_ids: [list] All observations of the meteor.

    Return:
        [list] Descriptions of the problems, which is empty if there are none.
    """

    problems = ["hidden folder left"]*len(state['hidden'])

    # The solutions in the folders and the valid rows of the database
    on_disk = {}
    for folder, files in state['folders'].items():
        trajs = [(name, traj) for name, traj in files.items() if name.endswith('.pickle')]
        if len(trajs) != 1:
            problems.append("folder without a solution")
            continue

        (name, (traj_id, phase_1_only, _)), = trajs
        on_disk[folder + '/' + name] = (traj_id, phase_1_only)

        # The report and the plots have to be of the same solution
        for file_name, text in files.items():
            if file_name.endswith('_report.txt') and (text != "{} {}".format(traj_id, phase_1_only)):
                problems.append("report of another solution")
            elif file_name.endswith('.png') and (text != traj_id):
                problems.append("plot of another solution")
            elif not file_name.endswith(('.pickle', '.png', '_report.txt')):
                problems.append("temporary file {}".format(file_name[:5]))

    in_db = dict((row[2], (row[0], bool(row[3]))) for row in state['rows'] if row[1] != 0)
    for path in sorted(set(on_disk) | set(in_db)):
        if path not in in_db:
            problems.append("folder without a row")
        elif path not in on_disk:
            problems.append("row without a folder")
        elif on_disk[path] != in_db[path]:
            problems.append("row of another solution")

    # The observations are used by one solution and paired, or they are not paired
    used_ids = [obs_id for row in state['rows'] if row[1] != 0 for obs_id in json.loads(row[4])]
    queued = bool(state['queues']['geocentric/queue'])
    if len(set(used_ids)) < len(used_ids):
        problems.append("two solutions of the meteor")
    if queued and in_db:
        problems.append("published and in the geocentric queue")
    for obs_id in obs_ids:
        if (obs_id in state['paired']) and (obs_id not in used_ids) and (not queued):
            problems.append("lost observation {}".format(obs_id[-1]))
        elif (obs_id not in state['paired']) and (obs_id in used_ids):
            problems.append("unpaired observation {}".format(obs_id[-1]))

    if any(row[1] == 2 for row in state['rows']):
        problems.append("claim left")

    # The queue of the Monte Carlo stage has every valid solution without it and no other
    needed = set(path.split('/')[-2] + '_trajectory.pickle' for path, (_, phase_1_only) in in_db.items() \
        if phase_1_only)
    if needed - set(state['queues']['phase1']):
        problems.append("missing in the Monte Carlo queue")
    if set(state['queues']['phase1']) - needed:
        problems.append("old input in the Monte Carlo queue")

    return problems
