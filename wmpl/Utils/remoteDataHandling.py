# The MIT License

# Copyright (c) 2024 Mark McIntyre

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

""" Data exchange over SFTP between the parent and the child nodes of distributed trajectory processing. """

from __future__ import print_function, division, absolute_import

import errno
import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import tempfile
import time
import uuid
from configparser import ConfigParser

import paramiko

from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.OSTools import writeTextAtomic, wmplGitInfo, runGit, isDirChecked
from wmpl.Trajectory.SolverVersion import SOLVER_VERSION, MIN_REMOTE_SOLVER_VERSION, TRAJ_DB_VERSION, \
    formatSolverVersion


log = logging.getLogger("wmpl_logger")

# Name of the empty file uploaded last into a trajectory folder, which marks that the upload is complete
UPLOAD_COMPLETE_MARKER = 'upload_complete'

# Longest time for which a child waits for the parent to take a trajectory folder before it uploads another
#   one with the same name (s)
UPLOAD_WAIT_TIME = 3*86400

# Name of the file in the database folder which marks that the last database upload failed
DB_UPLOAD_PENDING_MARKER = 'db_upload_pending'

# Name of the remote file updated by a child while active so live batches are not reclaimed early
HEARTBEAT_FILE = 'heartbeat'

# Sidecar file tracking configured child homes so removed nodes are still drained
KNOWN_NODES_FILE = 'known_remote_nodes.json'

# Delimiters used in unique remote dispatch file names
PHASE1_TID_TAG = '__tid_'
PHASE1_TOKEN_TAG = '__tok_'
CAND_DISP_TAG = '__disp_'

# Default cap for unlimited (-1) remote child queues
MAX_REMOTE_CHILD_CAPACITY = 1000

# File in a child's folder on the parent with the solver version and the git information of the child
SOLVER_VERSION_FILE = 'solver_version.json'

# File in a child's folder on the parent with the oldest solver version the parent accepts
MIN_SOLVER_VERSION_FILE = 'min_solver_version'

# Number of times the version report of a child is read while the child replaces it, 0.05 s apart, for servers
#   where the report cannot be replaced in one step (Windows)
NODE_REPORT_READ_TRIES = 40

# Notice which the parent leaves in the folder of a child whose results it does not accept
VERSION_NOTICE_FILE = 'VERSION_REJECTED.txt'

# Repository and branch whose code a parent accepts results from, unless wmpl_remote.cfg gives others
DEFAULT_OFFICIAL_REPO = 'https://github.com/wmpg/WesternMeteorPyLib.git'
DEFAULT_OFFICIAL_BRANCH = 'master'

# Folder of the local references under which the parent keeps the fetched official branches
OFFICIAL_REF_PREFIX = 'refs/wmpl_official/'



def versionRejectionMessage(reason, official_repo, official_branch):
    """ Message shown to the operator of a child node whose results the parent does not accept.

    Arguments:
        reason: [str] Why the results are not accepted.
        official_repo: [str] Repository of the code the parent accepts.
        official_branch: [str] Branch of the code the parent accepts.

    Return:
        [str] The message.
    """

    return "Rejected due to version mismatch: {:s}. Its results are not used and it gets no new work. " \
        "Please run the official WMPL code ({:s}, branch {:s}), update to the latest version and restart " \
        "the correlator.".format(reason, official_repo, official_branch)



def readNodeReport(files_dir):
    """ Read the solver version and the git information which a child node reported in its folder on the
        parent.

    Arguments:
        files_dir: [str] The 'files' folder of the child on the parent.

    Return:
        [dict] The report, with the keys 'solver_version', 'traj_db_version', 'commit', 'branch', 'origin'
            and 'dirty', or None if the child did not report.
    """

    report_path = os.path.join(files_dir, SOLVER_VERSION_FILE)

    # Try again for a moment while the child replaces the report, as on some servers it cannot be replaced in
    #   one step, so it may be missing or locked for a moment
    for _ in range(NODE_REPORT_READ_TRIES):

        try:
            with open(report_path) as f:
                report = json.load(f)
            report['solver_version'] = int(report['solver_version'])

            # The first version of the tables was not reported
            report['traj_db_version'] = int(report.get('traj_db_version', 1))
            return report

        except FileNotFoundError:

            # The child did not report, unless its new report waits to replace the old one or has just
            #   replaced it
            if not (os.path.isfile(report_path + '.filepart') or os.path.isfile(report_path)):
                return None

        except Exception:
            pass

        time.sleep(0.05)


    return None



def noticeKey(report):
    """ First line of a rejection notice, which names the code the notice is about, so a child which has
        changed its code since ignores an old notice.

    Arguments:
        report: [dict] Report of the child, see readNodeReport(), or None.

    Return:
        [str] The line.
    """

    report = report or {}
    return "code: version {:s}, commit {:s}, modified {:s}".format(str(report.get('solver_version')), \
        str(report.get('commit')), str(report.get('dirty')))



class OfficialCommitChecker(object):
    """ Check whether commits are on the official branch, using the git repository of the installed WMPL. """

    def __init__(self, official_repo, official_branch, repo_dir=None):
        """ Checker of commits against the official branch.

        Arguments:
            official_repo: [str] URL or path of the official repository.
            official_branch: [str] Official branch.

        Keyword arguments:
            repo_dir: [str] Git repository used to fetch the official branch into. The repository of the
                installed WMPL if None, None by default.
        """

        if repo_dir is None:
            import wmpl
            repo_dir = os.path.dirname(os.path.abspath(wmpl.__file__))

        self.official_repo = official_repo
        self.official_branch = official_branch
        self.repo_dir = repo_dir

        # Keep each official repository and branch under its own reference, so a branch fetched earlier from
        #   another source is never used in its place
        self.ref = OFFICIAL_REF_PREFIX + hashlib.sha1("{:s} {:s}".format(official_repo, \
            official_branch).encode('utf-8')).hexdigest()[:16]
        self.fetched = False
        self.fetch_ok = False
        self.verdicts = {}



    def fetch(self):
        """ Fetch the official branch, at most once in the life of the checker.

        Return:
            [bool] True if the official branch is available, fetched now or earlier.
        """

        if not self.fetched:
            self.fetched = True
            code, _ = runGit(self.repo_dir, ['fetch', '--quiet', self.official_repo, \
                '+refs/heads/{:s}:{:s}'.format(self.official_branch, self.ref)])
            self.fetch_ok = (code == 0)
            if not self.fetch_ok:
                log.warning("unable to fetch the official branch {:s} of {:s}, using the last fetched " \
                    "one".format(self.official_branch, self.official_repo))

        code, _ = runGit(self.repo_dir, ['rev-parse', '--verify', '--quiet', self.ref])
        return code == 0



    def isOfficial(self, commit):
        """ Check if a commit is on the official branch.

        Arguments:
            commit: [str] Hash of the commit.

        Return:
            [bool] True if the commit is on the official branch, False if it is not, and None if this could
                not be checked.
        """

        if commit in self.verdicts:
            return self.verdicts[commit]

        if not re.match(r'^[0-9a-f]{40}$', str(commit)):
            return False

        # Fetch the official branch once a commit not checked before appears
        if not self.fetch():
            return None

        code, _ = runGit(self.repo_dir, ['merge-base', '--is-ancestor', commit, self.ref])
        if code == 0:
            verdict = True
        elif code == 1:
            verdict = False

        # A commit unknown to the repository (exit code 128) is not on the official branch, unless the fetch
        #   failed and the commit may be newer than the last fetched branch
        elif (code == 128) and self.fetch_ok:
            verdict = False
        else:
            verdict = None

        self.verdicts[commit] = verdict
        return verdict





def makeDispatchedPhase1Name(file_name, traj_id, token=None):
    """ Embed the trajectory ID and optional assignment token into a phase1 pickle name for unique remote
        dispatch.

    Arguments:
        file_name: [str] Base phase1 pickle file name.
        traj_id: [str] Trajectory identifier.

    Keyword arguments:
        token: [str] Assignment-unique token so a recalled and re-dispatched trajectory receives a distinct
            file name on the same child. None by default.

    Return:
        [str] Dispatched file name containing the trajectory ID and token when provided.
    """

    base = stripDispatchedPhase1Name(file_name)
    tag = ""
    if traj_id:
        safe_tid = re.sub(r'[^A-Za-z0-9_.-]', '_', str(traj_id))
        tag += '{}{}'.format(PHASE1_TID_TAG, safe_tid)
    if token:
        safe_tok = re.sub(r'[^A-Za-z0-9_.-]', '_', str(token))
        tag += '{}{}'.format(PHASE1_TOKEN_TAG, safe_tok)
    if not tag:
        return file_name

    suffix = '_trajectory.pickle'
    if base.endswith(suffix):
        return '{}{}{}'.format(base[:-len(suffix)], tag, suffix)
    if base.endswith('.pickle'):
        return '{}{}.pickle'.format(base[:-7], tag)
    return '{}{}'.format(base, tag)



def extractPhase1TrajId(file_name):
    """ Extract an embedded trajectory ID from a dispatched phase1 pickle or receipt file name.

    Arguments:
        file_name: [str] File name or path.

    Return:
        [str] Extracted trajectory ID, or None if not present.
    """

    base = os.path.basename(file_name)
    if '.pickle-' in base:
        base = base.split('.pickle-', 1)[0] + '.pickle'
    if PHASE1_TID_TAG not in base:
        return None

    after = base.split(PHASE1_TID_TAG, 1)[1]
    if PHASE1_TOKEN_TAG in after:
        after = after.split(PHASE1_TOKEN_TAG, 1)[0]
    suffix = '_trajectory.pickle'
    if after.endswith(suffix):
        return after[:-len(suffix)] or None
    if after.endswith('.pickle'):
        return after[:-7] or None
    return after or None



def extractPhase1Token(file_name):
    """ Extract an embedded assignment token from a dispatched phase1 pickle or receipt file name.

    Arguments:
        file_name: [str] File name or path.

    Return:
        [str] Extracted assignment token, or None if not present.
    """

    base = os.path.basename(file_name)
    if '.pickle-' in base:
        base = base.split('.pickle-', 1)[0] + '.pickle'
    if PHASE1_TOKEN_TAG not in base:
        return None

    after = base.split(PHASE1_TOKEN_TAG, 1)[1]
    suffix = '_trajectory.pickle'
    if after.endswith(suffix):
        return after[:-len(suffix)] or None
    if after.endswith('.pickle'):
        return after[:-7] or None
    return after or None



def stripDispatchedPhase1Name(file_name):
    """ Strip any embedded trajectory ID and assignment token tags from a dispatched phase1 file name.

    Arguments:
        file_name: [str] Dispatched or plain phase1 file name.

    Return:
        [str] Base phase1 file name without the trajectory ID or token tags.
    """

    base = os.path.basename(file_name)
    if '.pickle-' in base:
        base = base.split('.pickle-', 1)[0] + '.pickle'
    if PHASE1_TID_TAG in base:
        prefix, after = base.split(PHASE1_TID_TAG, 1)
    elif PHASE1_TOKEN_TAG in base:
        prefix, after = base.split(PHASE1_TOKEN_TAG, 1)
    else:
        return base

    suffix = '_trajectory.pickle'
    if after.endswith(suffix):
        return prefix + suffix
    if after.endswith('.pickle'):
        return prefix + '.pickle'
    return prefix



def makeDispatchedCandName(file_name, token=None):
    """ Append a unique dispatch token to a candidate pickle name before sending it to a child.

    Arguments:
        file_name: [str] Base candidate pickle file name.

    Keyword arguments:
        token: [str] Explicit dispatch token. Random 8-char hex string by default.

    Return:
        [str] Dispatched candidate pickle file name.
    """

    base = stripDispatchToken(os.path.basename(file_name))
    if token is None:
        token = uuid.uuid4().hex[:8]
    if base.endswith('.pickle'):
        return '{}{}{}.pickle'.format(base[:-7], CAND_DISP_TAG, token)
    return '{}{}{}'.format(base, CAND_DISP_TAG, token)



def stripDispatchToken(file_name):
    """ Strip any remote dispatch token and receipt node suffix from a candidate file name.

    Arguments:
        file_name: [str] Candidate pickle file name, receipt name, or candidate ID.

    Return:
        [str] Base candidate pickle file name or candidate ID without dispatch tags.
    """

    base = os.path.basename(file_name)
    if '.pickle-' in base:
        base = base.split('.pickle-', 1)[0] + '.pickle'
    if CAND_DISP_TAG not in base:
        return base

    prefix, after = base.split(CAND_DISP_TAG, 1)
    if after.endswith('.pickle'):
        return prefix + '.pickle'
    return prefix



def getKey(fname):
    """ Load a private SSH key, trying the RSA, ECDSA and Ed25519 key types in turn.

    Arguments:
        fname: [str] Path to the private key file.

    Return:
        key: [paramiko.PKey] Loaded key, None if the key type is not recognised.
    """

    key = None
    for pkey_class in (paramiko.RSAKey, paramiko.ECDSAKey, paramiko.Ed25519Key):
        try:
            key = pkey_class.from_private_key_file(fname)
            log.debug("Loaded SSH key type {}".format(pkey_class.__name__))
            break
        except Exception:
            pass
    return key



def _nodeHasPendingFiles(dirpath):
    """ Check whether a remote node directory still contains queued work, uploads, or receipts.

    Arguments:
        dirpath: [str] Node home directory on the parent.

    Return:
        [bool] True if any pending files remain under files/.
    """

    files_dir = os.path.join(dirpath, 'files')
    files_dir_ok = isDirChecked(files_dir)
    if files_dir_ok is None:
        raise OSError(errno.EACCES, 'unable to check the folder', files_dir)
    if not files_dir_ok:
        return False

    # Check uploaded databases
    for fname in os.listdir(files_dir):
        if fname.endswith('.db'):
            return True

    # Check candidate, phase1, and trajectory queues
    for rel_sub in ['candidates', os.path.join('candidates', 'inprogress'), \
            os.path.join('candidates', 'processed'), 'phase1', os.path.join('phase1', 'inprogress'), \
            os.path.join('phase1', 'processed'), 'trajectories']:
        sub_dir = os.path.join(files_dir, rel_sub)
        sub_dir_ok = isDirChecked(sub_dir)
        if sub_dir_ok is None:
            raise OSError(errno.EACCES, 'unable to check the folder', sub_dir)
        if sub_dir_ok and os.listdir(sub_dir):
            return True

    return False



class RemoteNode(object):
    """ Representation of a remote child node for distributed trajectory processing. """

    def __init__(self, nodename, dirpath, capacity, mode, active=False):
        """ A node which takes part in distributed trajectory processing.

        Arguments:
            nodename: [str] Name of the node.
            dirpath: [str] Home directory of the node on the parent, which contains its 'files' folder.
            capacity: [int] Number of items which may be queued for the node. 0 disables the node and -1
                means unlimited.
            mode: [int] Processing stage of the node, 1 for the simple stage and 2 for the Monte Carlo
                stage.

        Keyword arguments:
            active: [bool] Whether the node is active. False by default.
        """

        self.nodename = nodename
        self.dirpath = dirpath
        self.capacity = int(capacity)
        self.mode = int(mode)
        self.active = active



class RemoteDataHandler(object):
    """ SFTP data exchange handler between parent and child processing nodes. """

    def __init__(self, cfg_file):
        """ Data exchange between the parent and the child nodes. Reads the remote configuration file and
            sets up the parent or the child mode.

        Arguments:
            cfg_file: [str] Path to the remote configuration file (wmpl_remote.cfg).
        """

        self.initialised = False
        self.mode = 'none'
        self.nodenames = []
        self.nodes = []
        self.drain_nodes = []
        self.unavailable_nodes = {}
        self.capacity = None

        self.host = None
        self.user = None
        self.key = None
        self.port = 22

        self.ssh_client = None
        self.sftp_client = None

        # Message for the operator, set on a child whose results the parent does not accept
        self.version_rejected = None

        # Code whose results a parent accepts, and the checks of the reports of its children in this pass
        self.official_repo = DEFAULT_OFFICIAL_REPO
        self.official_branch = DEFAULT_OFFICIAL_BRANCH
        self.commit_checker = None
        self.node_verdicts = {}

        if not os.path.isfile(cfg_file):
            log.warning('unable to find {}, not enabling remote processing'.format(cfg_file))
            return

        cfg = ConfigParser()
        cfg.read(cfg_file)
        if not cfg.has_option('mode', 'mode'):
            log.warning('remote cfg: [mode] section/key missing, not enabling remote processing')
            return
        parsed_mode = cfg['mode']['mode'].strip().lower()
        parsed_mode = 'parent' if parsed_mode == 'master' else parsed_mode
        if parsed_mode not in ['child', 'parent']:
            log.warning('remote cfg: mode must be parent or child, not enabling remote processing')
            return

        if parsed_mode == 'parent':

            # The repository and branch of the code whose results are accepted
            self.official_repo = cfg['mode'].get('official_repo', DEFAULT_OFFICIAL_REPO).strip()
            self.official_branch = cfg['mode'].get('official_branch', DEFAULT_OFFICIAL_BRANCH).strip()

            if 'children' not in cfg.sections():
                log.warning('remote cfg: children section missing, not enabling remote processing')
                return

            # Parse every configured child, keeping disabled or malformed entries in drain_nodes if accessible
            configured_nodes = []
            seen_names = set()
            for nn, raw_val in cfg['children'].items():
                parts = [p.strip() for p in raw_val.split(',')]
                if not parts or not parts[0]:
                    log.warning('remote cfg: malformed child entry for {}'.format(nn))
                    continue
                dirpath = parts[0]
                if len(parts) == 3:
                    try:
                        cap = int(parts[1])
                        node_mode = int(parts[2])
                    except ValueError:
                        log.warning('remote cfg: non-integer capacity/mode for {}, draining only'.format(nn))
                        cap = 0
                        node_mode = 0
                else:
                    log.warning('remote cfg: malformed child entry for {}, draining only'.format(nn))
                    cap = 0
                    node_mode = 0

                # Check that the node's files folder is accessible
                files_ok = False
                try:
                    files_ok = os.path.isdir(os.path.join(dirpath, 'files'))
                except Exception:
                    files_ok = False

                if not files_ok:
                    cap = 0

                node = RemoteNode(nn, dirpath, cap, node_mode)
                configured_nodes.append((node, files_ok))
                seen_names.add(nn)

            # Merge with previously known remote nodes so removed entries are still drained until empty
            known_path = os.path.join(os.path.dirname(os.path.abspath(cfg_file)), KNOWN_NODES_FILE)
            known_map = {}
            if os.path.isfile(known_path):
                try:
                    with open(known_path, 'r') as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        known_map = loaded
                except Exception:
                    known_map = {}

            active_nodes = []
            drain_nodes = []
            unavailable_nodes = {}
            updated_known = {}
            for node, files_ok in configured_nodes:
                if files_ok:
                    updated_known[node.nodename] = {'dirpath': node.dirpath, 'mode': node.mode}
                else:
                    unavailable_nodes[node.nodename] = node.dirpath
                    if node.nodename in known_map:
                        updated_known[node.nodename] = known_map[node.nodename]
                if (node.capacity != 0) and (node.mode != 0) and files_ok:
                    active_nodes.append(node)
                elif files_ok:
                    node.capacity = 0
                    drain_nodes.append(node)

            # Retain removed nodes in drain_nodes while they still have pending files to drain
            for nn, info in known_map.items():
                if nn in seen_names or not isinstance(info, dict):
                    continue
                dirpath = info.get('dirpath')
                node_mode = int(info.get('mode', 0))
                if not dirpath:
                    continue

                # A removed node whose folder cannot be read is kept as unavailable, and drained later
                try:
                    has_pending = _nodeHasPendingFiles(dirpath)
                except OSError as e:
                    log.warning('unable to inspect the folder of the removed node {}: {}'.format(nn, e))
                    unavailable_nodes[nn] = dirpath
                    updated_known[nn] = {'dirpath': dirpath, 'mode': node_mode}
                    continue

                if has_pending:
                    drain_nodes.append(RemoteNode(nn, dirpath, 0, node_mode))
                    updated_known[nn] = {'dirpath': dirpath, 'mode': node_mode}

            try:
                tmp_known = '{}.{}.tmp'.format(known_path, os.getpid())
                with open(tmp_known, 'w') as f:
                    json.dump(updated_known, f)
                os.replace(tmp_known, known_path)
            except Exception:
                pass

            active_nodes.append(RemoteNode('localhost', None, -1, -1))
            self.nodenames = [n.nodename for n in active_nodes if n.nodename != 'localhost']
            self.nodes = active_nodes
            self.drain_nodes = drain_nodes
            self.unavailable_nodes = unavailable_nodes
            self.mode = 'parent'
            activenodes = [n.nodename for n in self.nodes]
            log.info(' using nodes {}'.format(activenodes))
            if self.drain_nodes:
                log.info(' draining nodes {}'.format([n.nodename for n in self.drain_nodes]))
        else:
            # Child mode
            if 'sftp' not in cfg.sections() or 'key' not in cfg['sftp'] or 'host' not in cfg['sftp'] \
                or 'user' not in cfg['sftp']:
                log.warning('remote cfg: sftp user, key or host missing, not enabling remote processing')
                return

            self.host = cfg['sftp']['host']
            self.user = cfg['sftp']['user']
            self.key = os.path.normpath(os.path.expanduser(cfg['sftp']['key']))
            if 'port' not in cfg['sftp']:
                self.port = 22
            else:
                self.port = int(cfg['sftp']['port'])
            self.mode = 'child'

        self.initialised = True
        return



    def getAllRemoteNodes(self):
        """ Return all remote child nodes that should be drained or merged, including disabled nodes.

        Return:
            [list] RemoteNode instances excluding localhost.
        """

        return [n for n in self.nodes if n.nodename != 'localhost'] + list(self.drain_nodes)



    def getSFTPConnection(self, verbose=False):
        """ Connect to the parent node over SFTP, if not already connected.

        Keyword arguments:
            verbose: [bool] Log each step of the connection. False by default.

        Return:
            [bool] True if connected, False otherwise.
        """

        if not self.initialised:
            return False

        if self.sftp_client:
            return True

        log.info('Connecting to {}:{} as {}....'.format(self.host, self.port, self.user))

        if not os.path.isfile(os.path.expanduser(self.key)):
            log.warning('ssh keyfile {} missing'.format(self.key))
            return False

        self.ssh_client = paramiko.SSHClient()
        if verbose:
            log.info('created paramiko ssh client....')
        self.ssh_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        pkey = getKey(self.key)
        if pkey is None:
            log.warning('ssh keyfile {} type unknown, cannot be used'.format(self.key))
            return False
        try:
            if verbose:
                log.info('connecting....')
            self.ssh_client.connect(hostname=self.host, username=self.user, port=self.port, \
                pkey=pkey, look_for_keys=False, timeout=10)
            if verbose:
                log.info('connected....')
            self.sftp_client = self.ssh_client.open_sftp()
            if verbose:
                log.info('created client')
            return True

        except Exception as e:

            log.warning('sftp connection to remote host failed')
            log.warning(e)
            self.closeSFTPConnection()
            return False



    def closeSFTPConnection(self):
        """ Close the SFTP and the SSH connections. """

        if self.sftp_client:
            try:
                self.sftp_client.close()
            except Exception:
                pass
            self.sftp_client = None
        if self.ssh_client:
            try:
                self.ssh_client.close()
            except Exception:
                pass
            self.ssh_client = None
        return

    ########################################################
    # Functions used by the client nodes



    def _ensureRemoteDirs(self):
        """ Create standard remote child directories on the parent if they do not exist yet. """

        rem_dirs = [('files',), ('files', 'candidates'), ('files', 'candidates', 'inprogress'), \
            ('files', 'candidates', 'processed'), ('files', 'phase1'), ('files', 'phase1', 'inprogress'), \
            ('files', 'phase1', 'processed'), ('files', 'trajectories')]
        for pth in [posixpath.join(*parts) for parts in rem_dirs]:
            try:
                self.sftp_client.mkdir(pth)
                self.sftp_client.chmod(pth, 0o777)
            except Exception:
                pass

        self._reportSolverVersionOpen()



    def _reportSolverVersionOpen(self):
        """ Tell the parent the solver version and the git information of this child, and check whether the
            parent accepts them, on the currently open SFTP session. Sets version_rejected to the message for
            the operator if it does not.

        Return:
            [bool] True if the parent accepts the results of this child.
        """

        if not self.sftp_client:
            return self.version_rejected is None

        report = wmplGitInfo()
        report['solver_version'] = SOLVER_VERSION
        report['traj_db_version'] = TRAJ_DB_VERSION

        # Write the report of this child
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix='wmpl_ver_')
            with os.fdopen(fd, 'w') as f:
                json.dump(report, f)
            self.putWithRetry(tmp_path, posixpath.join('files', SOLVER_VERSION_FILE))
        except Exception:
            pass
        finally:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        self.version_rejected = None

        # Read the oldest version the parent accepts and its official code, accepting any version if the
        #   parent gives none
        min_version = None
        official_repo, official_branch = DEFAULT_OFFICIAL_REPO, DEFAULT_OFFICIAL_BRANCH
        try:
            with self.sftp_client.open(posixpath.join('files', MIN_SOLVER_VERSION_FILE), 'r') as f:
                min_lines = f.read().decode('utf-8').split()
            min_version = int(min_lines[0])
            if len(min_lines) >= 3:
                official_repo, official_branch = min_lines[1], min_lines[2]
        except Exception:
            min_version = None

        # Read a notice of the parent, which applies only to the code this child reports now
        notice = None
        try:
            with self.sftp_client.open(posixpath.join('files', VERSION_NOTICE_FILE), 'r') as f:
                notice = f.read().decode('utf-8')
        except Exception:
            notice = None

        if (min_version is not None) and (SOLVER_VERSION < min_version):
            reason = "the version {:s} of this node is older than the minimum {:s}".format( \
                formatSolverVersion(SOLVER_VERSION), formatSolverVersion(min_version))
            self.version_rejected = versionRejectionMessage(reason, official_repo, official_branch)

        elif notice:
            lines = notice.splitlines()
            if lines and (lines[0] == noticeKey(report)) and (len(lines) > 1):
                self.version_rejected = lines[1]

        return self.version_rejected is None



    def nodeRejection(self, files_dir):
        """ Check whether the parent accepts the results of a child node, see nodeVerdict().

        Arguments:
            files_dir: [str] The 'files' folder of the child on the parent.

        Return:
            [str] Why the results are not accepted, or None if they are.
        """

        return self.nodeVerdict(files_dir)[0]



    def nodeVerdict(self, files_dir):
        """ Check whether the parent accepts the results of a child node, from the report of the child.

        Arguments:
            files_dir: [str] The 'files' folder of the child on the parent.

        Return:
            (reason, report):
                - reason: [str] Why the results are not accepted, or None if they are.
                - report: [dict] The report the verdict is about, or None if there is none.
        """

        report = readNodeReport(files_dir)
        key = (files_dir, json.dumps(report, sort_keys=True))
        if key in self.node_verdicts:
            return self.node_verdicts[key], report

        if (report is None) or (not report.get('commit')) or (report.get('dirty') is None):
            reason = "version information missing"

        elif report['solver_version'] < MIN_REMOTE_SOLVER_VERSION:
            reason = "the version {:s} of this node is older than the minimum {:s}".format( \
                formatSolverVersion(report['solver_version']), formatSolverVersion(MIN_REMOTE_SOLVER_VERSION))

        elif report['dirty']:
            reason = "this node runs WMPL with local modifications"

        else:
            if self.commit_checker is None:
                self.commit_checker = OfficialCommitChecker(self.official_repo, self.official_branch)

            official = self.commit_checker.isOfficial(report['commit'])
            if official:
                reason = None
            elif official is None:
                reason = "the commit {:s} of this node could not be checked against the official branch " \
                    "{:s} {:s}".format(report['commit'], self.official_repo, self.official_branch)
            else:
                reason = "the commit {:s} of this node is not on the official branch {:s} {:s} (fork or " \
                    "other branch)".format(report['commit'], self.official_repo, self.official_branch)

        self.node_verdicts[key] = reason
        return reason, report



    def nodeAccepted(self, files_dir):
        """ Check whether the parent accepts the results of a child node, see nodeRejection().

        Arguments:
            files_dir: [str] The 'files' folder of the child on the parent.

        Return:
            [bool] True if the results are accepted.
        """

        return self.nodeRejection(files_dir) is None



    def isNodeNewer(self, files_dir):
        """ Check whether a child node uses newer database tables than this parent, which does not know how to
            handle its results.

        Arguments:
            files_dir: [str] The 'files' folder of the child on the parent.

        Return:
            [bool] True if the parent has to be updated before it exchanges data with the child.
        """

        report = readNodeReport(files_dir)

        return (report is not None) and (report['traj_db_version'] > TRAJ_DB_VERSION)



    def updateNodeNotices(self, files_dir):
        """ Publish the oldest accepted solver version in the folder of a child node, and write or remove the
            notice for its operator.

        Arguments:
            files_dir: [str] The 'files' folder of the child on the parent.

        Return:
            (reason, report):
                - reason: [str] Why the results of the child are not accepted, or None if they are.
                - report: [dict] The report of the child the verdict is about, or None.
        """

        # Publish the oldest accepted version and the official code, so the child can check its version
        #   before it does any work
        min_path = os.path.join(files_dir, MIN_SOLVER_VERSION_FILE)
        min_text = "{:d}\n{:s}\n{:s}\n".format(MIN_REMOTE_SOLVER_VERSION, self.official_repo, \
            self.official_branch)
        try:
            with open(min_path) as f:
                published = f.read()
        except OSError:
            published = None
        if published != min_text:
            try:
                writeTextAtomic(min_path, min_text)
            except OSError:
                log.warning('unable to write {}'.format(min_path))

        reason, report = self.nodeVerdict(files_dir)
        notice_path = os.path.join(files_dir, VERSION_NOTICE_FILE)
        if reason is None:
            if os.path.isfile(notice_path):
                try:
                    os.remove(notice_path)
                except OSError:
                    pass
        else:
            notice = noticeKey(report) + "\n" + versionRejectionMessage(reason, self.official_repo, \
                self.official_branch) + "\n"
            try:
                writeTextAtomic(notice_path, notice)
            except OSError:
                log.warning('unable to write {}'.format(notice_path))

        return reason, report



    def _touchHeartbeatOpen(self):
        """ Write a fresh remote heartbeat file on the currently open SFTP session. """

        if not self.sftp_client:
            return False

        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix='wmpl_hb_')
            with os.fdopen(fd, 'w') as f:
                f.write('{:.0f}\n'.format(time.time()))
            return self.putWithRetry(tmp_path, posixpath.join('files', HEARTBEAT_FILE))
        except Exception:
            return False
        finally:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass



    def touchHeartbeat(self, verbose=False):
        """ Refresh the remote heartbeat file so the parent knows this child is still working.

        Keyword arguments:
            verbose: [bool] Log connection steps. False by default.

        Return:
            [bool] True if the heartbeat was updated, False otherwise.
        """

        if not self.initialised or not self.getSFTPConnection(verbose=verbose):
            return False
        ok = self._touchHeartbeatOpen()
        self.closeSFTPConnection()
        return ok



    def _moveRemoteToInprogressOpen(self, datatype, file_name, retries=3):
        """ Move a downloaded remote input from files/<datatype>/ to files/<datatype>/inprogress/ on the
            currently open SFTP session, retrying transient failures.

        Arguments:
            datatype: [str] Queue folder name ('candidates' or 'phase1').
            file_name: [str] Remote file name.

        Keyword arguments:
            retries: [int] Number of rename attempts. 3 by default.

        Return:
            [bool] True if the file is now in inprogress/, False otherwise.
        """

        if not self.sftp_client:
            return False
        rem_src = posixpath.join('files', datatype, file_name)
        rem_dst = posixpath.join('files', datatype, 'inprogress', file_name)
        for attempt in range(max(1, retries)):
            try:
                self.sftp_client.rename(rem_src, rem_dst)
                return True
            except FileNotFoundError:
                try:
                    self.sftp_client.stat(rem_dst)
                    return True
                except Exception:
                    return False
            except OSError as e:
                if getattr(e, 'errno', None) == errno.ENOENT:
                    try:
                        self.sftp_client.stat(rem_dst)
                        return True
                    except Exception:
                        return False
                if attempt + 1 < retries:
                    time.sleep(1)
            except Exception:
                if attempt + 1 < retries:
                    time.sleep(1)
        return False



    def isInputStillInProgress(self, datatype, file_name, verbose=False, refresh_heartbeat=True, \
            promote_if_queued=False):
        """ Check over SFTP whether an assigned input file is still in inprogress/ (or queued) on the parent.

        Returns True conservatively on transient connection or SFTP errors so a brief network outage does
        not abort active work; returns False only when the parent reports that the file no longer exists
        in either inprogress/ or the queue folder. When promote_if_queued is True and the file is still in the
        top-level queue folder because an earlier rename failed after download, retries promoting it into
        inprogress/ so heartbeat protection applies. When the input is still active and refresh_heartbeat is
        True, refreshes the child heartbeat on the same SFTP session so long-running jobs are not reclaimed
        while actively polling.

        Arguments:
            datatype: [str] Queue folder name ('candidates' or 'phase1').
            file_name: [str] Dispatched file name in remote files/<datatype>/inprogress/.

        Keyword arguments:
            verbose: [bool] Log connection steps. False by default.
            refresh_heartbeat: [bool] Touch the remote heartbeat file when the input is confirmed active.
                True by default.
            promote_if_queued: [bool] Promote a top-level queued file into inprogress/ when confirmed active;
                set True only after the child already holds the local copy. False by default.

        Return:
            [bool] True if the file is still assigned on the parent (or status could not be checked), False
                if the parent has removed it.
        """

        if (not self.initialised) or (not file_name):
            return True
        if not self.getSFTPConnection(verbose=verbose):
            return True
        try:
            inprog_path = posixpath.join('files', datatype, 'inprogress', file_name)
            top_path = posixpath.join('files', datatype, file_name)
            for idx, rem_path in enumerate((inprog_path, top_path)):
                try:
                    self.sftp_client.stat(rem_path)
                    if (idx == 1) and promote_if_queued:
                        self._moveRemoteToInprogressOpen(datatype, file_name, retries=1)
                    if refresh_heartbeat:
                        self._touchHeartbeatOpen()
                    return True
                except FileNotFoundError:
                    continue
                except OSError as e:
                    if getattr(e, 'errno', None) == errno.ENOENT:
                        continue
                    return True
                except Exception:
                    return True
            return False
        finally:
            self.closeSFTPConnection()



    def putWithRetry(self, local_name, rem_name):
        """ Upload a file to the parent node. A temporary name is used, which is then renamed, because the
            remote node may be running several processes in parallel.

        Arguments:
            local_name: [str] Path of the file to upload.
            rem_name: [str] Target name of the file on the parent.

        Return:
            [bool] True if the upload succeeded, False otherwise.
        """

        if not os.path.isfile(local_name):
            return False
        temp_rem_name = '{}.filepart'.format(rem_name)
        errmsg = ""
        for i in range(10):
            try:
                if (self.sftp_client is None) and (not self.getSFTPConnection()):
                    time.sleep(1)
                    continue

                # Put the file under the temporary name and then rename it, retrying if this fails
                self.sftp_client.put(local_name, temp_rem_name)

                # Replace a file with the final name in one step where the server supports it, so a reader on
                #   the parent never finds it missing
                try:
                    self.sftp_client.posix_rename(temp_rem_name, rem_name)
                    return True
                except Exception:
                    pass

                # Otherwise remove any existing file with the final name and rename the file to it, returning
                #   immediately on success (a failed remove() shows up as a failed rename())
                try:
                    self.sftp_client.remove(rem_name)
                except Exception:
                    pass
                try:
                    self.sftp_client.rename(temp_rem_name, rem_name)
                    return True
                except Exception as e:
                    errmsg = e
            except Exception as e:
                errmsg = e

                # Reconnect on transfer errors in case the SSH/SFTP channel dropped
                self.closeSFTPConnection()
            time.sleep(1)
        log.warning('upload of {} failed after 10 retries, will be re-attempted on the next loop'.format( \
            local_name))
        log.warning('reason: {}'.format(errmsg))
        return False



    def getWithRetry(self, rem_name, local_name):
        """ Retrieve a file from the parent node via a temporary .part file, reconnecting between retries
            so a dropped connection never leaves a truncated or empty local file.

        Arguments:
            rem_name: [str] Name of the remote file to retrieve.
            local_name: [str] Local path to save the file to.

        Return:
            [bool] True if the download succeeded, False otherwise.
        """

        temp_local_name = '{}.part'.format(local_name)
        errmsg = ""
        for i in range(10):
            try:
                if (self.sftp_client is None) and (not self.getSFTPConnection()):
                    time.sleep(1)
                    continue

                self.sftp_client.get(rem_name, temp_local_name)
                os.replace(temp_local_name, local_name)
                return True
            except Exception as e:
                errmsg = e
                if os.path.isfile(temp_local_name):
                    try:
                        os.remove(temp_local_name)
                    except OSError:
                        pass
                self.closeSFTPConnection()
            time.sleep(1)
        log.warning('download of {} failed after 10 retries'.format(rem_name))
        log.warning('reason: {}'.format(errmsg))
        return False



    def collectRemoteData(self, datatype, output_dir, verbose=False):
        """ Collect the trajectory or candidate pickles from the parent node for local processing.

        Arguments:
            datatype: [str] Type of data to collect, 'candidates' or 'phase1'.
            output_dir: [str] Folder to put the pickles into, generally dh.output_dir.

        Keyword arguments:
            verbose: [bool] Log each downloaded file. False by default.

        Return:
            [bool] False if there is no connection, stop flag is set, or no data available, True otherwise.
        """

        if not self.initialised or not self.getSFTPConnection(verbose=verbose):
            return False

        self._ensureRemoteDirs()

        # Take no work if the parent does not accept the code of this child
        if self.version_rejected is not None:
            log.error(self.version_rejected)
            self.closeSFTPConnection()
            return False

        # Respect a stop file placed on the parent while the child is running
        try:
            if 'stop' in self.sftp_client.listdir('files'):
                log.info('stop file present on parent, skipping remote download')
                self.closeSFTPConnection()
                return False
        except Exception:
            pass

        local_dir = os.path.join(output_dir, datatype)
        local_processed_dir = os.path.join(local_dir, 'processed')
        os.makedirs(local_processed_dir, exist_ok=True)

        # Preserve any pending receipts from a previous failed upload instead of overwriting them
        receipt_file = os.path.join(output_dir, 'processed_{}.txt'.format(datatype))
        receipt_list = []
        receipt_set = set()
        if os.path.isfile(receipt_file):
            try:
                with open(receipt_file, 'r') as f:
                    for line in f:
                        name = line.strip()
                        if name and (name not in receipt_set):
                            receipt_list.append(name)
                            receipt_set.add(name)
            except Exception:
                pass

        already_processed = set(os.listdir(local_processed_dir))
        already_local = set(f for f in os.listdir(local_dir) if f.endswith('.pickle'))

        num_received = 0
        try:
            rem_dir = posixpath.join('files', datatype)
            files = self.sftp_client.listdir(rem_dir)
            files = [f for f in files if f.endswith('.pickle')]
            if len(files) == 0:
                log.info('no data available at this time')
                self.closeSFTPConnection()
                return bool(already_local)

            for trajfile in files:
                # Skip files already solved locally and waiting for receipt upload
                if trajfile in already_processed:
                    if trajfile not in receipt_set:
                        receipt_list.append(trajfile)
                        receipt_set.add(trajfile)
                    continue

                # Skip files already downloaded locally on an earlier pass, retrying inprogress promotion
                if trajfile in already_local:
                    if trajfile not in receipt_set:
                        receipt_list.append(trajfile)
                        receipt_set.add(trajfile)
                    self._moveRemoteToInprogressOpen(datatype, trajfile, retries=2)
                    continue

                fullname = posixpath.join(rem_dir, trajfile)
                localname = os.path.join(local_dir, trajfile)
                if verbose:
                    log.info('downloading {} to {}'.format(fullname, localname))

                if self.getWithRetry(fullname, localname):
                    num_received += 1
                    if trajfile not in receipt_set:
                        receipt_list.append(trajfile)
                        receipt_set.add(trajfile)

                    # Save the receipt before the input is moved, so a restart still acknowledges it
                    with open(receipt_file, 'a') as f:
                        f.write(trajfile + '\n')

                    # Move the downloaded input into remote inprogress/ so the parent distinguishes active work
                    self._moveRemoteToInprogressOpen(datatype, trajfile, retries=3)

            # Replace the receipt file atomically, so an interruption never leaves it truncated
            if receipt_list:
                writeTextAtomic(receipt_file, '\n'.join(receipt_list) + '\n')

            if num_received > 0:
                self._touchHeartbeatOpen()
        except Exception as e:
            log.warning('Problem with download')
            log.info(e)

        self.closeSFTPConnection()
        return (num_received > 0) or bool(already_local)



    def pendingUpload(self, source_dir, db_dir=None, check_phase1=True):
        """ Check whether there is any output waiting to be uploaded to the parent node, i.e. processed
            candidates or phase1 inputs, phase1 solutions, trajectories, or databases whose last upload
            failed.

        Arguments:
            source_dir: [str] Root folder containing the data, generally dh.output_dir.

        Keyword arguments:
            db_dir: [str] Folder containing the databases, generally dh.db_dir. source_dir is used if None,
                None by default.
            check_phase1: [bool] Check source_dir/phase1 for phase1 outputs (mode-1 child only). True by
                default.

        Return:
            [bool] True if there is output waiting to be uploaded, False otherwise.
        """

        if db_dir is None:
            db_dir = source_dir

        if os.path.isfile(os.path.join(db_dir, DB_UPLOAD_PENDING_MARKER)):
            return True

        for datatype in ['candidates', 'phase1']:
            if os.path.isfile(os.path.join(source_dir, 'processed_{:s}.txt'.format(datatype))):
                return True

        if check_phase1:
            phase1_dir = os.path.join(source_dir, 'phase1')
            if os.path.isdir(phase1_dir) and any(fil.endswith('.pickle') for fil in os.listdir(phase1_dir)):
                return True

        traj_dir = os.path.join(source_dir, 'trajectories')
        if os.path.isdir(traj_dir):
            for _, _, filenames in os.walk(traj_dir):
                if filenames:
                    return True

        return False



    def _isUploadWaiting(self, rem_name):
        """ Check whether a file uploaded earlier is still in the home folder of the node, so the parent has
            not taken it yet.

        Arguments:
            rem_name: [str] Name of the file on the parent.

        Return:
            [bool] False if the file is not there or is older than UPLOAD_WAIT_TIME, True otherwise.
        """

        # Connect again and check once more if the connection dropped
        for _ in range(2):
            try:
                if (self.sftp_client is None) and (not self.getSFTPConnection()):
                    continue

                return time.time() - self.sftp_client.stat(rem_name).st_mtime < UPLOAD_WAIT_TIME

            except Exception as e:
                if getattr(e, 'errno', None) == errno.ENOENT:
                    return False
                self.closeSFTPConnection()

        return True



    def _receiptBlockedByFailedTraj(self, local_full_name, local_name, failed_traj_dirs):
        """ Check whether a phase1 receipt corresponds to a trajectory whose upload failed.

        Arguments:
            local_full_name: [str] Path to the processed phase1 pickle on the child.
            local_name: [str] File name of the processed phase1 pickle.
            failed_traj_dirs: [set] Basenames of trajectory folders whose upload failed.

        Return:
            [bool] True if the receipt must be held back until the trajectory uploads.
        """

        if not failed_traj_dirs:
            return False

        base = stripDispatchedPhase1Name(local_name)
        if base.endswith('_trajectory.pickle'):
            longname = base[:-len('_trajectory.pickle')]
            if longname in failed_traj_dirs:
                return True

        try:
            proc_traj = loadPickle(*os.path.split(local_full_name))
            for attr in ('longname', 'pre_mc_longname'):
                val = getattr(proc_traj, attr, None)
                if val and (val in failed_traj_dirs):
                    return True
        except Exception:
            # If the pickle cannot be inspected while trajectory uploads failed, hold the receipt back
            return True

        return False



    def uploadToRemote(self, source_dir, db_dir=None, db_names=('trajectories',), verbose=False, \
        upload_phase1=None):
        """ Upload results, databases, and then receipts to the parent node. Uploading outputs before
            receipts ensures a failed results upload never releases claims or loses solved work.

        Arguments:
            source_dir: [str] Root folder containing the data, generally dh.output_dir.

        Keyword arguments:
            db_dir: [str] Folder containing the databases, generally dh.db_dir. source_dir is used if None,
                None by default.
            db_names: [tuple] Names of the databases to upload, none in the Monte Carlo phase.
                ('trajectories',) by default.
            verbose: [bool] Log each uploaded file. False by default.
            upload_phase1: [bool] Upload source_dir/phase1 outputs (mode-1 children only). Defaults to
                bool(db_names) when None so mode-2 children never upload their phase1 inputs back.

        Return:
            [bool] True if everything was uploaded, False otherwise, and None if there is no connection.
        """

        if db_dir is None:
            db_dir = source_dir

        if upload_phase1 is None:
            upload_phase1 = bool(db_names)

        if not self.initialised or not self.getSFTPConnection(verbose=verbose):
            return

        # Overall success flag, which any failed upload sets to False
        success_flag = True
        phase1_ok = True
        traj_ok = True
        db_success_flag = True
        failed_traj_dirs = set()

        self._ensureRemoteDirs()

        # Upload nothing if the parent does not accept the code of this child
        if self.version_rejected is not None:
            log.error(self.version_rejected)
            self.closeSFTPConnection()
            return False

        # 1) Upload phase1 outputs generated by a mode-1 child, never a mode-2 child's downloaded inputs
        if upload_phase1:
            phase1_dir = os.path.join(source_dir, 'phase1')
            if os.path.isdir(phase1_dir):
                i = 0
                fils = os.listdir(phase1_dir)
                for fil in [f for f in fils if f.endswith('.pickle')]:
                    local_ph1_name = os.path.join(phase1_dir, fil)
                    if os.path.isdir(local_ph1_name):
                        continue
                    rem_ph1_name = posixpath.join('files', 'phase1', fil)
                    if verbose:
                        log.info('uploading {} to {}'.format(local_ph1_name, rem_ph1_name))

                    # If the upload is successful, we can delete the local file
                    if self.putWithRetry(local_ph1_name, rem_ph1_name):
                        os.remove(local_ph1_name)
                        i += 1
                    else:
                        phase1_ok = False
                        success_flag = False

                if i > 0:
                    log.info('uploaded {} phase1 solutions'.format(i))
                if not phase1_ok:
                    log.info('some files didnt upload, will retry on next loop')

        # 2) Upload any solved trajectory folders, flattening the path and placing the marker last
        i = 0
        traj_dir = os.path.join(source_dir, 'trajectories')

        # Record the folders which cannot be read, as their results are neither uploaded nor receipted
        walk_errors = []

        def walkError(err):
            """ Record a folder which cannot be read, but not one removed after its upload. """

            if not isinstance(err, FileNotFoundError):
                walk_errors.append(err)

        # A trajectories folder which cannot be checked is not taken as empty
        traj_dir_ok = isDirChecked(traj_dir)
        if traj_dir_ok is None:
            walk_errors.append(OSError("unable to check {}".format(traj_dir)))

        if traj_dir_ok:
            for (dirpath, dirnames, filenames) in os.walk(traj_dir, onerror=walkError):
                if len(filenames) > 0:

                    # Flag to indicate whether this specific trajectory upload succeeded
                    traj_success_flag = True
                    traj_basename = os.path.basename(dirpath)
                    rem_path = posixpath.join('files', 'trajectories', traj_basename)

                    # A complete folder which the parent has not taken yet is not overwritten
                    if self._isUploadWaiting(posixpath.join(rem_path, UPLOAD_COMPLETE_MARKER)):
                        log.info('the parent has not taken {} yet, will retry on next loop'.format( \
                            traj_basename))
                        failed_traj_dirs.add(traj_basename)
                        traj_ok = False
                        success_flag = False
                        continue

                    if self.sftp_client is None:
                        self.getSFTPConnection(verbose=verbose)
                    try:
                        self.sftp_client.mkdir(rem_path)
                        self.sftp_client.chmod(rem_path, 0o777)
                    except Exception:
                        pass

                    # Remove the files of an earlier upload of the same folder, which can be of another
                    #   solution, with the completion marker first so the parent does not take the folder
                    try:
                        for rem_name in sorted(self.sftp_client.listdir(rem_path), \
                            key=lambda name: name != UPLOAD_COMPLETE_MARKER):
                            self.sftp_client.remove(posixpath.join(rem_path, rem_name))
                    except Exception:
                        pass

                    # Upload all files in the folder, setting the trajectory success flag to False if any
                    #   upload fails
                    for fil in filenames:

                        # The completion marker is uploaded last
                        if fil == UPLOAD_COMPLETE_MARKER:
                            continue

                        local_name = os.path.join(dirpath, fil)
                        rem_file = posixpath.join(rem_path, fil)

                        if verbose:
                            log.info('uploading {} to {}'.format(local_name, rem_file))

                        if self.putWithRetry(local_name, rem_file):
                            if 'pickle' in local_name:
                                i += 1
                        else:
                            traj_success_flag = False

                    # Mark the trajectory folder complete, so the parent does not take a partial upload
                    if traj_success_flag:
                        marker_name = os.path.join(dirpath, UPLOAD_COMPLETE_MARKER)
                        open(marker_name, 'w').close()
                        if not self.putWithRetry(marker_name, \
                            posixpath.join(rem_path, UPLOAD_COMPLETE_MARKER)):
                            traj_success_flag = False

                    # Remove the local files if this trajectory uploaded, otherwise hold its receipt back
                    if traj_success_flag:
                        shutil.rmtree(dirpath, ignore_errors=True)
                    else:
                        log.info('some files didnt upload, will retry on next loop')
                        failed_traj_dirs.add(traj_basename)
                        traj_ok = False
                        success_flag = False

            if i > 0:
                log.info('uploaded {} trajectories'.format(i))

        # Keep the folders which could not be read and hold back the receipts until they are uploaded
        if walk_errors:
            for err in walk_errors:
                log.warning('unable to read the trajectories, will retry on next loop: {}'.format(err))
            traj_ok = False
            success_flag = False

        # If all trajectories uploaded, remove the empty 'trajectories' folder tree
        if traj_dir_ok and traj_ok:
            shutil.rmtree(traj_dir, ignore_errors=True)

        # 3) Upload the databases with a random name for uniqueness on the server side
        uuid_str = str(uuid.uuid4())
        for fname in db_names:
            local_name = os.path.join(db_dir, '{}.db'.format(fname))

            if os.path.isfile(local_name):
                rem_file = posixpath.join('files', '{}-{}.db'.format(fname, uuid_str))

                if verbose:
                    log.info('uploading {} to {}'.format(local_name, rem_file))

                if not self.putWithRetry(local_name, rem_file):
                    db_success_flag = False

            # A missing database is not uploaded, so it must not be purged either
            else:
                log.warning("database {:s} not found, not uploaded".format(local_name))
                db_success_flag = False

        # Mark a failed database upload, so it is retried even when there is no new work
        pending_marker = os.path.join(db_dir, DB_UPLOAD_PENDING_MARKER)
        if db_success_flag:
            if os.path.isfile(pending_marker):
                os.remove(pending_marker)
        else:
            open(pending_marker, 'w').close()

        if db_success_flag:
            if db_names:
                log.info('uploaded databases')
        else:
            log.warning('unable to upload at least one of the databases, will retry in next loop')
            success_flag = False

        # 4) Upload receipts last, and only for items whose outputs and databases uploaded cleanly
        for datatype in ['candidates', 'phase1']:
            data_dir = os.path.join(source_dir, datatype)
            receipt_file = os.path.join(source_dir, 'processed_{:s}.txt'.format(datatype))
            if not (os.path.isdir(data_dir) and os.path.isfile(receipt_file)):
                continue

            with open(receipt_file, 'r') as f:
                fils = [ln.strip() for ln in f if ln.strip()]

            # Deduplicate while preserving order
            seen = set()
            unique_fils = []
            for name in fils:
                if name not in seen:
                    seen.add(name)
                    unique_fils.append(name)

            # Hold back candidate receipts if any phase1 output, trajectory, or database upload failed
            if (datatype == 'candidates') and (not (phase1_ok and traj_ok and db_success_flag)):
                log.info('holding back candidate receipts until outputs and databases upload cleanly')
                success_flag = False
                continue

            i = 0
            remaining_names = []
            for local_name in unique_fils:
                local_full_name = os.path.join(data_dir, 'processed', local_name)
                local_pending_name = os.path.join(data_dir, local_name)
                rem_name = posixpath.join('files', datatype, 'processed', local_name)

                # Keep receipts for inputs still waiting to be processed locally
                if not os.path.isfile(local_full_name):
                    if os.path.isfile(local_pending_name):
                        remaining_names.append(local_name)
                    continue

                # Hold back phase1 receipts whose solved trajectory folder failed to upload, and all of them
                #   if a trajectory folder could not be read
                if (datatype == 'phase1') and (walk_errors or self._receiptBlockedByFailedTraj( \
                    local_full_name, local_name, failed_traj_dirs)):
                    remaining_names.append(local_name)
                    success_flag = False
                    continue

                if not self.putWithRetry(local_full_name, rem_name):
                    remaining_names.append(local_name)
                    success_flag = False
                    continue

                # Remove the remote input from inprogress/ or the top-level queue folder
                removed_remote = False
                for rem_src in (posixpath.join('files', datatype, 'inprogress', local_name), \
                        posixpath.join('files', datatype, local_name)):
                    try:
                        if self.sftp_client is not None:
                            self.sftp_client.remove(rem_src)
                            removed_remote = True
                    except Exception:
                        pass
                if not removed_remote:
                    log.debug('remote input {} already removed on server'.format(local_name))

                if os.path.isfile(local_full_name):
                    try:
                        os.remove(local_full_name)
                    except Exception:
                        log.warning('unable to remove local {}, it will be processed again on the next ' \
                            'pass'.format(local_name))
                i += 1

            if i > 0:
                log.info('uploaded {} processed {}'.format(i, datatype))

            # Rewrite the receipt list with only pending or failed items
            if remaining_names:
                writeTextAtomic(receipt_file, '\n'.join(remaining_names) + '\n')
                log.info("{:d} processed {:s} remaining for next upload".format(len(remaining_names), \
                    datatype))
            else:
                os.remove(receipt_file)

        self._touchHeartbeatOpen()
        self.closeSFTPConnection()

        return success_flag



    def setStopFlag(self, verbose=False):
        """ Set the stop flag on the parent node, which tells the parent to stop assigning data to this
            child.

        Keyword arguments:
            verbose: [bool] Not used. False by default.
        """

        if not self.initialised or not self.getSFTPConnection():
            return
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix='wmpl_stop_')
            with os.fdopen(fd, 'w') as f:
                f.write('stop')
            self.sftp_client.put(tmp_path, posixpath.join('files', 'stop'))
        except Exception:
            log.warning('unable to set stop flag, parent will continue to assign data')
        finally:
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        time.sleep(2)
        self.closeSFTPConnection()
        log.info('set stop flag')
        return



    def clearStopFlag(self, verbose=False):
        """ Remove the stop flag from the parent node, so the parent assigns data to this child again.

        Keyword arguments:
            verbose: [bool] Not used. False by default.
        """

        if not self.initialised or not self.getSFTPConnection():
            return
        try:
            self.sftp_client.remove(posixpath.join('files', 'stop'))
            log.info('removed stop flag')
        except Exception:
            pass
        self.closeSFTPConnection()
        return
