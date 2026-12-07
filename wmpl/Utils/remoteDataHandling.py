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

import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from configparser import ConfigParser

import paramiko

from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.OSTools import writeTextAtomic


log = logging.getLogger("wmpl_logger")

# Name of the empty file uploaded last into a trajectory folder, which marks that the upload is complete
UPLOAD_COMPLETE_MARKER = 'upload_complete'

# Name of the file in the database folder which marks that the last database upload failed
DB_UPLOAD_PENDING_MARKER = 'db_upload_pending'

# Name of the remote file updated by a child while active so live batches are not reclaimed early
HEARTBEAT_FILE = 'heartbeat'

# Sidecar file tracking configured child homes so removed nodes are still drained
KNOWN_NODES_FILE = 'known_remote_nodes.json'

# Delimiters used in unique remote dispatch file names
PHASE1_TID_TAG = '__tid_'
CAND_DISP_TAG = '__disp_'

# Default cap for unlimited (-1) remote child queues
MAX_REMOTE_CHILD_CAPACITY = 1000



def makeDispatchedPhase1Name(file_name, traj_id):
    """ Embed the trajectory ID into a phase1 pickle name for unique remote dispatch.

    Arguments:
        file_name: [str] Base phase1 pickle file name.
        traj_id: [str] Trajectory identifier.

    Return:
        [str] Dispatched file name containing the trajectory ID.
    """

    if (not traj_id) or (PHASE1_TID_TAG in file_name):
        return file_name

    safe_tid = re.sub(r'[^A-Za-z0-9_.-]', '_', str(traj_id))
    suffix = '_trajectory.pickle'
    if file_name.endswith(suffix):
        return '{}{}{}{}'.format(file_name[:-len(suffix)], PHASE1_TID_TAG, safe_tid, suffix)
    if file_name.endswith('.pickle'):
        return '{}{}{}.pickle'.format(file_name[:-7], PHASE1_TID_TAG, safe_tid)
    return '{}{}{}'.format(file_name, PHASE1_TID_TAG, safe_tid)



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
    suffix = '_trajectory.pickle'
    if after.endswith(suffix):
        return after[:-len(suffix)] or None
    if after.endswith('.pickle'):
        return after[:-7] or None
    return after or None



def stripDispatchedPhase1Name(file_name):
    """ Strip any embedded trajectory ID tag from a dispatched phase1 pickle file name.

    Arguments:
        file_name: [str] Dispatched or plain phase1 file name.

    Return:
        [str] Base phase1 file name without the trajectory ID tag.
    """

    base = os.path.basename(file_name)
    if '.pickle-' in base:
        base = base.split('.pickle-', 1)[0] + '.pickle'
    if PHASE1_TID_TAG not in base:
        return base

    prefix, after = base.split(PHASE1_TID_TAG, 1)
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
    if not os.path.isdir(files_dir):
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
        if os.path.isdir(sub_dir) and os.listdir(sub_dir):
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
        self.capacity = None

        self.host = None
        self.user = None
        self.key = None
        self.port = 22

        self.ssh_client = None
        self.sftp_client = None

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
            updated_known = {}
            for node, files_ok in configured_nodes:
                if files_ok:
                    updated_known[node.nodename] = {'dirpath': node.dirpath, 'mode': node.mode}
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
                if dirpath and _nodeHasPendingFiles(dirpath):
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

        for pth in ['files', 'files/candidates', 'files/candidates/inprogress', \
                'files/candidates/processed', 'files/phase1', 'files/phase1/inprogress', \
                'files/phase1/processed', 'files/trajectories']:
            try:
                self.sftp_client.mkdir(pth)
                self.sftp_client.chmod(pth, 0o777)
            except Exception:
                pass



    def _touchHeartbeatOpen(self):
        """ Write a fresh remote heartbeat file on the currently open SFTP session. """

        if not self.sftp_client:
            return False

        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix='wmpl_hb_')
            with os.fdopen(fd, 'w') as f:
                f.write('{:.0f}\n'.format(time.time()))
            return self.putWithRetry(tmp_path, 'files/{}'.format(HEARTBEAT_FILE))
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

                # Remove any existing file with the final name and rename the file to it, returning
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
            rem_dir = 'files/{}'.format(datatype)
            rem_inprog = 'files/{}/inprogress'.format(datatype)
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

                # Skip files already downloaded locally on an earlier pass
                if trajfile in already_local:
                    if trajfile not in receipt_set:
                        receipt_list.append(trajfile)
                        receipt_set.add(trajfile)
                    continue

                fullname = '{}/{}'.format(rem_dir, trajfile)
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
                    if self.sftp_client is not None:
                        try:
                            self.sftp_client.rename(fullname, '{}/{}'.format(rem_inprog, trajfile))
                        except Exception:
                            pass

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



    def uploadToRemote(self, source_dir, db_dir=None, db_names=('observations', 'trajectories'), \
        verbose=False, upload_phase1=None):
        """ Upload results, databases, and then receipts to the parent node. Uploading outputs before
            receipts ensures a failed results upload never releases claims or loses solved work.

        Arguments:
            source_dir: [str] Root folder containing the data, generally dh.output_dir.

        Keyword arguments:
            db_dir: [str] Folder containing the databases, generally dh.db_dir. source_dir is used if None,
                None by default.
            db_names: [tuple] Names of the databases to upload. The observations database is not used in
                the Monte Carlo phase. ('observations', 'trajectories') by default.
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
                    rem_ph1_name = 'files/phase1/{}'.format(fil)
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
        if os.path.isdir(traj_dir):
            for (dirpath, dirnames, filenames) in os.walk(traj_dir):
                if len(filenames) > 0:

                    # Flag to indicate whether this specific trajectory upload succeeded
                    traj_success_flag = True
                    traj_basename = os.path.basename(dirpath)
                    rem_path = 'files/trajectories/{}'.format(traj_basename)
                    if self.sftp_client is None:
                        self.getSFTPConnection(verbose=verbose)
                    try:
                        self.sftp_client.mkdir(rem_path)
                        self.sftp_client.chmod(rem_path, 0o777)
                    except Exception:
                        pass

                    # Remove the completion marker of an earlier upload of the same folder, so the parent does
                    #   not take the folder while it is being overwritten
                    try:
                        self.sftp_client.remove("{:s}/{:s}".format(rem_path, UPLOAD_COMPLETE_MARKER))
                    except Exception:
                        pass

                    # Upload all files in the folder, setting the trajectory success flag to False if any
                    #   upload fails
                    for fil in filenames:

                        # The completion marker is uploaded last
                        if fil == UPLOAD_COMPLETE_MARKER:
                            continue

                        local_name = os.path.join(dirpath, fil)
                        rem_file = '{}/{}'.format(rem_path, fil)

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
                        if not self.putWithRetry(marker_name, "{:s}/{:s}".format(rem_path, \
                            UPLOAD_COMPLETE_MARKER)):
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

            # If all trajectories uploaded, remove the empty 'trajectories' folder tree
            if traj_ok:
                shutil.rmtree(traj_dir, ignore_errors=True)

        # 3) Upload the databases with a random name for uniqueness on the server side
        uuid_str = str(uuid.uuid4())
        for fname in db_names:
            local_name = os.path.join(db_dir, '{}.db'.format(fname))

            if os.path.isfile(local_name):
                rem_file = 'files/{}-{}.db'.format(fname, uuid_str)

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
                rem_name = 'files/{}/processed/{}'.format(datatype, local_name)

                # Keep receipts for inputs still waiting to be processed locally
                if not os.path.isfile(local_full_name):
                    if os.path.isfile(local_pending_name):
                        remaining_names.append(local_name)
                    continue

                # Hold back phase1 receipts whose solved trajectory folder failed to upload
                if (datatype == 'phase1') and self._receiptBlockedByFailedTraj(local_full_name, \
                    local_name, failed_traj_dirs):
                    remaining_names.append(local_name)
                    success_flag = False
                    continue

                if not self.putWithRetry(local_full_name, rem_name):
                    remaining_names.append(local_name)
                    success_flag = False
                    continue

                # Remove the remote input from inprogress/ or the top-level queue folder
                removed_remote = False
                for rem_src in ('files/{}/inprogress/{}'.format(datatype, local_name), \
                        'files/{}/{}'.format(datatype, local_name)):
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
            self.sftp_client.put(tmp_path, 'files/stop')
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
            self.sftp_client.remove('files/stop')
            log.info('removed stop flag')
        except Exception:
            pass
        self.closeSFTPConnection()
        return
