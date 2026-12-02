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

import glob
import logging
import os
import platform
import shutil
import time
import uuid
from configparser import ConfigParser

import paramiko


log = logging.getLogger("wmpl_logger")

# Name of the empty file uploaded last into a trajectory folder, which marks that the upload is complete
UPLOAD_COMPLETE_MARKER = 'upload_complete'

# Name of the file in the database folder which marks that the last database upload failed
DB_UPLOAD_PENDING_MARKER = 'db_upload_pending'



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
        if not os.path.isfile(cfg_file):
            log.warning('unable to find {}, not enabling remote processing'.format(cfg_file))
            return

        self.nodenames = None
        self.nodes = None
        self.capacity = None

        self.host = None
        self.user = None
        self.key = None

        self.ssh_client = None
        self.sftp_client = None

        cfg = ConfigParser()
        cfg.read(cfg_file)
        if not cfg.has_option('mode', 'mode'):
            log.warning('remote cfg: [mode] section/key missing, not enabling remote processing')
            self.mode = 'none'
            return
        self.mode = cfg['mode']['mode'].lower()
        self.mode = 'parent' if self.mode == 'master' else self.mode
        if self.mode not in ['master', 'child', 'parent']:
            log.warning('remote cfg: mode must be parent or child, not enabling remote processing')
            return
        if self.mode == 'master' or self.mode == 'parent':
            if 'children' not in cfg.sections():
                log.warning('remote cfg: children section missing, not enabling remote processing')
                return

            # Create a list of available nodes, disabling any that are malformed in the config file
            self.nodenames = [k for k in cfg['children'].keys()]
            self.nodes = [k.split(',') for k in cfg['children'].values()]
            self.nodes = [RemoteNode(nn, x[0], x[1], x[2]) for nn, x in zip(self.nodenames, \
                self.nodes) if len(x) == 3]
            for i in range(0, len(self.nodes)):
                # Make sure the node's files are accessible
                sts = False
                try:
                    sts = os.path.isdir(os.path.join(self.nodes[i].dirpath, 'files'))
                except Exception:
                    # The node is inaccessible, consider it unusable
                    self.nodes[i].capacity = 0
                if not sts:
                    self.nodes[i].capacity = 0

            self.nodes.append(RemoteNode('localhost', None, -1, -1))
            self.nodes = [n for n in self.nodes if n.capacity != 0 and n.mode != 0]
            activenodes = [n.nodename for n in self.nodes]
            log.info(' using nodes {}'.format(activenodes))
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

        self.initialised = True
        return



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
        pkey = None
        for pkey_class in (paramiko.RSAKey, paramiko.ECDSAKey, paramiko.Ed25519Key):
            try:
                pkey = pkey_class.from_private_key_file(self.key)
                break
            except Exception as e:
                pass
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
            self.sftp_client.close()
            self.sftp_client = None
        if self.ssh_client:
            self.ssh_client.close()
            self.ssh_client = None
        return

    ########################################################
    # Functions used by the client nodes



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
            time.sleep(1)
        log.warning('upload of {} failed after 10 retries, will be re-attempted on the next loop'.format( \
            local_name))
        log.warning('reason: {}'.format(errmsg))
        return False



    def getWithRetry(self, rem_name, local_name):
        """ Retrieve a file from the parent node, retrying up to ten times. The remote file is not removed,
            that is done when the solution data are uploaded, so a crashed child can be restarted without
            loss of data.

        Arguments:
            rem_name: [str] Name of the remote file to retrieve.
            local_name: [str] Local path to save the file to.

        Return:
            [bool] True if the download succeeded, False otherwise.
        """

        errmsg = ""
        for i in range(10):
            try:
                self.sftp_client.get(rem_name, local_name)
                return True
            except Exception as e:
                errmsg = e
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
            [bool] False if there is no connection or no data available, True otherwise.
        """

        if not self.initialised or not self.getSFTPConnection(verbose=verbose):
            return False

        for pth in ['files', 'files/candidates', 'files/phase1', 'files/trajectories', \
            'files/candidates/processed', 'files/phase1/processed']:
            try:
                self.sftp_client.mkdir(pth)
                self.sftp_client.chmod(pth, 0o777)
            except Exception:
                pass

        try:
            download_list = []
            rem_dir = 'files/{}'.format(datatype)
            files = self.sftp_client.listdir(rem_dir)
            files = [f for f in files if '.pickle' in f]
            if len(files) == 0:
                log.info('no data available at this time')
                self.closeSFTPConnection()
                return False

            local_dir = os.path.join(output_dir, datatype)
            if not os.path.isdir(local_dir):
                os.makedirs(local_dir, exist_ok=True)
            num_received = 0
            for trajfile in files:
                fullname = '{}/{}'.format(rem_dir, trajfile)
                localname = os.path.join(local_dir, trajfile)
                if verbose:
                    log.info('downloading {} to {}'.format(fullname, localname))

                if self.getWithRetry(fullname, localname):
                    num_received += 1
                    download_list.append(trajfile)

            if num_received > 0:
                open(os.path.join(output_dir, 'processed_{}.txt'.format(datatype)), \
                    'w').write('\n'.join(download_list))
        except Exception as e:
            log.warning('Problem with download')
            log.info(e)

        self.closeSFTPConnection()
        return True



    def pendingUpload(self, source_dir, db_dir=None):
        """ Check whether there is any output waiting to be uploaded to the parent node, i.e. processed
            candidates or phase1 inputs, phase1 solutions, trajectories, or databases whose last upload
            failed.

        Arguments:
            source_dir: [str] Root folder containing the data, generally dh.output_dir.

        Keyword arguments:
            db_dir: [str] Folder containing the databases, generally dh.db_dir. source_dir is used if None,
                None by default.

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

        phase1_dir = os.path.join(source_dir, 'phase1')
        if os.path.isdir(phase1_dir) and any('.pickle' in fil for fil in os.listdir(phase1_dir)):
            return True

        traj_dir = os.path.join(source_dir, 'trajectories')
        if os.path.isdir(traj_dir):
            for _, _, filenames in os.walk(traj_dir):
                if filenames:
                    return True

        return False



    def uploadToRemote(self, source_dir, db_dir=None, db_names=('observations', 'trajectories'), \
        verbose=False):
        """ Upload the trajectory pickles and reports to the parent node for integration into the solved
            dataset, together with the processed candidates and phase1 inputs, the phase1 solutions and the
            databases.

        Arguments:
            source_dir: [str] Root folder containing the data, generally dh.output_dir.

        Keyword arguments:
            db_dir: [str] Folder containing the databases, generally dh.db_dir. source_dir is used if None,
                None by default.
            db_names: [tuple] Names of the databases to upload. The observations database is not used in
                the Monte Carlo phase. ('observations', 'trajectories') by default.
            verbose: [bool] Log each uploaded file. False by default.

        Return:
            [bool] True if everything was uploaded, False otherwise, and None if there is no connection.
        """

        if db_dir is None:
            db_dir = source_dir

        if not self.initialised or not self.getSFTPConnection(verbose=verbose):
            return

        # Overall success flag, which any failed upload sets to False
        success_flag = True

        for pth in ['files', 'files/candidates', 'files/phase1', 'files/trajectories', \
            'files/candidates/processed', 'files/phase1/processed']:
            try:
                self.sftp_client.mkdir(pth)
                self.sftp_client.chmod(pth, 0o777)
            except Exception:
                pass

        # Push the processed data to the remote 'processed' folder, and remove them from the local and
        #   remote source folders
        for datatype in ['candidates', 'phase1']:
            data_dir = os.path.join(source_dir, datatype)
            if os.path.isdir(data_dir):
                i = 0
                if not os.path.isfile(os.path.join(source_dir, 'processed_{}.txt'.format(datatype))):
                    continue
                fils = open(os.path.join(source_dir, 'processed_{}.txt'.format(datatype)), 'r').readlines()
                failed_names = []
                for local_name in fils:
                    local_name = local_name.strip()
                    if not local_name:
                        continue
                    local_full_name = os.path.join(data_dir, 'processed', local_name)
                    rem_name = 'files/{}/processed/{}'.format(datatype, local_name)

                    # Keep the receipts which did not upload, to retry them on the next pass, and skip the
                    #   receipts whose processed file is gone as they were already acknowledged
                    if not os.path.isfile(local_full_name):
                        continue
                    if not self.putWithRetry(local_full_name, rem_name):
                        failed_names.append(local_name)
                        success_flag = False
                        continue

                    try:
                        self.sftp_client.remove('files/{}/{}'.format(datatype, local_name))
                    except Exception:
                        log.warning('unable to remove {} from server, it will be processed again on the ' \
                            'next pass'.format(local_name))
                    if os.path.isfile(local_full_name):
                        try:
                            os.remove(local_full_name)
                        except Exception:
                            log.warning('unable to remove local {}, it will be processed again on the next ' \
                                'pass'.format(local_name))
                    i += 1
                if i > 0:
                    log.info('uploaded {} processed {}'.format(i, datatype))

                # Rewrite the receipt list with the failed uploads only
                receipt_file = os.path.join(source_dir, 'processed_{:s}.txt'.format(datatype))
                if failed_names:
                    with open(receipt_file, 'w') as f:
                        f.write('\n'.join(failed_names) + '\n')
                    log.info("{:d} processed {:s} did not upload, will retry on next loop".format( \
                        len(failed_names), datatype))
                else:
                    os.remove(receipt_file)

        # Upload the data generated by the local phase1 processing from the phase1 dir, and then remove
        #   the local copies
        phase1_dir = os.path.join(source_dir, 'phase1')
        if os.path.isdir(phase1_dir):
            i = 0
            fils = os.listdir(phase1_dir)
            for fil in [f for f in fils if '.pickle' in f]:
                local_ph1_name = os.path.join(phase1_dir, fil)
                if os.path.isdir(local_ph1_name):
                    continue
                rem_ph1_name = 'files/phase1/{}'.format(fil)
                if verbose:
                    log.info('uploading {} to {}'.format(local_name, rem_ph1_name))

                # If the upload is successful, we can delete the local file
                if self.putWithRetry(local_ph1_name, rem_ph1_name):
                    os.remove(local_ph1_name)
                    i += 1
                else:
                    success_flag = False

            if i > 0:
                log.info('uploaded {} phase1 solutions'.format(i))
            if not success_flag:
                log.info('some files didnt upload, will retry on next loop')

        # Upload any data in the 'trajectories' folder, flattening it to make it simpler to handle
        i = 0

        traj_dir = os.path.join(source_dir, 'trajectories')
        if os.path.isdir(traj_dir):
            for (dirpath, dirnames, filenames) in os.walk(traj_dir):
                if len(filenames) > 0:

                    # Flag to indicate whether this specific trajectory upload succeeded
                    traj_success_flag = True

                    rem_path = 'files/trajectories/{}'.format(os.path.basename(dirpath))
                    try:
                        self.sftp_client.mkdir(rem_path)
                        self.sftp_client.chmod(rem_path, 0o777)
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

                    # Remove the local files if this trajectory uploaded, otherwise set the overall status
                    #   to False
                    if traj_success_flag:
                        shutil.rmtree(dirpath, ignore_errors=True)
                    else:
                        log.info('some files didnt upload, will retry on next loop')
                        success_flag = traj_success_flag


            if i > 0:
                log.info('uploaded {} trajectories'.format(i))

            # If everything uploaded, remove the entire 'trajectories' folder
            if success_flag:
                shutil.rmtree(traj_dir, ignore_errors=True)

        # Upload the databases with a random name for uniqueness on the server side, marking the status
        #   False if any upload fails
        uuid_str = str(uuid.uuid4())

        db_success_flag = True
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
            success_flag = db_success_flag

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
        try:
            readyfile = os.path.join(os.getenv('TMP', default='/tmp'), 'stop')
            open(readyfile, 'w').write('stop')
            self.sftp_client.put(readyfile, 'files/stop')
        except Exception:
            log.warning('unable to set stop flag, parent will continue to assign data')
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
