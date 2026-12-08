""" Tests of the OS and file system functions. """

from __future__ import print_function, division, absolute_import

import os
import threading
import time

from wmpl.Utils.OSTools import lockFile, unlockFile, safeCopyOrMove, writeTextAtomic, fileNameTime



def testLockFileIsExclusive(tmp_path):
    """ A lock taken with lockFile cannot be taken again until it is released. """

    lock_path = os.path.join(str(tmp_path), '.test.lock')

    locked, lock_file = lockFile(lock_path)
    assert locked

    # A second open of the lock file does not get the lock
    locked_again, other_file = lockFile(lock_path)
    assert not locked_again
    assert other_file is None

    # The lock can be taken again once released
    unlockFile(lock_file)
    locked_again, other_file = lockFile(lock_path)
    assert locked_again
    unlockFile(other_file)



def testLockFileWaitsForTheLock(tmp_path):
    """ A lock taken with waiting is given as soon as the other holder releases it. """

    lock_path = os.path.join(str(tmp_path), '.test.lock')
    locked, lock_file = lockFile(lock_path)
    assert locked

    # Release the lock after a short time from another thread
    timer = threading.Timer(0.3, unlockFile, args=[lock_file])
    timer.start()

    t_start = time.time()
    locked_again, other_file = lockFile(lock_path, wait=True)
    timer.join()

    assert locked_again
    assert time.time() - t_start >= 0.2
    unlockFile(other_file)



def testSafeCopyLeavesNoPartialFile(tmp_path, monkeypatch):
    """ A failed copy leaves neither the target nor a temporary file in the target folder. """

    src_dir = os.path.join(str(tmp_path), 'src')
    targ_dir = os.path.join(str(tmp_path), 'targ')
    os.makedirs(src_dir)
    with open(os.path.join(src_dir, 'a.pickle'), 'wb') as f:
        f.write(b'data')

    # Fail after the temporary copy is written
    def _failReplace(src, dst):
        raise OSError('no space left on device')

    monkeypatch.setattr(os, 'replace', _failReplace)

    assert not safeCopyOrMove('a.pickle', src_dir, targ_dir, move=True)
    assert os.listdir(targ_dir) == []
    assert os.path.isfile(os.path.join(src_dir, 'a.pickle'))



def testWriteTextAtomicKeepsTheOldFileOnFailure(tmp_path, monkeypatch):
    """ An interrupted atomic write leaves the old content of the file in place. """

    file_path = os.path.join(str(tmp_path), 'receipts.txt')
    writeTextAtomic(file_path, 'a\nb\n')
    assert open(file_path).read() == 'a\nb\n'

    # Fail at the replacement of the file
    def _failReplace(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, 'replace', _failReplace)
    try:
        writeTextAtomic(file_path, 'c\n')
    except KeyboardInterrupt:
        pass

    assert open(file_path).read() == 'a\nb\n'



def testFileNameTime():
    """ The time at the start of a file name is read as UTC, and a name without a time gives None. """

    assert fileNameTime('20261202_085738.710_US_trajectory.pickle') == 1796201858.0
    assert fileNameTime('20261202_085738_123456_CA_HR_abc_c.pickle') == 1796201858.0
    assert fileNameTime('other_trajectory.pickle') is None
    assert fileNameTime('2026') is None
