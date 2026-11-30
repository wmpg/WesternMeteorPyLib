""" Tests of the joining of a meteor broken across two FF files in an FTPdetectinfo file: the times of the
    second part are taken from the reference time of its own FF file, which is not always exactly 256 frames
    after the first one.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_CAMSJoinBroken.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np

from wmpl.Formats.CAMS import loadFTPDetectInfo


# Names of two consecutive FF files, 10.247 s apart, 256 frames at 25 FPS would be 10.24 s
FF_NAME_1 = 'FF_XX0001_20261128_094847_057_0176640.fits'
FF_NAME_2 = 'FF_XX0001_20261128_094857_304_0176896.fits'

# Time between the reference times of the FF files (s)
FF_TIME_DIFF = 10.247

# Frame rate (FPS)
FPS = 25.0

# Frames of the meteor in each FF file
FRAMES_1 = np.arange(240.0, 256.0)
FRAMES_2 = np.arange(1.0, 9.0)



def writeFTPdetectinfo(file_path):
    """ Write an FTPdetectinfo file with one meteor broken across two FF files.

    Arguments:
        file_path: [str] Path of the file to write.
    """

    lines = ['Meteor Count = 000002'] + ['-----']*10

    # Move the meteor by a constant step in RA from frame to frame
    ra_step = 0.1
    frame_ref = FRAMES_1[0]
    for ff_name, frames, frame_offset in [(FF_NAME_1, FRAMES_1, 0.0), (FF_NAME_2, FRAMES_2, 256.0)]:

        lines.append('-------------------------------------------------------')
        lines.append(ff_name)
        lines.append('Recalibrated with RMS')
        lines.append('XX0001 0001 {:04d} {:07.2f} 000.0 000.0  00.0   2.3 0212.0 0035.5'.format(len(frames), FPS))

        for frame in frames:
            ra = 120.0 + ra_step*(frame + frame_offset - frame_ref)
            lines.append('{:09.4f} 0100.00 0100.00 {:.6f} +20.000000 100.000000 +40.000000 000000100 +03.00 '
                '000075 05.00 000000'.format(frame, ra))

    with open(file_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')



def testBrokenMeteorIsJoinedWithFFTimes(tmp_path):
    """ The two parts are joined, and the second part is timed from the reference time of its FF file. """

    file_path = os.path.join(str(tmp_path), 'FTPdetectinfo_XX0001_20261128_075029_169037.txt')
    writeFTPdetectinfo(file_path)

    stations = {'XX0001': [0.0, 0.0, 0.0]}

    # Without joining, the parts are two meteors
    assert len(loadFTPDetectInfo(file_path, stations, join_broken_meteors=False)) == 2

    meteor_list = loadFTPDetectInfo(file_path, stations, join_broken_meteors=True)
    assert len(meteor_list) == 1

    met = meteor_list[0]
    assert met.ff_name == FF_NAME_1 + ',' + FF_NAME_2
    assert len(met.time_data) == len(FRAMES_1) + len(FRAMES_2)

    # The second part is timed from the reference time of the second FF file
    expected_times = np.r_[FRAMES_1/FPS, FF_TIME_DIFF + FRAMES_2/FPS]
    assert np.allclose(met.time_data, expected_times, atol=1e-4)
