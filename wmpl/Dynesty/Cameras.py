""" Camera files of the MetSim nested sampling, which set the zero-magnitude power, the frame rate and the use
    of the data of every station.
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np


# Data a station can be used for
CAMERA_DATA = ('lum', 'lag')

# Settings of a block in the camera file
CAMERA_KEYS = ('id', 'p_0m', 'fps', 'data')



def cameraFromBlock(block):
    """ Check the settings of one block of a camera file.

    Arguments:
        block: [dict] Text of every setting in the block, with the names in lower case.

    Return:
        camera: [dict] Settings of the stations:
            - ids: [list of str] Station names or parts of them.
            - P_0m: [float] Power of a zero-magnitude meteor (W), None if not given.
            - fps: [float] Frames per second, None if not given.
            - data: [tuple of str] Data the stations are used for, lum and lag.
    """

    ids = [name.strip() for name in block.get('id', "").split(',') if name.strip()]
    if not ids:
        raise ValueError("a block has no ID")

    camera = {'ids': ids, 'P_0m': None, 'fps': None}

    # Read the numbers
    for key, name in (('p_0m', 'P_0m'), ('fps', 'fps')):
        if key in block:
            try:
                value = float(block[key])
            except ValueError:
                value = np.nan

            if not (np.isfinite(value) and (value > 0)):
                raise ValueError("{:s} of {:s} is '{:s}' and not a positive number".format(name, \
                    ",".join(ids), block[key]))

            camera[name] = value

    # Read what the stations are used for
    names = [name.strip().lower() for name in block.get('data', ",".join(CAMERA_DATA)).split(',')]
    if (names != ['none']) and any([name not in CAMERA_DATA for name in names]):
        raise ValueError("data of {:s} is '{:s}', use lum, lag, lum,lag or none".format(",".join(ids), \
            block['data']))

    camera['data'] = tuple([name for name in CAMERA_DATA if name in names])

    return camera



def readCameraFile(file_path):
    """ Read a camera file, made of blocks of 'name = value' lines which start with the ID of the stations.

    Arguments:
        file_path: [str] Path to the .camera file.

    Return:
        cameras: [list of dict] Settings of every block, see cameraFromBlock().
    """

    blocks = []

    with open(file_path) as f:
        for line in f:

            # Skip the comments and the empty lines
            line = line.split('#')[0].strip()
            if not line:
                continue

            key, separator, value = line.partition('=')
            key = key.strip().lower()

            if (not separator) or (key not in CAMERA_KEYS):
                raise ValueError("{:s}: cannot read the line '{:s}', use ID, P_0m, fps or data " \
                    "= value".format(file_path, line))

            # Every ID starts a new block
            if key == 'id':
                blocks.append({})

            if not blocks:
                raise ValueError("{:s}: the line '{:s}' is before the first ID".format(file_path, line))

            if key in blocks[-1]:
                raise ValueError("{:s}: {:s} is given twice for {:s}".format(file_path, key, \
                    blocks[-1]['id']))

            blocks[-1][key] = value.strip()

    if not blocks:
        raise ValueError("{:s}: there are no cameras in the file".format(file_path))

    try:
        return [cameraFromBlock(block) for block in blocks]

    except ValueError as e:
        raise ValueError("{:s}: {}".format(file_path, e))



def matchCamera(station_id, cameras):
    """ Find the settings of a station.

    Arguments:
        station_id: [str] Name of the station.
        cameras: [list of dict] Settings from the camera file.

    Return:
        [dict] Settings of the block with the name of the station, or otherwise of the block with a part of
            the name. None if there is no such block.
    """

    station = str(station_id).upper()

    # Take the full name first, so that one station can be set apart from the others
    matches = [camera for camera in cameras if station in [name.upper() for name in camera['ids']]]
    if not matches:
        matches = [camera for camera in cameras if any([name.upper() in station for name in camera['ids']])]

    if len(matches) > 1:
        raise ValueError("Station {:s} matches several blocks in the camera file: {:s}. Give its full name " \
            "in one of them.".format(str(station_id), " and ".join([",".join(camera['ids']) \
            for camera in matches])))

    return matches[0] if matches else None



def findCameraFile(camera_file, folder, files):
    """ Find the camera file of an event.

    Arguments:
        camera_file: [str] Path given by the user, an empty string if there is none.
        folder: [str] Folder of the observations.
        files: [list of str] Names of the files in the folder.

    Return:
        [str] Path to the camera file, an empty string if there is none.
    """

    if camera_file:
        if not os.path.isfile(camera_file):
            raise ValueError("Camera file {:s} not found".format(camera_file))

        return camera_file

    camera_files = sorted([name for name in files if name.endswith('.camera')])

    if len(camera_files) > 1:
        raise ValueError("There are several camera files in {:s}: {:s}. Choose one with --camera.".format( \
            folder, ", ".join(camera_files)))

    return os.path.join(folder, camera_files[0]) if camera_files else ""



def medianFrameRate(time_data):
    """ Compute the frame rate from the times of the frames, which can have gaps.

    Arguments:
        time_data: [ndarray] Times of the frames (s).

    Return:
        [float] Frames per second, NaN if there are fewer than two different times.
    """

    time_diffs = np.diff(np.unique(time_data))

    return 1.0/np.median(time_diffs) if len(time_diffs) else np.nan
