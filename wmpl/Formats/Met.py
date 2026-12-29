""" Loading and handling Mirfit *.met files. """

from __future__ import print_function, absolute_import, division

import os
import re
import sys
from collections import OrderedDict

import numpy as np
import matplotlib.pyplot as plt

from wmpl.Formats.GenericFunctions import addSolverOptions
from wmpl.Formats.Plates import AffPlate, AstPlate, plateExactMap, plateScaleMap
from wmpl.Trajectory.Trajectory import Trajectory
from wmpl.Trajectory.GuralTrajectory import GuralTrajectory
from wmpl.Utils.Math import angleBetweenSphericalCoords
from wmpl.Utils.TrajConversions import unixTime2JD


# Smallest difference between the computed directions and the ones in the file (deg) at which the picks of a
#   george file are in the frame of the first mirfit builds (era A). It is above 1 deg in all of these files,
#   and below 0.01 deg in the later ones
GEORGE_ERA_A_OFFSET = 0.5

# Largest difference between the computed directions and the ones in the file (deg) which is not reported
DIRECTION_OFFSET_LIMIT = 1.0/60

# Largest distance of the recorded mirror positions from a straight line if they were only rounded (encoder
#   counts)
MIRROR_ROUNDING_LIMIT = 1.0

# Longest time from the recorded mirror positions to a pick (s), about one exposure
MIRROR_TIME_LIMIT = 0.01

# Image sizes of the narrow-field cameras (px)
IMAGE_SIZES = [(640, 480), (900, 900), (1024, 1024)]

# Largest difference between an image size and the one computed from the picks (px)
IMAGE_SIZE_TOLERANCE = 12


class Star(object):
    """ Container for info about stars in the vid. """

    def __init__(self, theta, phi, mag, name):

        self.theta = theta
        self.phi = phi
        self.mag = mag
        self.name = name


    def __repr__(self):

        ret_str = ""
        ret_str += self.name + " theta " + str(self.theta) + " phi " + str(self.phi) + " mag " + str(self.mag)

        return ret_str



class PickInfo(object):
    """ Container of information for individual picks. """

    def __init__(self, theta, phi):

        # Pick frame
        self.frame = 0

        # Fragment ID
        self.id = 0

        # Pick time
        self.unix_time = 0

        # Mirror coordinates of the image centre
        self.hx = 0
        self.hy = 0

        # Original picks centroids
        self.cx = 0
        self.cy = 0

        # Original picks sky coordinates
        self.theta = theta
        self.phi = phi

        # Log sum pixel
        self.lsp = 0

        # Magnitude



class MetStruct(object):
    

    def __init__(self, dir_path):
        """ Container for Met file info. 
        
        Arguments:
            dir_path: [str] Path to the directory which contains the .met file.
        """


        # Met file location
        self.dir_path = dir_path

        # Mirfit flag
        self.mirfit = False

        # Flag for the mirfit files from 2011 to 2014, which have the header word george
        self.george = False

        # Site geo coordinates
        self.sites_location = {}

        # Init pick dict where picks will be stored as a list
        self.picks = {}

        # Dictionary of lists of pick objects, with full pick info
        self.picks_objs = {}

        # Init mirror positions in time
        self.mirror_pos = {}

        # Init plates
        self.scale_plates = {}
        self.exact_plates = {}

        # Init geographical positions
        self.lat = {}
        self.lon = {}
        self.elev = {}

        # Init star positions
        self.stars = {}

        # Vid files
        self.vids = {}


    def pairFrame2MirPos(self):
        """ Pairs frames to their respective mirror positions. The mirror moves at a constant rate and the
            recorded positions are rounded to whole encoder counts, so a line is fitted to them, as in mirfit
            since 2016. The positions are interpolated if they are not on a line. Picks which are too far
            from the time span of the recorded positions are removed, as their mirror positions are not known.
        """

        # Do this for both sites
        for site in self.sites:

            # Extract time data and encoder positions, sorted by time
            mirror_pos = np.array(self.mirror_pos[site])
            mirror_pos = mirror_pos[np.argsort(mirror_pos[:, 0], kind='stable')]
            time_data = mirror_pos[:, 0] - mirror_pos[0, 0]
            encoder_data = mirror_pos[:, 1:3]

            # Fit a line to the positions on both axes
            line_fit = np.polyfit(time_data, encoder_data, 1)
            line_residuals = encoder_data - (np.outer(time_data, line_fit[0]) + line_fit[1])

            # Check if the positions are on the line, which can then be extended by a short time
            is_line = np.max(np.abs(line_residuals)) <= MIRROR_ROUNDING_LIMIT
            time_limit = MIRROR_TIME_LIMIT if is_line else 0

            if not is_line:
                print("WARNING! The mirror positions of site {:s} are not on a line, so they are " \
                    "interpolated!".format(site))

            # Go through all picks
            picks_inside = []
            for pick in self.picks[site]:

                # Get the time of the frame from the first mirror position
                frame_time = pick['ts'] - mirror_pos[0, 0] + pick['tu']/(10**6)

                # Skip the pick if it is too far from the recorded mirror positions
                if (frame_time < -time_limit) or (frame_time > time_data[-1] + time_limit):
                    print("WARNING! Site {:s}, frame {:d} is outside the time span of the mirror " \
                        "positions, skipping it!".format(site, int(pick['fr'])))
                    continue

                # Calculate mirror positions
                if is_line:
                    pick['hx'], pick['hy'] = line_fit[0]*frame_time + line_fit[1]
                else:
                    pick['hx'] = np.interp(frame_time, time_data, encoder_data[:, 0])
                    pick['hy'] = np.interp(frame_time, time_data, encoder_data[:, 1])

                picks_inside.append(pick)

            self.picks[site] = picks_inside



    def __repr__(self):

        ret_str = ""

        for site in self.sites:
            ret_str += 'Site '+str(site)+'\n'
            ret_str += 'Location: '+','.join(list(map(str, self.sites_location[site]))) + '\n'
            ret_str += 'PICKS: \n'
            ret_str += str(self.picks[site])
            ret_str += '\n'
            ret_str += 'SCALE: \n'
            ret_str += str(self.scale_plates[site])
            ret_str += '\n'
            ret_str += 'EXACT: \n'
            ret_str += str(self.exact_plates[site])
            ret_str += '\n'
            ret_str += 'Vid file:'+str(self.vids[site])+'\n'
            ret_str += '\n'
            ret_str += 'STARS:\n'

            for star in self.stars[site]:
                ret_str += str(star) + '\n'

            ret_str += '\n\n'


        return ret_str



def coordinatesSkyToImage(theta, phi, exact, scale, hx_centre, hy_centre):
    """ Converts a point from (theta, phi) to image coordinates. """

    # Calculate the pick location from (theta, phi) to mirror encoder coordinates
    hx, hy = plateExactMap(exact, theta, phi, reverse_map=True)

    # Calculate encoder offset from the centre
    hu = hx - hx_centre
    hv = hy - hy_centre

    # Get image offsets from encoder offsets
    nx, ny = plateScaleMap(scale, hu, hv, reverse_map=True)

    # Get image coordinates of the centroid
    mx = scale.wid/2.0 + nx
    my = scale.ht/2.0 - ny

    return mx, my


def coordinatesImageToSky(mx, my, exact, scale, hx_centre, hy_centre):
    """ Converts a point from image coordinates (mx, my) to (theta, phi). """

    # Get image coordinates of the centroid
    cx = mx - scale.wid/2.0
    cy = scale.ht/2.0 - my

    # Get image offsets from encoder offsets
    hu, hv = plateScaleMap(scale, cx, cy)

    # Calculate encoder offset from the centre
    hx = hx_centre + hu
    hy = hy_centre + hv

    # Calculate the pick location from (theta, phi) to mirror encoder coordinates
    theta, phi = plateExactMap(exact, hx, hy)

    return theta, phi




def imageSizeFromPicks(picks, exact, scale):
    """ Find the size of the image which mirfit used, from the image coordinates of the picks and the sky
        coordinates which mirfit computed from them.

    Arguments:
        picks: [list] Dictionaries with the picks of one site and their mirror positions.
        exact: [AstPlate object] Exact plate.
        scale: [AffPlate object] Scale plate.

    Return:
        [tuple] Width and height of the image (px). None if there are no sky coordinates, or if they do not
            agree with any of the known sizes.
    """

    sizes = []
    for pick in picks:

        # Skip picks without sky coordinates
        theta, phi = np.radians(pick.get('th', 0)), np.radians(pick.get('phi', 0))
        if (theta == 0) and (phi == 0):
            continue

        # Compute the position of the pick relative to the image centre
        hx, hy = plateExactMap(exact, theta, phi, reverse_map=True)
        nx, ny = plateScaleMap(scale, hx - pick['hx'], hy - pick['hy'], reverse_map=True)

        sizes.append([2*(pick['cx'] - nx), 2*(pick['cy'] + ny)])

    if sizes:
        for known_size in IMAGE_SIZES:
            if np.max(np.abs(np.median(sizes, axis=0) - known_size)) < IMAGE_SIZE_TOLERANCE:
                return known_size

    return None



def checkDirections(met, site, theta, phi, image_size):
    """ Compare the computed directions of the picks with the ones which mirfit wrote in the file, and report
        if they differ, or raise an error if the picks are in the frame of the first mirfit builds.

        The computed directions are not changed, as there are both files whose plates were replaced by better
        ones after the picks were made, and files with a wrong plate.

    Arguments:
        met: [MetStruct object] Loaded file.
        site: [str] Site code.
        theta: [ndarray] Computed zenith angles of the picks (radians).
        phi: [ndarray] Computed azimuths of the picks (radians).
        image_size: [tuple] Image size which mirfit used (px), None if it is not known.
    """

    # Get the directions in the file, which are zero if they were not computed
    file_theta = np.radians([pick.get('th', 0) for pick in met.picks[site]])
    file_phi = np.radians([pick.get('phi', 0) for pick in met.picks[site]])
    is_given = (file_theta != 0) | (file_phi != 0)
    if not np.any(is_given):
        return None

    offset = np.degrees(np.median(angleBetweenSphericalCoords(np.pi/2 - theta[is_given], phi[is_given], \
        np.pi/2 - file_theta[is_given], file_phi[is_given])))

    if met.george and (offset > GEORGE_ERA_A_OFFSET):
        raise ValueError("The .met file is an era A (george) mirfit file, which cannot be read! Its picks " \
            "are in a different frame, {:.1f} deg from the directions in the file.".format(offset))

    if offset > DIRECTION_OFFSET_LIMIT:
        print("WARNING! The directions of site {:s} are {:.2f} deg from the ones which mirfit computed, so " \
            "check the plates of this site!".format(site, offset))

        scale = met.scale_plates[site]
        if (image_size is not None) and (image_size != (scale.wid, scale.ht)):
            print("    The scale plate has an image size of {:.0f}x{:.0f}, and mirfit used " \
                "{:d}x{:d}.".format(scale.wid, scale.ht, image_size[0], image_size[1]))



def extractPicks(met, mirfit=False, photom_dict=None):
    """ Extracts picks from the list and convert them to pick objects. """

    # Go though all sites
    for site in list(met.sites):

        # If there are no picks for this site, skip it and remove from the list of sites
        if not met.picks[site]:
            met.sites.remove(site)
            continue

        # Extract mirfit picks into mirfit objects
        if mirfit: 

            # Find the image size, which can be missing in plates from before 2015, when it was the first one
            scale = met.scale_plates[site]
            image_size = imageSizeFromPicks(met.picks[site], met.exact_plates[site], scale)
            if 0 in (scale.wid, scale.ht):
                scale.wid, scale.ht = image_size or IMAGE_SIZES[0]

            # Extract frames
            frames = np.array([pick['fr'] for pick in met.picks[site]]).astype(int)

            # Fragment ID
            id_data = np.array([pick['id'] for pick in met.picks[site]]).astype(int)

            # Extract original centroids
            cx_data = np.array([pick['cx'] for pick in met.picks[site]]).astype(np.float64)
            cy_data = np.array([pick['cy'] for pick in met.picks[site]]).astype(np.float64)

            # Extract UNIX time
            ts_data = np.array([pick['ts'] for pick in met.picks[site]]).astype(np.float64)
            tu_data = np.array([pick['tu'] for pick in met.picks[site]]).astype(np.float64)
            time_data = ts_data + tu_data/1000000

            # Extract log sum pixel
            lsp_data = np.array([pick['lsp'] for pick in met.picks[site]]).astype(np.float64)


            # Extract mirror positions on each frame
            hx_data = np.array([pick['hx'] for pick in met.picks[site]]).astype(np.float64)
            hy_data = np.array([pick['hy'] for pick in met.picks[site]]).astype(np.float64)

            # Init theta, phi arrays
            theta = np.zeros_like(cx_data)
            phi = np.zeros_like(cx_data)

            # Calculate (theta, phi) from image coordinates
            for i in range(len(cx_data)):
                theta[i], phi[i] = coordinatesImageToSky(cx_data[i], cy_data[i], met.exact_plates[site], 
                    met.scale_plates[site], hx_data[i], hy_data[i])

            # Compare the directions with the ones in the file
            checkDirections(met, site, theta, phi, image_size)

            # Init a list of picks for this site
            met.picks_objs[site] = []

            # Generate a list of pick object
            for fr, frag_id, cx, cy, hx, hy, theta_pick, phi_pick, unix_time, lsp in zip(frames, id_data, \
                cx_data, cy_data, hx_data, hy_data, theta, phi, time_data, lsp_data):
                
                # Init a new pick
                pick = PickInfo(theta_pick, phi_pick)

                # Set the pick frame
                pick.frame = int(fr)

                # Set pick UNIX time
                pick.unix_time = unix_time

                # Set fragment ID
                pick.id = frag_id

                # Set original pick centroids
                pick.cx = cx
                pick.cy = cy

                # Set mirror position of frame centre
                pick.hx = hx
                pick.hy = hy

                # Log sum pixel
                pick.lsp = lsp

                # Check if the photometric offset is given so the magnitude can be computed
                pick.mag = None
                if photom_dict is not None:
                    if site in photom_dict:

                        # An lsp of 0, nan or inf is written for a pick with no photometry
                        if np.isfinite(pick.lsp) and (pick.lsp != 0):
                            pick.mag = pick.lsp + photom_dict[site]
                        else:
                            pick.mag = np.nan

                # Add the pick to the list of all picks
                met.picks_objs[site].append(pick)


        # Extract METAL picks to pick objects
        else:

            # Extract frames
            frames = np.array([pick['fr'] for pick in met.picks[site]]).astype(int)

            # Extract original centroids
            cx_data = np.array([pick['cx'] for pick in met.picks[site]]).astype(np.float64)
            cy_data = np.array([pick['cy'] for pick in met.picks[site]]).astype(np.float64)

            # Extract UNIX time
            ts_data = np.array([pick['ts'] for pick in met.picks[site]]).astype(np.float64)
            tu_data = np.array([pick['tu'] for pick in met.picks[site]]).astype(np.float64)
            time_data = ts_data + tu_data/1000000

            # Azimuthal coordinates
            theta = np.radians(np.array([pick['th'] for pick in met.picks[site]]).astype(np.float64))
            phi = np.radians(np.array([pick['phi'] for pick in met.picks[site]]).astype(np.float64))

            # Apparent magnitudes
            mag_data = np.array([pick['mag'] for pick in met.picks[site]]).astype(np.float64)


            # Init a list of picks for this site
            met.picks_objs[site] = []

            # Generate a list of pick object
            for fr, cx, cy, theta_pick, phi_pick, mag, unix_time in zip(frames, cx_data, cy_data, theta, phi, 
                mag_data, time_data):
                
                # Init a new pick
                pick = PickInfo(theta_pick, phi_pick)

                # Set the pick frame
                pick.frame = int(fr)

                # Set pick UNIX time
                pick.unix_time = unix_time

                # Set original pick centroids
                pick.cx = cx
                pick.cy = cy

                # Magnitude
                pick.mag = mag

                # Add the pick to the list of all picks
                met.picks_objs[site].append(pick)


    return met



def isGeorgeEraALine(line):
    """ Check if a line of a george mirfit file is in the era A format, which has METAL-style meteor marks
        and milig lines without a space before the semicolon.

    Arguments:
        line: [str] Line of the .met file.

    Return:
        [bool] True if the line is in the era A format.
    """

    return (line.lstrip().startswith('mark ;') and (' rx ' in line)) or line.startswith('milig;')



def parseMetalLine(metal_line):
    """
    Parses a log string with a specific key-value format into a dictionary.

    Args:
        metal_line (str): The input string to be parsed.

    Returns:
        dict: A dictionary containing the parsed key-value pairs.
    """

    # Initialize an empty dictionary to store the results.
    data = OrderedDict()
    
    # Regular expression to find all key-value pairs in the string.
    # It looks for a word (the key) followed by a value.
    # The value can be either a single-quoted string or any non-space, non-quote sequence.
    # The pattern is: (\w+) grabs the key, and the non-capturing group (?:...|...) handles the two types of values.
    # '([^']*)' captures content within single quotes.
    # ([^\s']+) captures a value without quotes.
    pattern = r"(\w+)\s+(?:'([^']*)'|([^\s']+))"

    # Find all matches in the log string. re.findall returns a list of tuples.
    # Each tuple contains the key, the captured quoted string (or an empty string),
    # and the captured unquoted value (or an empty string).
    matches = re.findall(pattern, metal_line)

    # Iterate through the found matches.
    for key, quoted_value, unquoted_value in matches:

        # Determine which value was captured.
        value = quoted_value if quoted_value else unquoted_value

        # Try to convert the value to a numerical type (int or float).
        # If conversion fails, keep the value as a string.
        try:
            # First, try to convert to an integer.
            data[key] = int(value)
        except (ValueError, TypeError):
            try:
                # If int conversion fails, try to convert to a float.
                data[key] = float(value)
            except (ValueError, TypeError):

                # If both fail, the value is a string.
                data[key] = value
                
    return data


def loadMet(dir_path, file_name, photom_dict=None):
    """ Loads a *.met file. 
    
    Arguments:
        dir_path: [str] Path to the directory containing the *.met file
        file_name: [str] Name of the *.met file

    Keyword arguments:
        photom_dict: [dict] Dictionary where keys are site codes and values are photometric offsets. Used for
            computing narrow-field photometry.

    Return:
        met: [MetStruct object]
    """


    # Init an empty Met structure
    met = MetStruct(dir_path)

    with open(os.path.join(dir_path, file_name)) as f:

        sites = []

        
        f.seek(0)
            

        # Find all participating sites that are in the .met file
        mirfit = False
        for i, line in enumerate(f):

            # Refuse the oldest george files, which have METAL-style picks
            if met.george and isGeorgeEraALine(line):
                raise ValueError("The .met file is an era A (george) mirfit file, which cannot be read! " \
                    "Line {:d}: {:s}".format(i + 1, line.strip()))

            # The first line determines if it's a METAL or mirfit .met file
            if i == 0:
                if line.startswith('mirfit'):
                    mirfit = True
                    met.mirfit = True

                # Mirfit builds from 2011 to 2014 used the header word george
                if line.startswith('george'):
                    met.george = True
                    mirfit = True
                    met.mirfit = True

                # Mirfit and METAL store site numbers differently
                if mirfit:
                    site_prefix = "video ;"
                else:
                    site_prefix = "plate ;"


            # Find the lines which will contain the site ID
            if site_prefix in line:

                # Extract the site ID
                line_split = line.strip(site_prefix).split()
                site_id = line_split[1]

                # If there is no plate for this site, skip it
                if 'NULL' in line_split[2]:
                    continue


                # Add the site ID to the list of sites
                sites.append(site_id)

                # Extract site geographical coordinates is METAL file was given
                if not mirfit:

                    # Extract the METAL line into a dictionary
                    line_data = parseMetalLine(line)

                    # Extract site geographical coordinates
                    met.lat[site_id] = float(line_data['lat'])
                    met.lon[site_id] = float(line_data['lon'])
                    met.elev[site_id] = float(line_data['elv'])


        met.sites = sites


        # Go through the sites
        for site in met.sites:

            # Reset file pointer to the beginning
            f.seek(0)

            # Init list of data for individual sites
            met.picks[site] = []
            met.scale_plates[site] = []
            met.exact_plates[site] = []
            met.mirror_pos[site] = []
            met.stars[site] = []


            # Exact plate prefix
            exact_prefix = "exact ; site " + str(site) + " type 'AST'"

            # Scale plate prefix
            scale_prefix = "scale ; site " + str(site) + " type 'AFF'"

            # Video file prefix, ending with a space so that site 1 does not match site 12
            vid_prefix = "video ; site " + str(site) + " "
            vid_prefix_nosite = "video ; site "

            # Mirror positions prefix
            mirror_pos_prefix = "point ;"
            mirror_pos_read = False


            # Star entry prefix
            star_prefix = "mark ; site " + str(site) + " type starpick"

            # Prefixes for meteor picks and star picks (METAL and Mirfit have different styles of .met files)
            if mirfit:

                # Mirfit-style .met file

                # Line must start with this prefix to be taken as a meteor pick
                pick_prefix = "mark ; site " + str(site) + " type meteor "

            else:

                # METAL-style .met file
                pick_prefix = "mark ; tag "


            # Load meteor picks and plates from each site
            for line in f:

                # If loading a METAL-style file, every line needs to be checked it if has the proper site
                if (not mirfit) and (not ('site ' + str(site) in line)):
                    continue


                # Check if scale plate
                if scale_prefix in line:

                    # Extract scale plate data
                    scale_data = line.replace(scale_prefix, '').split()[1::2]
                    scale_data = list(map(float, scale_data[:-1]))

                    # Init a new scale plate
                    scale = AffPlate()

                    # Assign loaded values to the scale plate object
                    scale.sx, scale.sy, scale.phi, scale.tx, scale.ty, scale.wid, scale.ht = scale_data[:7]
                    scale.site = site

                    # Init the conversion matrix
                    scale.initM()

                    met.scale_plates[site] = scale


                # Check if exact plate
                if exact_prefix in line:

                    # Extract exact plate data
                    exact_data = line.replace(exact_prefix, '').split()[1::2]

                    # Extract the header
                    exact_header = list(map(float, exact_data[3:12]))

                    # Unpack fit parameters
                    exact_fit = list(map(lambda x: list(map(float, x.split(':'))), exact_data[12:]))

                    # Init a new exact plate
                    exact = AstPlate()

                    # Assign loaded exact plate values to the exact plate object
                    exact.lat, exact.lon, exact.elev, exact.ts, exact.tu, exact.th0, exact.phi0, exact.wid, \
                        exact.ht = exact_header
                    exact.a, exact.da, exact.b, exact.db, exact.c, exact.dc, exact.d, exact.dd = exact_fit
                    exact.site = site

                    # Init the conversion matrix
                    exact.initM()
                    
                    met.exact_plates[site] = exact

                    # Init geographical coordinates for the given site
                    met.lon[exact.site] = exact.lon
                    met.lat[exact.site] = exact.lat
                    met.elev[exact.site] = exact.elev


                # Check if star entry
                if (star_prefix in line) and mirfit:

                    # Extract star data
                    star_data = line.replace(star_prefix, '').split()[1::2]

                    # Init new star object
                    cur_star = Star(np.radians(float(star_data[0])), np.radians(float(star_data[1])), 
                        float(star_data[2]), star_data[7].replace("'", ""))

                    # Add star to the star list
                    met.stars[site].append(cur_star)

                
                # Check if meteor position pick
                if pick_prefix in line:

                    if mirfit:

                        # Mirfit-style pick

                        # Extract pick data
                        pick_data = parseMetalLine(line.replace(pick_prefix, ''))

                        # Skip picks rejected by the user
                        if pick_data.get('reject', 0):
                            continue

                        met.picks[site].append(pick_data)

                    else:

                        # METAL-style pick
                        if 'type meteor' in line:
                            met.picks[site].append(parseMetalLine(line.replace("mark ;", '')))


                # Check if vid file name
                if vid_prefix in line:

                    # Extract vid file data
                    video_data = line.split(';')[1].split()
                    
                    video_dict = {}
                    for i in range(len(video_data)//2):
                        key = video_data[2*i]
                        value = video_data[2*i + 1]

                        video_dict[key] = value

                    # Extract vid file name
                    met.vids[site] = video_dict["site"].replace("'", "")

                    # Extract site location
                    met.sites_location[site] = [float(video_dict["lat"]), float(video_dict["lon"]), \
                        float(video_dict["elv"])]

                    # Allow reading mirror positions
                    mirror_pos_read = True


                # Check if mirror position entry
                if mirror_pos_read and (mirror_pos_prefix in line):

                    # Extract mirror position data
                    mpos_data = line.replace(mirror_pos_prefix, '').split()[1::2]
                    mpos_data = list(map(float, mpos_data))

                    # Store mirror position
                    met.mirror_pos[site].append(mpos_data)


                # Break if another site is reached
                if mirror_pos_read and (vid_prefix_nosite in line) and not (vid_prefix in line):
                    mirror_pos_read = False
                    break


    if mirfit:
        
        # Pair frames to mirror positions
        met.pairFrame2MirPos()



    # Extract picks into pick objects
    met = extractPicks(met, mirfit=mirfit, photom_dict=photom_dict)

    # Remove sites with no picks
    for site in list(met.sites):
        if not site in met.picks_objs:
            print()
            print("WARNING! No picks found for site {:s}, removing it from the list of sites!".format(site))
            print()
            met.sites.remove(site)

    return met

          



def solveTrajectoryMet(met, solver='original', velmodel=3, **kwargs):
        """ Runs the trajectory solver on points of the given type. 

        Keyword arguments:
            solver: [str] Trajectory solver to use:
                - 'original' (default) - "in-house" trajectory solver implemented in Python
                - 'gural' - Pete Gural's PSO solver
            velmodel: [int] Velocity propagation model for the Gural solver
                0 = constant   v(t) = vinf
                1 = linear     v(t) = vinf - |acc1| * t
                2 = quadratic  v(t) = vinf - |acc1| * t + acc2 * t^2
                3 = exponent   v(t) = vinf - |acc1| * |acc2| * exp( |acc2| * t ) (default)
        """


        # Check that there are at least two stations present
        if len(met.sites) < 2:
            print('ERROR! The .met file does not contain multistation data!')

            return False



        time_data = {}
        theta_data = {}
        phi_data = {}
        mag_data = {}

        # Go through all sites
        for site in met.sites:

            time_picks = []
            theta_picks = []
            phi_picks = []
            mag_picks = []

            # Go through all picks
            for pick in met.picks_objs[site]:

                # Add the pick to the picks list
                theta_picks.append(pick.theta)
                phi_picks.append(pick.phi)

                # Add the time of the pick to a list
                time_picks.append(pick.unix_time)

                # Add magnitude
                mag_picks.append(pick.mag)


            # Add the picks to the list of picks of both sites
            time_data[site] = np.array(time_picks).ravel()
            theta_data[site] = np.array(theta_picks).ravel()
            phi_data[site] = np.array(phi_picks).ravel()
            mag_data[site] = np.array(mag_picks).ravel()


        # Take the earliest time of all sites as the reference time
        ref_unix_time = min([time_data[key][0] for key in time_data.keys()])

        # Normalize all times with respect to the reference times
        for site in met.sites:
            time_data[site] = time_data[site] - ref_unix_time


        # Convert the reference Unix time to Julian date
        ts = int(ref_unix_time)
        tu = (ref_unix_time - ts)*1e6
        ref_JD = unixTime2JD(ts, tu)


        if solver == 'original':

            # Init the new trajectory solver object
            traj = Trajectory(ref_JD, output_dir=met.dir_path, **kwargs)

        elif solver == 'gural':

            # Select extra keyword arguments that are present only for the gural solver
            gural_keys = ['max_toffset', 'nummonte', 'meastype', 'verbose', 'show_plots']
            gural_kwargs = {key: kwargs[key] for key in gural_keys if key in kwargs}

            # Init the new Gural trajectory solver object
            traj = GuralTrajectory(len(met.sites), ref_JD, velmodel, verbose=1, output_dir=met.dir_path, 
                **gural_kwargs)


        # Infill trajectories from each site
        for site in met.sites:

            theta_picks = theta_data[site]
            phi_picks = phi_data[site]
            time_picks = time_data[site]
            mag_picks = mag_data[site]

            # Don't pass the magnitudes if none of them are known
            if not np.any(np.isfinite(np.array(mag_picks, dtype=np.float64))):
                mag_picks = None

            lat = met.lat[site]
            lon = met.lon[site]
            elev = met.elev[site]


            # MC solver
            if solver == 'original':

                traj.infillTrajectory(phi_picks, theta_picks, time_picks, lat, lon, elev, \
                    station_id=str(site), magnitudes=mag_picks)
            
            # Gural solver
            else:
                traj.infillTrajectory(phi_picks, theta_picks, time_picks, lat, lon, elev)


        print('Filling done!')


        # # Dump measurements to a file
        # traj.dumpMeasurements(self.met.dir_path.split(os.sep)[-1] + '_dump.txt')


        # Solve the trajectory
        traj = traj.run()

        return traj




if __name__ == "__main__":


    import argparse

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Run the trajectory solver on the given METAL or mirfit .met file.")

    arg_parser.add_argument('met_path', nargs=1, metavar='MET_PATH', type=str, \
        help='Full path to the .met file.')

    # Add option to compute CAMO narrowfield photometry
    arg_parser.add_argument('-n', '--photom', metavar='PHOTOM_OFFSETS', \
        help="Photometric offsets used to compute narrowfield photometry from LSP values in the met file. Format should be e.g. 1=16.8,2=15.9, where the 1 is Tavis and 16.8 is the photometric zero point.", type=str)

    # Add other solver options
    arg_parser = addSolverOptions(arg_parser)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    ### Parse command line arguments ###

    met_path = os.path.abspath(cml_args.met_path[0])

    dir_path = os.path.dirname(met_path)

    # Check if the given directory is OK
    if not os.path.isfile(met_path):
        print('No such file:', met_path)
        sys.exit()



    max_toffset = None
    if cml_args.maxtoffset:
        max_toffset = cml_args.maxtoffset[0]

    velpart = None
    if cml_args.velpart is not None:
        velpart = cml_args.velpart

    vinitht = None
    if cml_args.vinitht:
        vinitht = cml_args.vinitht[0]

    # Parse photometric offsets
    photom_dict = {}
    if cml_args.photom:
        for entry in cml_args.photom.split(","):
            site, photom_offset = entry.split('=')
            photom_dict[site] = float(photom_offset)


    ### ###


    # Load the met file
    met = loadMet(*os.path.split(met_path), photom_dict=photom_dict)


    # Run trajectory solver on the loaded .met file
    solveTrajectoryMet(met, solver=cml_args.solver, max_toffset=max_toffset, \
            monte_carlo=(not cml_args.disablemc), mc_runs=cml_args.mcruns, \
            geometric_uncert=cml_args.uncertgeom, gravity_correction=(not cml_args.disablegravity), 
            air_rotation=(not cml_args.disableairrot), \
            drag_fit_timing=(not cml_args.disabledragfit), \
            pre_atm_correction=(not cml_args.disablepreatm), \
            los_fit=cml_args.losfit, \
            plot_all_spatial_residuals=cml_args.plotallspatial, plot_file_type=cml_args.imgformat, \
            show_plots=(not cml_args.hideplots), v_init_part=velpart, v_init_ht=vinitht, \
            show_jacchia=cml_args.jacchia, 
            estimate_timing_vel=(False if cml_args.notimefit is None else cml_args.notimefit), \
            fixed_times=cml_args.fixedtimes, mc_noise_std=cml_args.mcstd)


    # print(met.scale_plates.items())

    # print(met.scale_plates['1'].M)
    # print(met.exact_plates['1'].M)

    # ### TEST PLATES
    # from Formats.Plates import plateExactMap, plateScaleMap
    
    # # Test scale plate
    # hu, hv = plateScaleMap(met.scale_plates['1'], 100, 100)

    # # Reverse map
    # print(plateScaleMap(met.scale_plates['1'], hu, hv, reverse_map=True))
    # print(hu, hv)

    # # Test exact plate
    # hx, hy = plateExactMap(met.exact_plates['2'], 31997, 22290)

    # print(plateExactMap(met.exact_plates['2'], hx, hy, reverse_map=True))

    # ############ TEST IMAGE

    # site = '2'

    # #hx_centre = 34852
    # hx_centre = 34847.8046875
    # #hy_centre = 34052
    # hy_centre = 34057.7265625

    # # mx = 10
    # # my = 10

    # # # Get image coordinates of the centroid
    # # cx = mx - 320
    # # cy = 240 - my

    # # # Get image offsets from encoder offsets
    # # hu, hv = plateScaleMap(met.scale_plates[site], cx, cy)

    # # # Calculate encoder offset from the centre
    # # hx = hx_centre + hu
    # # hy = hy_centre + hv

    # # # Calculate the pick location from (theta, phi) to mirror encoder coordinates
    # # theta, phi = plateExactMap(met.exact_plates[site], hx, hy)

    # # print 'pick theta, phi:', map(np.degrees, (theta, phi))


    # # # Image coord test
    # # th_test, phi_test = plateExactMap(met.exact_plates[site], hx_centre, hy_centre)
    # # print 'Centre theta, phi:', map(np.degrees, (th_test, phi_test))


    # ############ TEST IMAGE 2

    # theta = np.radians(43.948964)
    # phi = np.radians(90.955409)

    # # Calculate the pick location from (theta, phi) to mirror encoder coordinates
    # hx, hy = plateExactMap(met.exact_plates[site], theta, phi, reverse_map=True)

    # # Calculate encoder offset from the centre
    # hu = hx - hx_centre
    # hv = hy - hy_centre

    # # Get image offsets from encoder offsets
    # nx, ny = plateScaleMap(met.scale_plates[site], hu, hv, reverse_map=True)

    # # Get image coordinates of the centroid
    # mx = 320 + nx
    # my = 240 - ny

    # print('mx, my:', mx, my)