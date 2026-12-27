""" Associate the given meteor trajectory to a meteor shower. """


from __future__ import print_function, division, absolute_import


import os
import sys

# Preserve Python 2 compatibility for the encoding option in the "open" function
from io import open

import numpy as np


from wmpl.Config import config
from wmpl.Utils.Math import angleBetweenSphericalCoords
from wmpl.Utils.Pickling import loadPickle


# Number of radiants which are compared to the shower table at once
MATCH_CHUNK_SIZE = 500



class MeteorShower(object):
    def __init__(self, la_sun, L_g, B_g, v_g, IAU_no, dispersion=None, iau_code=None):
        """ Container for meteor shower parameters. 
        
        Arguments:
            la_sun: [float] Solar longitude of the shower radiant (radians).
            L_g: [float] Galactic longitude of the shower radiant (radians).
            B_g: [float] Galactic latitude of the shower radiant (radians).
            v_g: [float] Geocentric velocity of the shower radiant (m/s).
            IAU_no: [int] IAU number of the shower.

        Keyword arguments:
            dispersion: [float] Dispersion of the shower radiant (radians). None by default.
            iau_code: [str] IAU code of the shower. None by default.
                If None, it will be read from the IAU shower table.
        
        """

        self.la_sun = la_sun
        self.L_g = L_g
        self.B_g = B_g
        self.v_g = v_g
        self.dispersion = dispersion
        self.IAU_no = IAU_no


        # Use the IAU code if given, otherwise read it from the IAU shower table (some new showers are not 
        # in the table)
        if iau_code is not None:
            
            self.IAU_code = iau_code
            self.IAU_name = iau_code

        else:

            # Find the shower code and name in the IAU table
            try:
                IAU_Shower_line = iau_shower_list[iau_shower_list[:, 1].astype(int) == self.IAU_no][0]
                self.IAU_code = IAU_Shower_line[3]
                self.IAU_name = IAU_Shower_line[4]

            except IndexError:
                
                # Find the shower number and code in the GMN table
                gmn_table_index = np.where(gmn_shower_list[:, 5].astype(int) == self.IAU_no)[0]
                if len(gmn_table_index) > 0:
                    self.IAU_code = gmn_iau_codes[gmn_table_index[0]]
                    self.IAU_name = gmn_iau_codes[gmn_table_index[0]]
                



    def __repr__(self):

        out_str  = "Shower: {:d} {:s} {:s}\n".format(self.IAU_no, self.IAU_code, self.IAU_name)
        out_str += "    Sol       = {:10.6f} deg\n".format(np.degrees(self.la_sun))
        out_str += "    L_g       = {:10.6f} deg\n".format(np.degrees(self.L_g))
        out_str += "    L_g - Sol = {:10.6f} deg\n".format(np.degrees(self.L_g - self.la_sun)%360)
        out_str += "    B_g       = {:10.6f} deg\n".format(np.degrees(self.B_g))
        out_str += "    V_g       = {:10.3f} km/s\n".format(self.v_g/1000)


        return out_str


# def loadJenniskensShowers(dir_path, file_name):
#     """ Load the showers from the Jenniskens et al. (2018) table and init MeteorShower objects. """


#     jenniskens_shower_list = []

#     with open(os.path.join(dir_path, file_name), encoding='cp1252') as f:

#         data_start = 0
#         for line in f:

#             # Find the beginning of the data table
#             if "====================================" in line:
#                 data_start += 1
#                 continue


#             # Skip all non-data lines
#             if data_start < 2:
#                 continue


#             line = line.replace('\n', '').replace('\r', '')

#             # Skip empty lines
#             if not line:
#                 continue


#             # Stop if the final line was reached
#             if "[FINAL]" in line:
#                 break

#             # Unpack the shower data
#             l0, L_l0, B_g, v_g, IAU_no = line.split()

#             # Convert values to radians and m/s
#             jenniskens_shower_list.append([np.radians(float(l0)), np.radians(float(L_l0)), 
#                 np.radians(float(B_g)), 1000*float(v_g), int(IAU_no)])



#     return np.array(jenniskens_shower_list)



# # Load the Jenniskens table on startup
# if os.path.isfile(config.jenniskens_shower_table_npy):

#     # Load the npy file (faster) if available
#     jenniskens_shower_list = np.load(config.jenniskens_shower_table_npy)
# else:

#     # If not, load the text file and store the npy for faster loading later
#     jenniskens_shower_list = loadJenniskensShowers(*os.path.split(config.jenniskens_shower_table_file))
#     np.save(config.jenniskens_shower_table_npy, jenniskens_shower_list)


def loadGMNShowerTable(dir_path, file_name):
    """ Load the showers from the GMN table and init MeteorShower objects. 
    
    Arguments:
        dir_path: [str] Path to the directory containing the GMN table.
        file_name: [str] Name of the GMN table file.

    Return:
        [list] List of shower activity measurements and radiant positions (in radians and m/s).
    """

    gmn_shower_list = []

    with open(os.path.join(dir_path, file_name), encoding='cp1252') as f:
        for line in f:

            # Skip the header (lines starting with #)
            if line.startswith('#'):
                continue

            line = line.strip()

            line = line.replace('\n', '').replace('\r', '')

            # Skip empty lines
            if not line:
                continue

            # Unpack the shower data
            la_sun, L_g, B_g, v_g, dispersion, IAU_no, IAU_code = line.split()

            # Convert values to radians and m/s
            gmn_shower_list.append([
                np.radians(float(la_sun)), 
                np.radians(float(L_g)),
                np.radians(float(B_g)), 
                1000*float(v_g), 
                np.radians(float(dispersion)), 
                int(IAU_no),
                IAU_code.strip()
                ]
            )

    # Sort by the solar longitude
    gmn_shower_list = sorted(gmn_shower_list, key=lambda x: x[0])

    return np.array(gmn_shower_list)


# Load the GMN table on startup
if os.path.isfile(config.gmn_shower_table_npy):
    
    # Load the npy file (faster) if available
    gmn_shower_list = np.load(config.gmn_shower_table_npy)

else:

    # If not, load the text file and store the npy for faster loading later
    gmn_shower_list = loadGMNShowerTable(*os.path.split(config.gmn_shower_table_file))
    np.save(config.gmn_shower_table_npy, gmn_shower_list)


# Extract the numeric part and the string part of the shower list (last column is the IAU code)
if gmn_shower_list.shape[1] == 7:
    gmn_iau_codes = gmn_shower_list[:, -1]
    gmn_shower_list = gmn_shower_list[:, :-1].astype(float)

else:
    gmn_iau_codes = None
    gmn_shower_list = gmn_shower_list.astype(float)


# Load the IAU table
if os.path.isfile(config.iau_shower_table_npy):

    # Load the npy file (faster) if available
    iau_shower_list = np.load(config.iau_shower_table_npy)

else:

    # If not, load the text file and store the npy file for faster loading later
    iau_shower_list = np.loadtxt(config.iau_shower_table_file, delimiter="|", usecols=range(20), dtype=str)
    np.save(config.iau_shower_table_npy, iau_shower_list)



def matchShowers(la_sun, L_g, B_g, v_g, sol_window=1.0, max_radius=None, max_veldif_percent=10.0, \
    disp_factor=1.0):
    """ Find the best matching line of the GMN shower list for every given radiant.

    Arguments:
        la_sun: [float or ndarray] Solar longitudes (radians).
        L_g: [float or ndarray] Geocentric ecliptic longitudes (NOT Sun-centered) (radians).
        B_g: [float or ndarray] Geocentric ecliptic latitudes (radians).
        v_g: [float or ndarray] Geocentric velocities (m/s).

    Keyword arguments:
        sol_window: [float] Solar longitude window of association (deg).
        max_radius: [float] Maximum angular separation from reference radiant (deg). None by default,
            which will use the measured dispersion of the shower from the table.
        max_veldif_percent: [float] Maximum velocity difference in percent.
        disp_factor: [float] Factor by which to multiply the dispersion of the shower. 1.0 by default.
            If max_radius is given, this factor will be ignored.

    Return:
        [ndarray] Index of the line in gmn_shower_list for every radiant, -1 for sporadics.
    """

    la_sun, L_g, B_g, v_g = [np.atleast_1d(np.asarray(values, dtype=np.float64)) \
        for values in (la_sun, L_g, B_g, v_g)]

    best_lines = np.full(len(la_sun), -1)

    # Get the maximum radius for each line of the table
    if max_radius is None:
        radii = np.array(gmn_shower_list[:, 4])
        if disp_factor is not None:
            radii *= disp_factor
    else:
        radii = np.full(len(gmn_shower_list), np.radians(max_radius))

    # Go through the radiants in bins of solar longitude, so only the lines around the bin are compared
    finite = np.isfinite(la_sun) & np.isfinite(L_g) & np.isfinite(B_g) & np.isfinite(v_g)
    sol_bins = np.full(len(la_sun), -1)
    sol_bins[finite] = np.floor(np.degrees(la_sun[finite])%360)
    bin_order = np.argsort(sol_bins, kind='stable')

    for sol_bin in np.unique(sol_bins[finite]):

        # Find all lines in the solar longitude window of the bin
        bin_diffs = np.abs((np.degrees(gmn_shower_list[:, 0]) - (sol_bin + 0.5) + 180)%360 - 180)
        line_indices = np.where(bin_diffs <= sol_window + 0.51)[0]
        if not len(line_indices):
            continue

        lines = gmn_shower_list[line_indices]
        line_radii = radii[line_indices]

        beg, end = np.searchsorted(sol_bins, [sol_bin, sol_bin + 1], sorter=bin_order)
        for chunk_beg in range(beg, end, MATCH_CHUNK_SIZE):

            # Take the radiants as columns, so they are compared to all lines
            chunk = bin_order[chunk_beg:min(chunk_beg + MATCH_CHUNK_SIZE, end)]
            sol, lon, lat, vel = [values[chunk][:, np.newaxis] for values in (la_sun, L_g, B_g, v_g)]

            sol_diffs = np.abs((lines[:, 0] - sol + np.pi)%(2*np.pi) - np.pi)
            radiant_distances = angleBetweenSphericalCoords(lines[:, 2], lines[:, 1], lat, \
                (lon - sol)%(2*np.pi))
            velocity_diff_percents = np.abs(100*(lines[:, 3] - vel)/lines[:, 3])

            matches = (sol_diffs <= np.radians(sol_window)) & (radiant_distances <= line_radii) \
                & (velocity_diff_percents <= max_veldif_percent)

            # Compute the closeness as a sum of normalized closeness by every individual parameter
            closeness = sol_diffs/np.radians(sol_window) + radiant_distances/line_radii \
                + velocity_diff_percents/max_veldif_percent
            closeness[~matches] = np.inf

            # Choose the best matching line
            chunk_best = line_indices[np.argmin(closeness, axis=1)]
            best_lines[chunk] = np.where(np.any(matches, axis=1), chunk_best, -1)


    return best_lines



def associateShower(la_sun, L_g, B_g, v_g, sol_window=1.0, max_radius=None, \
    max_veldif_percent=10.0, disp_factor=1.0):
    """ Given a shower radiant in Sun-centered ecliptic coordinates, associate it to a meteor shower
        using the showers listed in the GMN shower list.

    Arguments:
        la_sun: [float] Solar longitude (radians).
        L_g: [float] Geocentric ecliptic longitude (NOT Sun-centered) (radians).
        B_g: [float] Geocentric ecliptic latitude (radians).
        v_g: [float] Geocentric velocity (m/s).

    Keyword arguments:
        sol_window: [float] Solar longitude window of association (deg).
        max_radius: [float] Maximum angular separation from reference radiant (deg). None by default, 
            which will use the measured dispersion of the shower from the table.
        max_veldif_percent: [float] Maximum velocity difference in percent.
        disp_factor: [float] Factor by which to multiply the dispersion of the shower. 1.0 by default.
            If max_radius is given, this factor will be ignored.

    Return:
        [MeteorShower instance] MeteorShower instance for the closest match, or None for sporadics.
    """

    # Find the best matching line of the table
    best_line = matchShowers(la_sun, L_g, B_g, v_g, sol_window=sol_window, max_radius=max_radius, \
        max_veldif_percent=max_veldif_percent, disp_factor=disp_factor)[0]

    # Check if any associations were found
    if best_line < 0:
        return None

    # Init a shower object
    l0, L_l0, B_g, v_g, dispersion, IAU_no = gmn_shower_list[best_line]

    # If the IAU number is >9000, it means that the shower is a recent addition and it's not in the IAU table
    # In this case, pass the IAU code directly to the MeteorShower object
    iau_code = None
    if (gmn_iau_codes is not None) and (int(IAU_no) >= 9000):
        iau_code = gmn_iau_codes[best_line]


    shower_obj = MeteorShower(
        l0, (L_l0 + l0)%(2*np.pi), B_g, v_g, int(round(IAU_no)), 
        dispersion=dispersion, iau_code=iau_code
        )


    return shower_obj




def associateShowerTraj(traj, sol_window=1.0, max_radius=None, \
    max_veldif_percent=10.0, disp_factor=1.0):
    """ Given a Trajectory object, associate it to a meteor shower using the GMN shower list.

    Arguments:
        traj: [Trajectory object] A trajectory object.

    Keyword arguments:
        sol_window: [float] Solar longitude window of association (deg).
        max_radius: [float] Maximum angular separation from reference radiant (deg). If None, the
            measured dispersion of the shower from the table will be used.
        max_veldif_percent: [float] Maximum velocity difference in percent.
        disp_factor: [float] Factor by which to multiply the dispersion of the shower. 1.0 by default.
            If max_radius is given, this factor will be ignored.

    Return:
        [MeteorShower instance] MeteorShower instance for the closest match, or None for sporadics.
    """

    if traj.orbit.ra_g is not None:
        return associateShower(traj.orbit.la_sun, traj.orbit.L_g, traj.orbit.B_g, traj.orbit.v_g, \
            sol_window=sol_window, max_radius=max_radius, max_veldif_percent=max_veldif_percent, \
            disp_factor=disp_factor)

    else:
        return None




if __name__ == "__main__":

    import argparse


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="""Associate the given trajectory object to a meteor shower.""",
        formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('traj_path', type=str, help="Path to a trajectory pickle file.")

    arg_parser.add_argument('-s', '--solwindow', metavar='SOL_WINDOW', \
        help="Solar longitude window (deg) for association. Note that the shower table has an entry for the same shower across several solar longitudes, which covers the activity period.", \
        type=float, default=1.0)

    arg_parser.add_argument('-r', '--radius', metavar='RADIUS', \
        help="Maximum distance from reference radiant for association (deg).", \
        type=float, default=None)

    arg_parser.add_argument('-v', '--velperc', metavar='VEL_PERC', \
        help="Maximum difference in geocentric velocity (in percent) from the reference radiant.", \
        type=float, default=10.0)


    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ##################################


    # Load the given trajectory object
    if os.path.isfile(cml_args.traj_path):

        # Load the trajectory object
        traj = loadPickle(*os.path.split(cml_args.traj_path))

        # Perform shower association
        shower_obj = associateShowerTraj(traj, sol_window=cml_args.solwindow, max_radius=cml_args.radius, \
            max_veldif_percent=cml_args.velperc)

        # Print meteor orbital parameters
        print("Meteor orbital parameters:")
        print("    Sol       = {:10.6f} deg".format(np.degrees(traj.orbit.la_sun)))
        print("    L_g       = {:10.6f} deg".format(np.degrees(traj.orbit.L_g)))
        print("    L_g - Sol = {:10.6f} deg".format(np.degrees(traj.orbit.L_g - traj.orbit.la_sun)%360))
        print("    B_g       = {:10.6f} deg".format(np.degrees(traj.orbit.B_g)))
        print("    V_g       = {:10.3f} km/s".format(traj.orbit.v_g/1000))
        print()


        if shower_obj is None:
            print("Sporadic")
        
        else:
            print("Shower parameters:")
            print(shower_obj)


    else:
        print("The file {:s} does not exist!".format(cml_args.traj_path))



    ##########################################################################################################
    sys.exit()

    ### Test shower association ###

    import time


    # Draconid meteor
    la_sun = np.radians(195.402007)
    L_g = np.radians(247.41825)
    B_g = np.radians(78.95281)
    v_g = 1000*19.83965


    t1 = time.time()
    print(associateShower(la_sun, L_g, B_g, v_g))
    print("Time for association:", time.time() - t1)