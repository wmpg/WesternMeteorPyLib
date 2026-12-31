""" Configuration for running the library. It is loaded by several modules to read in the default settings.
"""


from __future__ import print_function, division, absolute_import

import os
import sys


if sys.version_info.major < 3:
    import urllib as urllibrary

else:
    import urllib.request as urllibrary

import time

from wmpl.Utils.OSTools import writeFileAtomic




# Leap seconds from USNO, used if there is no usable file and the download does not work
DEFAULT_LEAP_SECONDS = """ 1961 JAN  1 =JD 2437300.5  TAI-UTC=   1.4228180 S + (MJD - 37300.) X 0.001296 S
         1961 AUG  1 =JD 2437512.5  TAI-UTC=   1.3728180 S + (MJD - 37300.) X 0.001296 S
         1962 JAN  1 =JD 2437665.5  TAI-UTC=   1.8458580 S + (MJD - 37665.) X 0.0011232S
         1963 NOV  1 =JD 2438334.5  TAI-UTC=   1.9458580 S + (MJD - 37665.) X 0.0011232S
         1964 JAN  1 =JD 2438395.5  TAI-UTC=   3.2401300 S + (MJD - 38761.) X 0.001296 S
         1964 APR  1 =JD 2438486.5  TAI-UTC=   3.3401300 S + (MJD - 38761.) X 0.001296 S
         1964 SEP  1 =JD 2438639.5  TAI-UTC=   3.4401300 S + (MJD - 38761.) X 0.001296 S
         1965 JAN  1 =JD 2438761.5  TAI-UTC=   3.5401300 S + (MJD - 38761.) X 0.001296 S
         1965 MAR  1 =JD 2438820.5  TAI-UTC=   3.6401300 S + (MJD - 38761.) X 0.001296 S
         1965 JUL  1 =JD 2438942.5  TAI-UTC=   3.7401300 S + (MJD - 38761.) X 0.001296 S
         1965 SEP  1 =JD 2439004.5  TAI-UTC=   3.8401300 S + (MJD - 38761.) X 0.001296 S
         1966 JAN  1 =JD 2439126.5  TAI-UTC=   4.3131700 S + (MJD - 39126.) X 0.002592 S
         1968 FEB  1 =JD 2439887.5  TAI-UTC=   4.2131700 S + (MJD - 39126.) X 0.002592 S
         1972 JAN  1 =JD 2441317.5  TAI-UTC=  10.0       S + (MJD - 41317.) X 0.0      S
         1972 JUL  1 =JD 2441499.5  TAI-UTC=  11.0       S + (MJD - 41317.) X 0.0      S
         1973 JAN  1 =JD 2441683.5  TAI-UTC=  12.0       S + (MJD - 41317.) X 0.0      S
         1974 JAN  1 =JD 2442048.5  TAI-UTC=  13.0       S + (MJD - 41317.) X 0.0      S
         1975 JAN  1 =JD 2442413.5  TAI-UTC=  14.0       S + (MJD - 41317.) X 0.0      S
         1976 JAN  1 =JD 2442778.5  TAI-UTC=  15.0       S + (MJD - 41317.) X 0.0      S
         1977 JAN  1 =JD 2443144.5  TAI-UTC=  16.0       S + (MJD - 41317.) X 0.0      S
         1978 JAN  1 =JD 2443509.5  TAI-UTC=  17.0       S + (MJD - 41317.) X 0.0      S
         1979 JAN  1 =JD 2443874.5  TAI-UTC=  18.0       S + (MJD - 41317.) X 0.0      S
         1980 JAN  1 =JD 2444239.5  TAI-UTC=  19.0       S + (MJD - 41317.) X 0.0      S
         1981 JUL  1 =JD 2444786.5  TAI-UTC=  20.0       S + (MJD - 41317.) X 0.0      S
         1982 JUL  1 =JD 2445151.5  TAI-UTC=  21.0       S + (MJD - 41317.) X 0.0      S
         1983 JUL  1 =JD 2445516.5  TAI-UTC=  22.0       S + (MJD - 41317.) X 0.0      S
         1985 JUL  1 =JD 2446247.5  TAI-UTC=  23.0       S + (MJD - 41317.) X 0.0      S
         1988 JAN  1 =JD 2447161.5  TAI-UTC=  24.0       S + (MJD - 41317.) X 0.0      S
         1990 JAN  1 =JD 2447892.5  TAI-UTC=  25.0       S + (MJD - 41317.) X 0.0      S
         1991 JAN  1 =JD 2448257.5  TAI-UTC=  26.0       S + (MJD - 41317.) X 0.0      S
         1992 JUL  1 =JD 2448804.5  TAI-UTC=  27.0       S + (MJD - 41317.) X 0.0      S
         1993 JUL  1 =JD 2449169.5  TAI-UTC=  28.0       S + (MJD - 41317.) X 0.0      S
         1994 JUL  1 =JD 2449534.5  TAI-UTC=  29.0       S + (MJD - 41317.) X 0.0      S
         1996 JAN  1 =JD 2450083.5  TAI-UTC=  30.0       S + (MJD - 41317.) X 0.0      S
         1997 JUL  1 =JD 2450630.5  TAI-UTC=  31.0       S + (MJD - 41317.) X 0.0      S
         1999 JAN  1 =JD 2451179.5  TAI-UTC=  32.0       S + (MJD - 41317.) X 0.0      S
         2006 JAN  1 =JD 2453736.5  TAI-UTC=  33.0       S + (MJD - 41317.) X 0.0      S
         2009 JAN  1 =JD 2454832.5  TAI-UTC=  34.0       S + (MJD - 41317.) X 0.0      S
         2012 JUL  1 =JD 2456109.5  TAI-UTC=  35.0       S + (MJD - 41317.) X 0.0      S
         2015 JUL  1 =JD 2457204.5  TAI-UTC=  36.0       S + (MJD - 41317.) X 0.0      S
         2017 JAN  1 =JD 2457754.5  TAI-UTC=  37.0       S + (MJD - 41317.) X 0.0      S"""



def parseLeapSeconds(leap_string):
    """ Read the leap seconds from the text of the USNO table.

    Arguments:
        leap_string: [str] Contents of the file tai-utc.dat.

    Return:
        [list] A list of [jd, leap_seconds] pairs: the Julian date from which the value applies, and TAI - UTC
            in seconds. Empty if the text is not such a table.
    """

    leap_data = []

    for line in leap_string.splitlines():

        line = line.split()

        if not line:
            continue

        try:
            leap_data.append([float(line[4]), float(line[6])])

        # Something else than the table, e.g. an error page
        except (IndexError, ValueError):
            return []

    return leap_data



def loadLeapSeconds(leap_seconds_file):
    """ To calculate a proper dynamical time, records of leap seconds are needed. As they are not predictable
        and are announced by USNO, the data about them have to be pulled from the USNO website.

        The local file is used if it is younger than 24 hours, otherwise the table is downloaded. If that does
        not work, the older local file is used, and the hardcoded table if there is no usable file. Nothing is
        written to the standard output, as this runs when WMPL is imported.

    Arguments:
        leap_seconds_file: [str] Path to the local leap seconds file.

    Return:
        leap_seconds: [list] A list of [jd, leap_seconds] pairs.

    """

    # URL where the leap seconds recorded are kept
    usno_leap_url = "https://maia.usno.navy.mil/ser7/tai-utc.dat"

    local_data = []

    # Read the local file, which can be empty or damaged
    if os.path.isfile(leap_seconds_file):

        with open(leap_seconds_file, encoding='utf-8', errors='replace') as f:
            local_data = parseLeapSeconds(f.read())

        # Use it if it was downloaded within the last 24 hrs
        if local_data and (os.path.getmtime(leap_seconds_file) > (time.time() - 24*60*60)):
            return local_data


    # Try reading the leap second file from URL
    try:
        leap_string = urllibrary.urlopen(usno_leap_url, timeout=1).read().decode('utf-8')
        leap_data = parseLeapSeconds(leap_string)

    except Exception:
        leap_data = []


    if leap_data:

        # Save the leap seconds file locally, the installation can be read-only
        try:
            writeFileAtomic(leap_seconds_file, leap_string)

        except OSError:
            pass

        return leap_data


    # If the URL download failed, use the local file if it is usable
    if local_data:
        return local_data


    # Keep the standard output free for the results of scripts which import WMPL
    print('Leap second data could not be downloaded from', usno_leap_url, 'using default values...', \
        file=sys.stderr)

    return parseLeapSeconds(DEFAULT_LEAP_SECONDS)






class ConfigStruct(object):

    def __init__(self):

        # Find the absolute path of the directory where this file is located
        abs_path = os.path.abspath(os.path.join(os.path.split(__file__)[0]))

        ### EPHEMERIDS

        # VSOP87 file location
        self.vsop_file = os.path.join(abs_path, 'share', 'VSOP87D.ear')

        # DE430 JPL ephemerids file location
        self.jpl_ephem_file = os.path.join(abs_path, 'share', 'de430.bsp')

        ###


        ### EGM96 vs WGS84 heights file ###

        self.egm96_file = os.path.join(abs_path, 'share', 'WW15MGH.DAC')

        ###


        ### PARENT BODY ORBITAL ELEMENTS

        # JPL comets elements
        self.comets_elements_file = os.path.join(abs_path, 'share', 'ELEMENTS.COMET')

        # Asteroid elements
        self.asteroids_amors_file = os.path.join(abs_path, 'share', 'Amors.txt')
        self.asteroids_apollos_file = os.path.join(abs_path, 'share', 'Apollos.txt')
        self.asteroids_atens_file = os.path.join(abs_path, 'share', 'Atens.txt')

        ###

        # Meteorites with orbits
        self.meteorites_orbit_file = os.path.join(abs_path, 'share', 'Meteorites_with_Orbits.csv')


        ### COORDINATES

        # Legacy and incorrect conversion of J2000 coordinates without the nutation, only for reproducing old
        #   solutions (set with WMPL_LEGACY_J2000=1, see nutationMatrix)
        self.legacy_j2000_precession_only = (os.environ.get('WMPL_LEGACY_J2000', '0') == '1')

        ###


        ### SHOWER ASSOCIATION

        # Jenniskens et al. (2018) shower table
        self.jenniskens_shower_table_file = os.path.join(abs_path, 'share', 'ShowerLookUpTable.txt')

        # Jenniskens shower table in numpy format, for faster loading
        self.jenniskens_shower_table_npy = os.path.join(abs_path, 'share', 'ShowerLookUpTable.npy')

        # GMN shower table
        self.gmn_shower_table_file = os.path.join(abs_path, 'share', 'gmn_shower_table_20261228.txt')

        # GMN shower table in numpy format, for faster loading
        self.gmn_shower_table_npy = os.path.join(abs_path, 'share', 'gmn_shower_table_20261228.npy')

        # IAU shower table
        self.iau_shower_table_file = os.path.join(abs_path, 'share', 'streamfulldata.csv')

        # IAU shower table in numpy format, for faster loading
        self.iau_shower_table_npy = os.path.join(abs_path, 'share', 'streamfulldata.npy')

        ###


        # Leap seconds file
        self.leap_seconds_file = os.path.join(abs_path, 'share', 'tai-utc.dat')


        # Leap seconds data
        self.leap_seconds = loadLeapSeconds(self.leap_seconds_file)

        # Meteor simulation default parameters file
        self.met_sim_input_file = os.path.join(abs_path, 'MetSim', 'Metsim0001_input.txt')

        # DPI of saves plots
        self.plots_DPI = 300






# Init the configuration structure
config = ConfigStruct()


### MATPLOTLIB OPTIONS ###
import matplotlib

# Override default DPI for saving from the interactive window
matplotlib.rcParams['savefig.dpi'] = 300

##########################