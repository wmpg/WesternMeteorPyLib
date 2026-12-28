""" 
- Julian date conversion
- LST calculation
- Coordinate system trensforms
- RA and Dec precession correction
- ...
    
"""

# The MIT License

# Copyright (c) 2017 Denis Vida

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

from __future__ import print_function, division, absolute_import

import math
import numpy as np
from datetime import datetime, timedelta, MINYEAR, MAXYEAR


from wmpl.Config import config
import wmpl.Utils.Earth
import wmpl.Utils.GeoidHeightEGM96
from wmpl.Utils.Math import vectNorm, vectMag, rotateVector, rotationMatrixX, rotationMatrixZ


### CONSTANTS ###

# Astronomical units in kilometers
AU = 149597870.7

# Gravitational constant of the Sun in km^3/s^2
SUN_MU = 1.32712440018e11

# Mass of the Sun in kilograms
SUN_MASS = 1.98855e+30

# Gravitational constant in m^3/kg/s^2
G = 6.67384e-11

# Earth's sidereal year in days
SIDEREAL_YEAR = 365.256363004

# Obliquity of the Earth at J2000.0 epoch
J2000_OBLIQUITY = np.radians(23.4392911111)

# Define Julian epoch
JULIAN_EPOCH = datetime(2000, 1, 1, 12) # J2000.0 noon
J2000_JD = timedelta(2451545) # J2000.0 epoch in julian days

# The Gregorian calendar repeats exactly after 400 years, which is this number of days
GREGORIAN_CYCLE_DAYS = 146097

class EARTH_CONSTANTS(object):
    """ Holds Earth's shape and physical parameters. """

    def __init__(self):

        # Earth elipsoid parameters in meters (source: WGS84, the GPS standard)
        self.EQUATORIAL_RADIUS = 6378137.0
        self.POLAR_RADIUS = 6356752.314245
        self.E = math.sqrt(1.0 - self.POLAR_RADIUS**2/self.EQUATORIAL_RADIUS**2)
        self.RATIO = self.EQUATORIAL_RADIUS/self.POLAR_RADIUS
        self.SQR_DIFF = self.EQUATORIAL_RADIUS**2 - self.POLAR_RADIUS**2

        # Earth mass (kg)
        self.MASS = 5.9722e24

        # Gravitational parameter of the Earth, WGS84 (m^3/s^2)
        self.GM = 3.986004418e14

        # Rotation rate of the Earth, one turn per sidereal day (rad/s)
        self.ROTATION_RATE = 2*np.pi/86164.09053

# Initialize Earth shape constants object
EARTH = EARTH_CONSTANTS()


#################


### DECORATORS ###

def floatArguments(func):
    """ A decorator that converts all function arguments to float. Keyword arguments are left untouched.
    
    @param func: a function to be decorated

    @return :[function object] the decorated function
    """

    def inner_func(*args, **kwargs):
        args = map(float, args)
        return func(*args, **kwargs)

    # Set the docstring of the original function
    inner_func.__name__ = func.__name__
    inner_func.__doc__ = func.__doc__

    return inner_func


##################


### Time conversions ###


def unixTime2Date(ts, tu, dt_obj=False):
    """ Convert UNIX time given in ts and tu to date and time. 
    
    Arguments:
        ts: [int] UNIX time, seconds part
        tu: [int] UNIX time, microsecond part

    Kwargs:
        dt_obj: [bool] default False, function returns a datetime object if True

    Return:
        if dt_obj == False (default): [tuple] (year, month, day, hours, minutes, seconds, milliseconds)
        else: [datetime object]

    """

    # Convert the UNIX timestamp to datetime object
    dt = datetime.utcfromtimestamp(float(ts) + float(tu)/1000000)


    if dt_obj:
        return dt

    else:
        return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, float(tu)/1000




def date2UnixTime(year, month, day, hour, minute, second, millisecond=0, UT_corr=0.0):
    """ Convert date and time to Unix time. 
    Arguments:
        year: [int] year
        month: [int] month
        day: [int] day of the date
        hour: [int] hours
        minute: [int] minutes
        second: [int] seconds

    Kwargs:
        millisecond: [int] milliseconds (optional)
        UT_corr: [float] UT correction in hours (difference from local time to UT)
    
    Return:
        [float] Unix time

    """# Convert all input arguments to integer (except milliseconds)
    year, month, day, hour, minute, second = map(int, (year, month, day, hour, minute, second))

    # Create datetime object of current time
    dt = datetime(year, month, day, hour, minute, second, int(millisecond*1000)) - timedelta(hours=UT_corr)

    # UTC unix timestamp
    unix_timestamp = (dt - datetime(1970, 1, 1)).total_seconds()

    return unix_timestamp



def date2JD(year, month, day, hour, minute, second, millisecond=0, UT_corr=0.0):
    """ Convert date and time to Julian Date in J2000.0. 
    
    Arguments:
        year: [int] year in the Gregorian calendar, which is also used for dates before its introduction. The
            year 0 is 1 BC, and -1 is 2 BC.
        month: [int] month
        day: [int] day of the date
        hour: [int] hours
        minute: [int] minutes
        second: [int] seconds

    Kwargs:
        millisecond: [int] milliseconds (optional)
        UT_corr: [float] UT correction in hours (difference from local time to UT)
    
    Return:
        [float] julian date, J2000.0 epoch
    """

    # Convert all input arguments to integer (except milliseconds)
    year, month, day, hour, minute, second = map(int, (year, month, day, hour, minute, second))

    # Shift years outside the range of the datetime library by whole Gregorian calendar cycles
    if not (MINYEAR <= year <= MAXYEAR):
        cycles = (year - 2000)//400

        return date2JD(year - 400*cycles, month, day, hour, minute, second, millisecond=millisecond, \
            UT_corr=UT_corr) + GREGORIAN_CYCLE_DAYS*cycles

    # Create datetime object of current time
    dt = datetime(year, month, day, hour, minute, second, int(millisecond*1000))

    # Calculate Julian date
    julian = dt - JULIAN_EPOCH + J2000_JD - timedelta(hours=UT_corr)
    
    # Convert seconds to day fractions
    return julian.days + (julian.seconds + julian.microseconds/1000000.0)/86400.0



def datetime2JD(dt):
    """ Converts a datetime object to Julian date. 

    Arguments:
        dt: [datetime object]

    Return:
        jd: [float] Julian date
    """

    return date2JD(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000.0)



def jd2Date(jd, UT_corr=0, dt_obj=False, tzinfo=None):
    """ Converts the given Julian date to (year, month, day, hour, minute, second, millisecond) tuple. 

    Arguments:
        jd: [float] Julian date

    Keyword arguments:
        UT_corr: [float] UT correction in hours (difference from local time to UT)
        dt_obj: [bool] returns a datetime object if True. False by default. These objects only have the years
            1 to 9999, and all dates outside of this range become the start of the year 1.
        tzinfo: [timezone object] timezone information for the datetime object

    Return:
        (year, month, day, hour, minute, second, millisecond) - In the Gregorian calendar, which is also used
            for dates before its introduction. The year 0 is 1 BC, and -1 is 2 BC.

    """

    try:

        dt = timedelta(days=jd)
        
        date = dt + JULIAN_EPOCH - J2000_JD + timedelta(hours=UT_corr) 

    # The date is out of the range of the datetime library (years 1 to 9999)
    except OverflowError:

        # Shift the date into this range by whole cycles of the calendar
        if (not dt_obj) and np.isfinite(jd):
            cycles = int((jd - J2000_JD.days)//GREGORIAN_CYCLE_DAYS)
            shifted = jd2Date(jd - GREGORIAN_CYCLE_DAYS*cycles, UT_corr=UT_corr)

            return (shifted[0] + 400*cycles, ) + shifted[1:]

        # The datetime objects cannot have such dates, so use the year 1
        date = datetime(MINYEAR, 1, 1, 0, 0, 0)

    # on rare occasions the date might be not-a-number, we need to trap that. 
    except ValueError:
        date = datetime(MINYEAR, 1, 1, 0, 0, 0)


    # Return a datetime object if dt_obj == True
    if dt_obj:

        # Set the timezone
        if tzinfo is not None:
            date = date.replace(tzinfo=tzinfo)

        return date

    return date.year, date.month, date.day, date.hour, date.minute, date.second, date.microsecond/1000.0



def unixTime2JD(ts, tu):
    """ Converts UNIX time to Julian date. 
    
    Arguments:
        ts: [int] UNIX time, seconds part
        tu: [int] UNIX time, microsecond part

    Return:
        [float] julian date, epoch 2000.0

    """

    return date2JD(*unixTime2Date(ts, tu))



def jd2UnixTime(jd, UT_corr=0):
    """ Converts the given Julian date to Unix timestamp. 

    Arguments:
        jd: [float] Julian date

    Keyword arguments:
        UT_corr: [float] UT correction in hours (difference from local time to UT)

    Return:
        [float] Unix timestamp.

    """

    return date2UnixTime(*jd2Date(jd, UT_corr=UT_corr))



def jd2LST(julian_date, lon):
    """ Convert Julian date to Local Sidereal Time and Greenwich Sidereal Time. The times used are apparent
        times, not mean times.

    Source: J. Meeus: Astronomical Algorithms

    Arguments:
        julian_date: [float] decimal julian date, epoch J2000.0
        lon: [float] longitude of the observer in degrees
    
    Return:
        (LST, GST): [tuple of floats] a tuple of Local Sidereal Time and Greenwich Sidereal Time
    """

    # t = (julian_date - J2000_JD.days)/36525.0

    # Greenwich Sidereal Time
    #GST = 280.46061837 + 360.98564736629*(julian_date - J2000_JD.days) + 0.000387933*t**2 - (t**3)/38710000
    #GST = (GST + 360)%360

    GST = np.degrees(wmpl.Utils.Earth.calcApparentSiderealEarthRotation(julian_date))

    # Local Sidereal Time
    LST = (GST + lon + 360)%360
    
    return LST, GST



def jd2DynamicalTimeJD(jd):
    """ Converts the given Julian date to dynamical time (i.e. Terrestrial Time, TT) Julian date. The 
        conversion takes care of leap seconds. 

    Arguments:
        jd: [float] Julian date.

    Return:
        [float] Dynamical time Julian date.
    """

    # Leap seconds as of 2017 (default). Before the start of the table in 1961, the first value is the closest
    leap_secs = config.leap_seconds[0][1] if config.leap_seconds else 37.0


    # Get the relevant number of leap seconds for the given JD
    for jd_leap, ls in config.leap_seconds:
        
        if jd > jd_leap:
            leap_secs = ls
            

    # Calculate the dynamical JD
    jd_dyn = jd + (leap_secs + 32.184)/86400.0


    return jd_dyn




def jd2DynamicalTimeJDArray(jd_arr):
    """ Converts UTC Julian dates to dynamical time (Terrestrial Time, TT) Julian dates, as
        jd2DynamicalTimeJD() for each date. The leap seconds are those of the first and the last date, or of
        each date if they differ, so a long series is converted at once.

    Arguments:
        jd_arr: [ndarray] Julian dates.

    Return:
        [ndarray] Dynamical time Julian dates.
    """

    jd_arr = np.atleast_1d(np.asarray(jd_arr, dtype=float))
    offset_beg = jd2DynamicalTimeJD(np.min(jd_arr)) - np.min(jd_arr)
    offset_end = jd2DynamicalTimeJD(np.max(jd_arr)) - np.max(jd_arr)

    if offset_beg == offset_end:
        return jd_arr + offset_beg

    return np.array([jd2DynamicalTimeJD(jd) for jd in jd_arr])



def LST2LongitudeEast(julian_date, LST):
    """ Convert Julian date and Local Sidereal Time to east longitude. 
    
    Arguments:
        julian_date: [float] decimal julian date, epoch J2000.0
        LST: [float] Local Sidereal Time in degrees

    Return:
        lon: [float] longitude of the observer in degrees
    """

    # Greenwich Sidereal Time (apparent)
    _, GST = jd2LST(julian_date, 0)

    # Calculate longitude
    lon = (LST - GST + 180)%360 - 180

    return lon, GST



############################



### Spatial coordinates transformations ###


def ecef2ENU(phi, lam, x, y, z):
    """ Convert Earth centered - Earth fixed (ECEF) Cartesian coordinates to ENU coordinates (East, North, 
        Up).

        See 'enu2ECEF' function for more details.

    """

    x_enu =             -np.sin(lam)*x +             np.cos(lam)*y
    y_enu = -np.sin(phi)*np.cos(lam)*x - np.sin(phi)*np.sin(lam)*y + np.cos(phi)*z
    z_enu =  np.cos(phi)*np.cos(lam)*x + np.cos(phi)*np.sin(lam)*y + np.sin(phi)*z

    return x_enu, y_enu, z_enu



def enu2ECEF(phi, lam, x, y, z, t=0.0):
    """ Convert ENU local coordinates (East, North, Up) to Earth centered - Earth fixed (ECEF) Cartesian, 
        correcting for Earth rotation if needed.
        
        ENU coordinates can be transformed to ECEF by two rotations:
        1. A clockwise rotation over east-axis by an angle (90 - phi) to align the up-axis with the z-axis.
        2. A clockwise rotation over the z-axis by and angle (90 + lam) to align the east-axis with the x-axis.

        Source: http://www.navipedia.net/index.php/Transformations_between_ECEF_and_ENU_coordinates

    Arguments: 
        phi: [float] east-axis rotation angle
        lam: [float] z-axis rotation angle
        x: [float] ENU x coordinate
        y: [float] ENU y coordinate
        z: [float] ENU z coordinate

    Keyword arguments:
        t: [float] time in seconds, 0 by default

    Return:
        (x_ecef, y_ecef, z_ecef): [tuple of floats] ECEF coordinates

    """

    # Calculate ECEF coordinate from given local coordinates
    x_ecef = -np.sin(lam)*x - np.sin(phi)*np.cos(lam)*y + np.cos(phi)*np.cos(lam)*z
    y_ecef =  np.cos(lam)*x - np.sin(phi)*np.sin(lam)*y + np.cos(phi)*np.sin(lam)*z
    z_ecef =                  np.cos(phi)            *y + np.sin(phi)            *z

    # Calculate time correction (in radians)
    tau = 2*np.pi/(23.0*3600.0 + 56.0*60.0 + 4.09054) # Earth rotation in rad/s
    yaw = -tau*t

    x_temp = x_ecef
    y_temp = y_ecef

    # Apply time correction
    x_ecef =  np.cos(yaw)*x_temp + np.sin(yaw)*y_temp
    y_ecef = -np.sin(yaw)*x_temp + np.cos(yaw)*y_temp

    return x_ecef, y_ecef, z_ecef



# def ecef2SEU(phi, lam, x, y, z):
#     """ Convert Earth centered - Earth fixed (ECEF) Cartesian coordinates to SEU coordinates (South, East,
#         Up).

#         See 'seu2ECEF' function for more details.

#     """

#     x_seu =             -np.cos(lam)*x -             np.sin(lam)*y
#     y_seu =  np.sin(phi)*np.sin(lam)*x - np.sin(phi)*np.cos(lam)*y + np.cos(phi)*z
#     z_seu = -np.cos(phi)*np.sin(lam)*x + np.cos(phi)*np.cos(lam)*y + np.sin(phi)*z

#     return x_seu, y_seu, z_seu



def latLonAlt2ECEF(lat, lon, h):
    """ Convert geographical coordinates to Earth centered - Earth fixed coordinates.

    Arguments:
        lat: [float] latitude in radians (+north)
        lon: [float] longitude in radians (+east)
        h: [float] elevation in meters (WGS84)

    Return:
        (x, y, z): [tuple of floats] ECEF coordinates

    """

    # Get distance from Earth centre to the position given by geographical coordinates, in WGS84
    N = EARTH.EQUATORIAL_RADIUS/math.sqrt(1.0 - (EARTH.E**2)*math.sin(lat)**2)

    # Calculate ECEF coordinates
    ecef_x = (N + h)*math.cos(lat)*math.cos(lon)
    ecef_y = (N + h)*math.cos(lat)*math.sin(lon)
    ecef_z = ((1 - EARTH.E**2)*N + h)*math.sin(lat)

    return ecef_x, ecef_y, ecef_z



@floatArguments
def geo2Cartesian(lat_rad, lon_rad, h, julian_date, precess_j2000=False):
    """ Convert geographical Earth coordinates to Cartesian ECI coordinate system (Earth center as origin).
        The Earth is considered as an elipsoid.
    
    Arguments:
        lat_rad: [float] Latitude of the observer in radians (+N), WGS84.
        lon_rad: [float] Longitde of the observer in radians (+E), WGS84.
        h: [int or float] Elevation of the observer in meters (EGS96 convention).
        julian_date: [float] Julian date, epoch J2000.0.

    Keyword arguments:
        precess_j2000: [bool] Precess ECI coordinates to J2000. False by default.
    
    Return:
        (x, y, z): [tuple of floats] a tuple of X, Y, Z Cartesian ECI coordinates
        
    """

    lon = np.degrees(lon_rad)


    # Convert MSL height (i.e. height above sea level) to WGS84 height
    h = wmpl.Utils.GeoidHeightEGM96.mslToWGS84Height(lat_rad, lon_rad, h)


    # Calculate ECEF coordinates
    ecef_x, ecef_y, ecef_z = latLonAlt2ECEF(lat_rad, lon_rad, h)


    # Get Local Sidereal Time (apparent)
    LST_rad = np.radians(jd2LST(julian_date, lon)[0])


    # Calculate the Earth radius at given latitude
    Rh = math.sqrt(ecef_x**2 + ecef_y**2 + ecef_z**2)

    # Calculate the geocentric latitude (latitude which considers the Earth as an elipsoid)
    lat_geocentric = math.atan2(ecef_z, math.sqrt(ecef_x**2 + ecef_y**2))

    # Calculate Cartesian ECI coordinates (in meters), in the epoch of date
    x = Rh*np.cos(lat_geocentric)*np.cos(LST_rad)
    y = Rh*np.cos(lat_geocentric)*np.sin(LST_rad)
    z = Rh*np.sin(lat_geocentric)


    if precess_j2000:

        # Convert the coordinates to J2000
        x_ej, y_ej, z_ej = eciDateToJ2000(julian_date, np.array([x, y, z]))

        return x_ej, y_ej, z_ej

    else:

        # Leave the coordinates in the epoch of date
        return x, y, z


# Vectorize the geo2Cartesian function, so julian_date can be given as a numpy array
geo2Cartesian_vect = np.vectorize(geo2Cartesian, excluded=['lat_rad', 'lon_rad', 'h'])


# # DAVE's CLARK EQs
# def geo2Cartesian_NEW(lat_rad, lon_rad, h, julian_date):
#     """ Convert geographical Earth coordinates to Cartesian ECI coordinate system (Earth center as origin).
#         The Earth is considered as an elipsoid. Equations used are from Clark (2010), UWO MSc thesis.
    
#     Arguments:
#         lat_rad: [float] Latitude of the observer in radians (+N).
#         lon_rad: [float] Longitde of the observer in radians (+E).
#         h: [int or float] Elevation of the observer in meters.
#         julian_date: [float] Julian date, epoch J2000.0.
    
#     Return:
#         (x, y, z): [tuple of floats] a tuple of X, Y, Z Cartesian ECI coordinates
        
#     """


#     # Get distance from Earth centre to the position given by geographical coordinates, in WGS84
#     N = EARTH.EQUATORIAL_RADIUS/math.sqrt(1.0 - (EARTH.E**2)*math.sin(lat)**2)

#     # Calculate ECEF coordinates
#     xg = (N + h)*math.cos(lat_rad)*math.cos(lon_rad)
#     yg = (N + h)*math.cos(lat_rad)*math.sin(lon_rad)
#     zg = ((1 - EARTH.E**2)*N + h)*math.sin(lat_rad)

#     # Calculate the apparent sidereal rotation
#     gst_apparent = wmpl.Utils.Earth.calcApparentSiderealEarthRotation(julian_date)


#     # Earth-centred inertial (ECI) coordinates with respect to the equinox of the date
#     xe = xg*np.cos(gst_apparent) - yg*np.sin(gst_apparent)
#     ye = xg*np.sin(gst_apparent) + yg*np.cos(gst_apparent)
#     ze = zg

#     # Convert rectangular to spherical coordinates
#     re, delta_e, alpha_e = cartesianToSpherical(xe, ye, ze)


#     # Dynamical Julian date
#     jd_dyn = jd2DynamicalTimeJD(julian_date)

#     # Precess coordinates to J2000
#     alpha_ej, delta_ej = equatorialCoordPrecession(jd_dyn, J2000_JD.days, alpha_e, delta_e)

#     # Convert coordinates back to rectangular
#     x_ej, y_ej, z_ej = sphericalToCartesian(re, delta_ej, alpha_ej)


#     return x_ej, y_ej, z_ej




def ecef2LatLonAlt(x, y, z):
    """ Convert Earth centered - Earth fixed coordinates to geographical coordinates (latitude, longitude, 
        elevation).

    Arguments:
        x: [float] ECEF x coordinate
        y: [float] ECEF y coordinate
        z: [float] ECEF z coordinate

    Return:
        (lat, lon, alt): [tuple of floats] latitude and longitude in radians, WGS84 elevation in meters

    """

    # Calculate the polar eccentricity
    ep = np.sqrt((EARTH.EQUATORIAL_RADIUS**2 - EARTH.POLAR_RADIUS**2)/(EARTH.POLAR_RADIUS**2))

    # Calculate the longitude
    lon = np.arctan2(y, x)

    p = np.sqrt(x**2 + y**2)

    theta = np.arctan2(z*EARTH.EQUATORIAL_RADIUS, p*EARTH.POLAR_RADIUS)

    # Calculate the latitude
    lat = np.arctan2(z + (ep**2)*EARTH.POLAR_RADIUS*np.sin(theta)**3, \
        p - (EARTH.E**2)*EARTH.EQUATORIAL_RADIUS*np.cos(theta)**3)

    # Get distance from Earth centre to the position given by geographical coordinates, in WGS84
    N = EARTH.EQUATORIAL_RADIUS/math.sqrt(1.0 - (EARTH.E**2)*math.sin(lat)**2)

    
    # Calculate the height in meters

    # Correct for numerical instability in altitude near exact poles (and make sure cos(lat) is not 0!)
    if((np.abs(x) < 1000) and (np.abs(y) < 1000)):
        alt = np.abs(z) - EARTH.POLAR_RADIUS

    else:
        # Calculate altitude anywhere else
        alt = p/np.cos(lat) - N


    return lat, lon, alt



def cartesian2Geo(julian_date, x, y, z, precess_j2000=False):
    """ Convert Cartesian ECI coordinates of a point (origin in Earth's centre) to geographical coordinates.
    
    Arguments:
        julian_date: [float] decimal julian date
        X: [float] X coordinate of a point in space (meters)
        Y: [float] Y coordinate of a point in space (meters)
        Z: [float] Z coordinate of a point in space (meters)

    Keyword arguments:
        precess_j2000: [bool] The given coordinates are in J2000. False by default, which means that they
            should be in the epoch of date.
    
    Return:
        (lon, lat, ele): [tuple of floats]
            lat: longitude of the point in radians
            lon: latitude of the point in radians
            ele: elevation in meters
    """

    # Precess the coordinates to epoch of date, if they are not already in it
    if precess_j2000:

        # Convert the coordinates from J2000 to the epoch of date
        x, y, z = eciJ2000ToDate(julian_date, np.array([x, y, z]))


    # Calculate LLA
    lat, r_LST, ele = ecef2LatLonAlt(x, y, z)

    # Calculate proper longitude from the given JD
    lon, _ = LST2LongitudeEast(julian_date, np.degrees(r_LST))

    # Convert longitude to radians
    lon = np.radians(lon)

    # Convert the height from WGS84 to MSL
    ele = wmpl.Utils.GeoidHeightEGM96.wgs84toMSLHeight(lat, lon, ele)


    return lat, lon, ele




def altAz2RADec(azim, elev, jd, lat, lon):
    """ Convert azimuth and altitude in a given time and position on Earth to right ascension and 
        declination. 

    Arguments:
        azim: [float] azimuth (+east of due north) in radians
        elev: [float] elevation above horizon in radians
        jd: [float] Julian date
        lat: [float] latitude of the observer in radians
        lon: [float] longitde of the observer in radians

    Return:
        (RA, dec): [tuple]
            RA: [float] right ascension (radians)
            dec: [float] declination (radians)
    """
    
    # Calculate hour angle without dividing by cos(elev) so elevations past zenith keep the right quadrant
    ha = np.arctan2(-np.sin(azim)*np.cos(elev), \
        np.sin(elev)*np.cos(lat) - np.cos(elev)*np.cos(azim)*np.sin(lat))

    # Calculate Local Sidereal Time
    lst = np.radians(jd2LST(jd, np.degrees(lon))[0])

    # Calculate right ascension
    ra = (lst - ha)%(2*np.pi)

    # Calculate declination
    sin_dec = np.clip(np.sin(lat)*np.sin(elev) + np.cos(lat)*np.cos(elev)*np.cos(azim), -1.0, 1.0)
    dec = np.arcsin(sin_dec)

    return ra, dec

# Vectorize the altAz2RADec function so it can take numpy arrays for: azim, elev, jd
altAz2RADec_vect = np.vectorize(altAz2RADec, excluded=['lat', 'lon'])



def altAz2ENU(azim, elev):
    """ Convert azimuth and altitude to a unit vector in the ENU coordinates (East, North, Up).

    Arguments:
        azim: [float or ndarray] Azimuth (+east of due north) in radians.
        elev: [float or ndarray] Elevation above horizon in radians.

    Return:
        (x, y, z): [tuple of floats or ndarrays] East, north and up component of the unit vector.
    """

    return np.cos(elev)*np.sin(azim), np.cos(elev)*np.cos(azim), np.sin(elev)



def raDec2AltAz(ra, dec, jd, lat, lon):
    """ Convert right ascension and declination to azimuth (+east of sue north) and altitude. 

    Arguments:
        ra: [float] right ascension in radians
        dec: [float] declination in radians
        jd: [float] Julian date
        lat: [float] latitude in radians
        lon: [float] longitude in radians

    Return:
        (azim, elev): [tuple]
            azim: [float] azimuth (+east of due north) in radians
            elev: [float] elevation above horizon in radians

        """

    # Calculate Local Sidereal Time
    lst = np.radians(jd2LST(jd, np.degrees(lon))[0])

    # Calculate the hour angle
    ha = lst - ra

    # Constrain the hour angle to [-pi, pi] range
    ha = (ha + np.pi)%(2*np.pi) - np.pi

    # Calculate azimuth without dividing by cos(dec) so declinations at or past the poles stay defined
    azim = (np.pi + np.arctan2(np.sin(ha)*np.cos(dec), \
        np.cos(ha)*np.cos(dec)*np.sin(lat) - np.sin(dec)*np.cos(lat)))%(2*np.pi)

    # Calculate the sine of elevation and clamp to [-1, 1] against rounding at the zenith or nadir
    sin_elev = np.clip(np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha), -1.0, 1.0)

    elev = np.arcsin(sin_elev)

    return azim, elev

# Vectorize the raDec2AltAz function so it can take numpy arrays for: ra, dec, jd
raDec2AltAz_vect = np.vectorize(raDec2AltAz, excluded=['lat', 'lon'])



def raDec2ECI(ra, dec):
    """ Convert right ascension and declination to Earth-centered inertial vector. 

    Arguments:
        ra: [float] right ascension in radians
        dec: [float] declination in radians

    Return:
        (x, y, z): [tuple of floats] Earth-centered inertial coordinates

    """

    x = np.cos(dec)*np.cos(ra)
    y = np.cos(dec)*np.sin(ra)
    z = np.sin(dec)

    return x, y, z



def derotatedRadiantAltAz(v_eci, eci_pos, jd, lat, lon):
    """ Compute the apparent ground-fixed radiant (azimuth and elevation above a fixed ground, epoch of
        date) of a velocity vector given in the ECI frame, at the given point on the trajectory.

        The ECI velocity includes the Earth's rotation, so the rotation velocity at the point (eastward,
        2*pi*r*cos(lat_geocentric)/sidereal day) is added back to obtain the velocity relative to the
        ground, whose direction is then converted to horizontal coordinates. This is the construction
        used by Orbit.calcOrbit() for orbit.azimuth_apparent_norot and orbit.elevation_apparent_norot. The
        ECI frame of the trajectory solver is the true equator and equinox of date, so no precession is
        applied.

    Arguments:
        v_eci: [ndarray] Velocity vector in the ECI frame (m/s), pointing towards the radiant (opposite to
            the direction of motion), e.g. v_init*radiant_eci.
        eci_pos: [ndarray] ECI position of the point on the trajectory (m).
        jd: [float] Julian date of the point.
        lat: [float] Geodetic latitude of the point (radians).
        lon: [float] Longitude of the point (radians).

    Return:
        (azim, elev, v_norot): [tuple of floats]
            azim: [float] Azimuth of the radiant, +E of due N (radians).
            elev: [float] Elevation of the radiant above the horizon (radians).
            v_norot: [float] Speed relative to the ground (m/s).
    """

    v_eci = np.asarray(v_eci, dtype=float)
    eci_pos = np.asarray(eci_pos, dtype=float)

    # Geocentric latitude of the point (the ECI z axis is the rotation axis)
    lat_geocentric = np.arctan2(eci_pos[2], np.sqrt(eci_pos[0]**2 + eci_pos[1]**2))

    # Speed of the Earth's rotation at the point (m/s), over one sidereal day
    v_e = 2*np.pi*vectMag(eci_pos)*np.cos(lat_geocentric)/86164.09053

    # Equatorial direction of east at the point
    ra_east, _ = altAz2RADec(np.pi/2, 0.0, jd, lat, lon)

    # Add the rotation velocity back to get the velocity relative to the ground
    v_norot_vect = np.array([v_eci[0] + v_e*np.cos(ra_east), v_eci[1] + v_e*np.sin(ra_east), v_eci[2]])

    # The radiant is the direction the meteor comes from, converted to horizontal coordinates at the point
    ra_norot, dec_norot = eci2RaDec(vectNorm(v_norot_vect))
    azim, elev = raDec2AltAz(ra_norot, dec_norot, jd, lat, lon)

    return azim, elev, vectMag(v_norot_vect)



def eci2RaDec(eci):
    """ Convert Earth-centered inertial vector to right ascension and declination. 

    Arguments:
        eci: [3 element ndarray] Earth-centered inertial coordinates

    Return:
        (ra, dec): [tuple of floats] right ascension and declinaton (radians)
    """

    # Normalize the ECI coordinates
    eci = vectNorm(eci)

    # Calculate declination
    dec = np.arcsin(eci[2])

    # Calculate right ascension
    ra = np.arctan2(eci[1], eci[0])%(2*np.pi)

    return ra, dec

    

def rotatePolar(azim, dec, azim_rot, elev_rot):
    """ Rotate the given polar coordinates on a sphere by the given azimuth and elevation.
    
    Arguments:
        azim: [float] Azimuth of coordinates to be rotated (radians).
        dec: [float] Elevation of coordinates to be rotated (radians).
        azim_rot: [float] Azimuth for which the input coordinates will be rotated on a sphere (radians).
        elev_rot: [float] Elevation for which the input coordinates will be rotated on a sphere (radians).

    Return:
        (azim, dec): [floats] Rotated coordinates.

    """

    # Convert the angles to cartesian unit vectors
    cartesian_vect = np.array(raDec2ECI(azim, dec))


    # Rotate elevation
    cartesian_vect = rotateVector(cartesian_vect, np.array([0., 1., 0.]), -elev_rot)

    # Rotate azimuth
    cartesian_vect = rotateVector(cartesian_vect, np.array([0., 0., 1.]), azim_rot)


    # Convert carterian unit vector to polar coordinates
    azim, dec = np.array(eci2RaDec(cartesian_vect))


    return azim, dec




def raDec2Ecliptic(jd, ra, dec):
    """ Convert right ascension and declination to ecliptic longitude and latitude.

    Arguments:
        jd: [float] Julian date of the desired epoch
        ra: [float] right ascension in radians
        dec: [float] declination in radians

    Return:
        L, B: [tuple of floats] ecliptic longitude and latitude in radians

    """

    # Get the true obliquity
    eps = wmpl.Utils.Earth.calcTrueObliquity(jd)

    # Calculate ecliptic longitude
    L = np.arctan2(np.sin(eps)*np.sin(dec) + np.sin(ra)*np.cos(dec)*np.cos(eps), np.cos(ra)*np.cos(dec))

    # Calculate ecliptic latitude (clip the argument to avoid NaNs from rounding at the poles)
    B = np.arcsin(np.clip(np.cos(eps)*np.sin(dec) - np.sin(ra)*np.cos(dec)*np.sin(eps), -1.0, 1.0))

    # Wrap the longitude to [0, 2pi] range
    L = L%(2*np.pi)

    return L, B



def ecliptic2RaDec(jd, L, B):
    """ Convert ecliptic longitude and latitude to right ascension and declination.

    Arguments:
        jd: [float] Julian date of the desired epoch
        L: [float] Ecliptic longitude in radians.
        B: [float] Ecliptic latitude in radians.

    Return:
        ra, dec: [tuple of floats] right ascension and declination in radians

    """

    # Get the true obliquity
    eps = wmpl.Utils.Earth.calcTrueObliquity(jd)


    ra = np.arctan2(np.cos(eps)*np.sin(L)*np.cos(B) - np.sin(eps)*np.sin(B), np.cos(L)*np.cos(B))

    # Calculate declination (clip the argument to avoid NaNs from rounding at the poles)
    dec = np.arcsin(np.clip(np.sin(eps)*np.sin(L)*np.cos(B) + np.cos(eps)*np.sin(B), -1.0, 1.0))

    # Wrap the right ascension to [0, 2pi] range
    ra = ra%(2*np.pi)

    return ra, dec



def ecliptic2RectangularCoord(L, B, r_au):
    """ Calculates the rectangular coordinates of the Earth, (x, y, z) components, in Au.

    """


    x = r_au*np.cos(L)*np.cos(B)
    y = r_au*np.sin(L)*np.cos(B)
    z = r_au*np.sin(B)

    return x, y, z



def rectangular2EclipticCoord(x, y, z):
    """ Calculate ecliptic coordinates from given rectangular coordinates. Rectangular coordinates must be in
        the ecliptic reference frame, J2000 equinox, and in kilometers.

    Arguments:
        x: [float or ndarray] X coordinate (km).
        y: [float or ndarray] Y coordinate (km).
        z: [float or ndarray] Z coordinate (km).

    Return:
        L, B, r_au: [tuple of floats or ndarrays] Ecliptic longitude and latitude (radians), and the distance
            (AU).

    """

    # Calculate the distance from the Sun to the Earth in km, separately for every position
    r = np.linalg.norm(np.array([x, y, z]), axis=0)

    # Calculate the ecliptic latitude
    B = np.arcsin(z/r)

    # Calculate ecliptic longitude
    L = np.arctan2(y, x)

    # Convert the distance to AU
    r_au = r/AU


    return L, B, r_au



def eclipticToRectangularVelocityVect(L, B, v):
    """ Calculate heliocentric velocity component given the ecliptic latitude, longitude and heliocentric 
        velocity.

    Arguments:
        L: [float] Ecliptic longitude (radians).
        B: [float] Ecliptic latitude (radians).
        v: [float] Heliocentric velocity.

    Return:
        (x, y, z): [tuple of floats] Heliocentric velocity components.
    """


    x = -v*np.cos(L)*np.cos(B)
    y = -v*np.sin(L)*np.cos(B)
    z = -v*np.sin(B)

    return x, y, z



def correctedEclipticCoord(L_g, B_g, v_g, earth_vel):
    """ Calculates the corrected ecliptic coordinates using the method of Sato and Watanabe (2014).
    
    Arguments:
        L_g: [float] Geocentric ecliptic longitude (radians).
        B_g: [float] Geocentric ecliptic latitude (radians).
        v_g: [float] Geocentric velocity (km/s).
        earth_vel: [3 element ndarray] Earh velocity vector (km/s)

    Return:
        L_h, B_h, met_v_h:
            L_h: [float] Corrected ecliptic longitude (radians).
            B_h: [float] Corrected ecliptic latitude (radians).
            met_v_h: [3 element ndarray] Heliocentric velocity vector of the meteoroid (km/s).
    """

    # Calculate velocity components of the meteor
    xm, ym, zm = eclipticToRectangularVelocityVect(L_g, B_g, v_g)

    # Calculate the heliocentric velocity vector magnitude
    v_h = vectMag(np.array(earth_vel) + np.array([xm, ym, zm]))

    # Calculate the corrected meteoroid velocity vector
    xm_c = (xm + earth_vel[0])/v_h
    ym_c = (ym + earth_vel[1])/v_h
    zm_c = (zm + earth_vel[2])/v_h

    # Calculate corrected radiant in ecliptic coordinates
    # NOTE: 180 deg had to be added to L and B had to be negative arcsin to get the right results
    L_h = (np.arctan2(ym_c, xm_c) + np.pi)%(2*np.pi)
    B_h = -np.arcsin(zm_c)

    # Calculate the heliocentric velocity vector of the meteoroid
    xh, yh, zh = eclipticToRectangularVelocityVect(L_h, B_h, v_h)

    return L_h, B_h, np.array([xh, yh, zh])




###########################################


### Precession ###

def equatorialCoordPrecession(start_epoch, final_epoch, ra, dec):
    """ Precess right Ascension and declination from one epoch to another, taking only precession into 
        account.

        Implemented from: Jean Meeus - Astronomical Algorithms, 2nd edition, pages 134-135
    
    Arguments:
        start_epoch: [float] Julian date of the starting epoch
        final_epoch: [float] Julian date of the final epoch
        ra: [float] non-corrected right ascension in radians
        dec: [float] non-corrected declination in radians
    
    Return:
        (ra, dec): [tuple of floats] precessed equatorial coordinates in radians

    """


    T = (start_epoch - J2000_JD.days)/36525.0
    t = (final_epoch - start_epoch)/36525.0

    # Calculate correction parameters
    zeta  = ((2306.2181 + 1.39656*T - 0.000139*T**2)*t + (0.30188 - 0.000344*T)*t**2 + 0.017998*t**3)/3600
    z     = ((2306.2181 + 1.39656*T - 0.000139*T**2)*t + (1.09468 + 0.000066*T)*t**2 + 0.018203*t**3)/3600
    theta = ((2004.3109 - 0.85330*T - 0.000217*T**2)*t - (0.42665 + 0.000217*T)*t**2 - 0.041833*t**3)/3600

    # Convert parameters to radians
    zeta, z, theta = map(math.radians, (zeta, z, theta))

    # Calculate the next set of parameters
    A = np.cos(dec)  *np.sin(ra + zeta)
    B = np.cos(theta)*np.cos(dec)*np.cos(ra + zeta) - np.sin(theta)*np.sin(dec)
    C = np.sin(theta)*np.cos(dec)*np.cos(ra + zeta) + np.cos(theta)*np.sin(dec)

    # Calculate right ascension
    ra_corr = np.arctan2(A, B) + z

    # Calculate declination (apply a different equation if close to the pole, closer than 0.5 degrees)
    if (np.pi/2 - np.abs(dec)) < np.radians(0.5):
        dec_corr = np.sign(C)*np.arccos(np.clip(np.sqrt(A**2 + B**2), -1.0, 1.0))
    else:
        dec_corr = np.arcsin(np.clip(C, -1.0, 1.0))

    # Wrap right ascension to [0, 2*pi] range
    ra_corr = ra_corr%(2*np.pi)

    return ra_corr, dec_corr

# Vectorize the equatorialCoordPrecession, so ra and dec can be passed as numpy arrays
equatorialCoordPrecession_vect = np.vectorize(equatorialCoordPrecession, excluded=['start_epoch'])



def earthSpinAxisEcliptic(jd_tdb):
    """ Compute the Earth's mean rotation pole of date in the ecliptic J2000 frame, the axis of
    symmetry of the Earth's J2 and J4.

    The precession matrix from J2000 to the date is R3(-z) R2(theta) R3(-zeta), so the pole of date
    is, in J2000 equatorial coordinates, (sin(theta) cos(zeta), -sin(theta) sin(zeta), cos(theta)),
    with the IAU 1976 angles used by equatorialCoordPrecession (Meeus, Astronomical Algorithms, p.
    134). Nutation (< 10 arcsec) is left out. From J2000 the pole moves by ~20 arcsec per year.

    Arguments:
        jd_tdb: [float] Julian date (TDB) of the epoch.

    Return:
        [list] Unit vector [x, y, z].
    """

    # Julian centuries from J2000
    t = (jd_tdb - J2000_JD.days)/36525.0

    zeta = np.radians((2306.2181*t + 0.30188*t**2 + 0.017998*t**3)/3600)
    theta = np.radians((2004.3109*t - 0.42665*t**2 - 0.041833*t**3)/3600)

    # J2000 equatorial coordinates of the pole of date
    pole = np.array([np.sin(theta)*np.cos(zeta), -np.sin(theta)*np.sin(zeta), np.cos(theta)])

    # Rotate from the equatorial J2000 frame to the ecliptic J2000 frame
    pole = rotateVector(pole, np.array([1.0, 0.0, 0.0]), -J2000_OBLIQUITY)

    return [float(v) for v in pole/np.linalg.norm(pole)]



def nutationMatrix(julian_date):
    """ Compute the rotation matrix from the mean to the true equator and equinox of date.

    WMPL's ECI coordinates are on the true equator and equinox of date, as geo2Cartesian and raDec2AltAz use
    the apparent sidereal time, which is the mean one plus the equation of the equinoxes, delta_psi*cos(eps).
    Precession alone takes J2000 coordinates only to the mean equator and equinox of date, and this matrix
    takes them the rest of the way, with the same nutation components and obliquity as the sidereal time.

    The matrix is N = R1(-eps_true) R3(-delta_psi) R1(eps_mean), as ERFA's numat.

    With the legacy conversion (config.legacy_j2000_precession_only, set with the WMPL_LEGACY_J2000=1
    environment variable, which also reaches the processes the solver starts), the nutation is left out and
    this is the identity matrix, so J2000 coordinates are only precessed. That leaves them on the mean
    equator and equinox of date, up to ~17 arcsec from WMPL's ECI frame. It is incorrect and is only meant
    for reproducing solutions made before the nutation was added, never for new solutions.

    Arguments:
        julian_date: [float] Julian date.

    Return:
        [3x3 ndarray] Rotation matrix, applied to column vectors.
    """

    # Leave out the nutation with the legacy conversion, which is incorrect
    if config.legacy_j2000_precession_only:
        return np.eye(3)

    # Calculate the nutation components and the true and mean obliquity
    delta_psi, delta_eps = wmpl.Utils.Earth.calcNutationComponents(jd2DynamicalTimeJD(julian_date))
    eps_true = wmpl.Utils.Earth.calcTrueObliquity(julian_date)
    eps_mean = eps_true - delta_eps

    return rotationMatrixX(-eps_true).dot(rotationMatrixZ(-delta_psi)).dot(rotationMatrixX(eps_mean))



def equatorialCoordJ2000ToDate(julian_date, ra, dec):
    """ Convert J2000 right ascension and declination to the true equator and equinox of date, the frame of
        WMPL's ECI coordinates, by precession and then nutation.

    Arguments:
        julian_date: [float] Julian date of the epoch of date.
        ra: [float] J2000 right ascension (radians).
        dec: [float] J2000 declination (radians).

    Return:
        (ra, dec): [tuple of floats] Right ascension and declination of date (radians).
    """

    # Precess to the mean equator and equinox of date, then nutate to the true one
    ra_mean, dec_mean = equatorialCoordPrecession(J2000_JD.days, julian_date, ra, dec)
    eci = nutationMatrix(julian_date).dot(np.array(raDec2ECI(ra_mean, dec_mean)))

    return eci2RaDec(eci)



def equatorialCoordDateToJ2000(julian_date, ra, dec):
    """ Convert right ascension and declination on the true equator and equinox of date, the frame of WMPL's
        ECI coordinates, to J2000, by removing the nutation and then precessing. The inverse of
        equatorialCoordJ2000ToDate.

    Arguments:
        julian_date: [float] Julian date of the epoch of date.
        ra: [float] Right ascension of date (radians).
        dec: [float] Declination of date (radians).

    Return:
        (ra, dec): [tuple of floats] J2000 right ascension and declination (radians).
    """

    # Remove the nutation to get to the mean equator and equinox of date, then precess to J2000
    eci = nutationMatrix(julian_date).T.dot(np.array(raDec2ECI(ra, dec)))
    ra_mean, dec_mean = eci2RaDec(eci)

    return equatorialCoordPrecession(julian_date, J2000_JD.days, ra_mean, dec_mean)


# Vectorize the conversions, so ra, dec and the Julian date can be passed as numpy arrays
equatorialCoordJ2000ToDate_vect = np.vectorize(equatorialCoordJ2000ToDate)
equatorialCoordDateToJ2000_vect = np.vectorize(equatorialCoordDateToJ2000)



def eciJ2000ToDate(julian_date, eci):
    """ Convert J2000 ECI coordinates to the true equator and equinox of date, the frame of WMPL's ECI
        coordinates.

    Arguments:
        julian_date: [float] Julian date of the epoch of date.
        eci: [ndarray] J2000 ECI coordinates.

    Return:
        [ndarray] ECI coordinates of date, in the same units.
    """

    ra, dec = equatorialCoordJ2000ToDate(julian_date, *eci2RaDec(eci))

    return vectMag(eci)*np.array(raDec2ECI(ra, dec))



def eciDateToJ2000(julian_date, eci):
    """ Convert ECI coordinates on the true equator and equinox of date, the frame of WMPL's ECI
        coordinates, to J2000. The inverse of eciJ2000ToDate.

    Arguments:
        julian_date: [float] Julian date of the epoch of date.
        eci: [ndarray] ECI coordinates of date.

    Return:
        [ndarray] J2000 ECI coordinates, in the same units.
    """

    ra, dec = equatorialCoordDateToJ2000(julian_date, *eci2RaDec(eci))

    return vectMag(eci)*np.array(raDec2ECI(ra, dec))



def eclipticRectangularPrecession(start_jd, end_jd, x, y, z):
    """ Precess ecliptic rectangular coordinates from one epoch to the other.

        Source: Jean Meeus, Astronomical Algorithms, p. 137

    Arguments:
        start_jd: [float] Julian date of the equinox of the given coordinates (dynamical time).
        end_jd: [float] Julian date of the equinox of the returned coordinates (dynamical time).
        x: [float or ndarray] X component in the ecliptic frame of start_jd.
        y: [float or ndarray] Y component.
        z: [float or ndarray] Z component.

    Return:
        (x, y, z): [tuple of floats or ndarrays] Components in the ecliptic frame of end_jd, in the units of
            the input.
    """

    # Centuries from J2000 to the starting epoch, and from the starting to the final epoch
    T = (start_jd - J2000_JD.days)/36525.0
    t = (end_jd - start_jd)/36525.0

    eta = np.pi/180.0/3600.0*((47.0029 - 0.06603*T + 0.000598*(T**2))*t + (-0.03302 + 0.000598*T)*(t**2) 
        + 0.000060*(t**3))

    pi  = np.pi/180.0/3600.0*(174.876384*3600.0 + 3289.4789*T + 0.60622*(T**2) - (869.8089 + 0.50491*T)*t 
        + 0.03536*(t**2))

    p   = np.pi/180.0/3600.0*((5029.0966 + 2.22226*T - 0.000042*T*T)*t + (1.11113 - 0.000042*T)*(t**2) 
        - 0.000006*(t**3))

    R = np.hypot(z, np.hypot(y, x))
    B = np.arctan2(z, np.hypot(y, x))
    L = np.arctan2(y, x)

    a = np.cos(eta)*np.cos(B)*np.sin(pi - L) - np.sin(eta)*np.sin(B)
    b = np.cos(B)*np.cos(pi - L)
    c = np.cos(eta)*np.sin(B) + np.sin(eta)*np.cos(B)*np.sin(pi - L)

    L = p + pi - np.arctan2(a, b)
    B = np.arctan2(c, np.hypot(a, b))

    x = R*np.cos(B)*np.cos(L)
    y = R*np.cos(B)*np.sin(L)
    z = R*np.sin(B)

    return x, y, z




##################



def eciToEcef(julian_date, pos, vel=None):
    """ Convert a position and optionally a velocity from the ECI frame of date of WMPL (true equator and
        equinox of date) to the Earth-fixed frame, rotating by the apparent sidereal time.

    Arguments:
        julian_date: [float] Julian date.
        pos: [ndarray] ECI position, any unit.

    Keyword arguments:
        vel: [ndarray] Inertial ECI velocity, in the unit of the position per second. None by default.

    Return:
        (pos_ecef, vel_ecef): [ndarray] Earth-fixed position, and the velocity relative to the rotating Earth
            (None if no velocity is given).
    """

    _, gst = jd2LST(julian_date, 0)
    rot = rotationMatrixZ(np.radians(gst))

    pos_ecef = rot.dot(np.asarray(pos, dtype=float))

    vel_ecef = None
    if vel is not None:

        # Remove the motion of the rotating frame
        vel_ecef = rot.dot(np.asarray(vel, dtype=float)) - EARTH.ROTATION_RATE*np.array([-pos_ecef[1], \
            pos_ecef[0], 0.0])

    return pos_ecef, vel_ecef



def latLon2UnitECEF(lat, lon):
    """ Unit vector of a point on the WGS84 ellipsoid in the Earth-fixed frame.

    Arguments:
        lat: [float] Latitude (rad).
        lon: [float] Longitude (rad).

    Return:
        [ndarray] Unit vector.
    """

    pos = np.array(latLonAlt2ECEF(lat, lon, 0.0))

    return pos/np.linalg.norm(pos)



def geodeticHeight(pos):
    """ Compute the height above the WGS84 ellipsoid of positions in an Earth-centred frame with the z axis
        along the rotation axis of the Earth. The height does not depend on the rotation about that axis, so
        both the Earth-fixed frame and the inertial frame of date can be used.

    Arguments:
        pos: [ndarray] Positions (km), shape (3,) or (N, 3).

    Return:
        [float or ndarray] Heights above the ellipsoid (km).
    """

    pos = np.asarray(pos, dtype=float)

    # WGS84 radii (km)
    r_eq = EARTH.EQUATORIAL_RADIUS/1000.0
    r_pol = EARTH.POLAR_RADIUS/1000.0
    e2 = 1.0 - (r_pol/r_eq)**2

    p = np.hypot(pos[..., 0], pos[..., 1])
    z = pos[..., 2]

    # Bowring's method, accurate to well below a metre for heights up to the Moon
    ep2 = (r_eq**2 - r_pol**2)/r_pol**2
    theta = np.arctan2(z*r_eq, p*r_pol)
    lat = np.arctan2(z + ep2*r_pol*np.sin(theta)**3, p - e2*r_eq*np.cos(theta)**3)

    sin_lat = np.sin(lat)
    n_rad = r_eq/np.sqrt(1.0 - e2*sin_lat**2)

    # Use the polar form near the poles, where cos(lat) is close to zero
    cos_lat = np.cos(lat)
    near_pole = np.abs(cos_lat) < 1e-6

    return np.where(near_pole, np.abs(z) - r_pol, p/np.where(near_pole, 1.0, cos_lat) - n_rad)



def geodeticHeightScalar(x, y, z):
    """ Compute the height above the WGS84 ellipsoid of one position, faster than geodeticHeight() for a
        single position.

    Arguments:
        x: [float] X coordinate (km).
        y: [float] Y coordinate (km).
        z: [float] Z coordinate (km).

    Return:
        [float] Height above the ellipsoid (km).
    """

    # WGS84 radii (km)
    r_eq = EARTH.EQUATORIAL_RADIUS/1000.0
    r_pol = EARTH.POLAR_RADIUS/1000.0
    e2 = 1.0 - (r_pol/r_eq)**2

    p = math.hypot(x, y)
    ep2 = (r_eq**2 - r_pol**2)/r_pol**2
    theta = math.atan2(z*r_eq, p*r_pol)
    lat = math.atan2(z + ep2*r_pol*math.sin(theta)**3, p - e2*r_eq*math.cos(theta)**3)

    cos_lat = math.cos(lat)
    if abs(cos_lat) < 1e-6:
        return abs(z) - r_pol

    return p/cos_lat - r_eq/math.sqrt(1.0 - e2*math.sin(lat)**2)



def eci2Synodic(positions, body_pos, body_vel):
    """ Convert positions to the frame which rotates with a body orbiting the centre of the frame, as the Moon
        around the Earth, scaled by the distance of the body, so the body is always at (1, 0).

    Arguments:
        positions: [ndarray] Positions relative to the centre (any unit), shape (N, 3).
        body_pos: [ndarray] Positions of the body at the same times (same unit), shape (N, 3).
        body_vel: [ndarray] Velocities of the body, or any vectors along its motion, shape (N, 3).

    Return:
        (x, y): [ndarray] Coordinates toward the body and ahead of it in its orbit (distances of the body).
    """

    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    body_pos = np.atleast_2d(np.asarray(body_pos, dtype=float))
    body_vel = np.atleast_2d(np.asarray(body_vel, dtype=float))

    dist = np.linalg.norm(body_pos, axis=1)
    x_hat = body_pos/dist[:, None]
    z_hat = np.cross(body_pos, body_vel)
    z_hat /= np.linalg.norm(z_hat, axis=1)[:, None]
    y_hat = np.cross(z_hat, x_hat)

    return np.sum(positions*x_hat, axis=1)/dist, np.sum(positions*y_hat, axis=1)/dist



if __name__ == "__main__":

    # TEST

    print('Date -> JD -> Date')
    jd = date2JD(2016, 9, 29, 6, 29, 45, millisecond=452.127, UT_corr=2)
    print('JD:', jd)
    print('Date:', jd2Date(jd, UT_corr=2))


    print('JD -> Unix timestamp -> JD')
    unix_time = jd2UnixTime(jd)
    print('Unix time:', unix_time)
    print('JD:', unixTime2JD(int(unix_time), 1e6*(unix_time - int(unix_time))))
    #


    # Test ECEF functions
    print('Geo -> ECEF -> Geo test')
    lat, lon, h = np.radians(18.5), np.radians(45.3), 90
    print('LLA:', lat, lon, h)
    x, y, z = latLonAlt2ECEF(lat, lon, h)
    print('ECEF:', x, y, z)
    print('LLA:', ecef2LatLonAlt(x, y, z))


    x, y, z = geo2Cartesian(lat, lon, h, jd)
    print('ECI:', x, y, z)

    # x_ej, y_ej, z_ej = geo2Cartesian_NEW(lat, lon, h, jd)
    # print('ECI clark:', x_ej, y_ej, z_ej)

    print('LLA:', cartesian2Geo(jd, x, y, z))


    # SPE 9 meteor burster
    ra = np.radians(47.98)
    dec = np.radians(+39.35)
    jd = date2JD(2016, 9, 9, 23, 6, 59)

    print()
    print('Ecliptic test:')
    # Test RA/Dec to/from ecliptic conversions
    print("RA:", np.degrees(ra))
    print("Dec:", np.degrees(dec))
    L, B = raDec2Ecliptic(jd, ra, dec)
    print('L:', np.degrees(L))
    print('B:', np.degrees(B))

    ra, dec = ecliptic2RaDec(jd, L, B)
    print('RA back:', np.degrees(ra))
    print('Dec back:', np.degrees(dec))
    print()


    jd = date2JD(2011, 2, 4, 23, 20, 42)
    print('JD: {:.12f}'.format(jd))
    print(jd2LST(jd,  18.41805))


    # Precess back and forth test
    print('RA, Dec:', np.degrees(ra), np.degrees(dec))
    ra_prec, dec_prec = equatorialCoordPrecession(jd, J2000_JD.days, ra, dec)
    print('RA, Dec precessed:', np.degrees(ra_prec), np.degrees(dec_prec))
    ra_prec_back, dec_prec_back = equatorialCoordPrecession(J2000_JD.days, jd, ra_prec, dec_prec)
    print('RA, Dec precessed back:', np.degrees(ra_prec_back), np.degrees(dec_prec_back))


    # Ra/Dec -> Alt/az -> Ra/Dec test
    print('Ra/Dec -> Alt/az -> Ra/Dec test')
    print(np.degrees(ra), np.degrees(dec), jd, np.degrees(lat), np.degrees(lon))
    azim, elev = raDec2AltAz(ra, dec, jd, lat, lon)
    print('Azim: ', np.degrees(azim), 'elev:', np.degrees(elev))
    ra_back, dec_back = altAz2RADec(azim, elev, jd, lat, lon)
    print(np.degrees(ra_back), np.degrees(dec_back))
    


    ### Corrected heliocentric ecliptic coordinates test (Tsuchiya et al. 2017) example ###
    from jplephem.spk import SPK

    ## EXAMPLE 1
    # jd = date2JD(2008, 11, 1, 13, 33, 38)
    # v_g = 13.52
    # L_g = np.radians(10.13)
    # B_g = np.radians(-10.87)

    # # Values from Tsuchiya paper:
    # # Lh: 327.63
    # # Bh: -3.79
    # # vh: 38.53
    #############


    ## EXAMPLE 2
    jd = date2JD(2008, 11, 14, 15, 8, 3)
    v_g = 9.43
    L_g = np.radians(350.43)
    B_g = np.radians(3.38)

    # Values from Tsuchiya paper:
    # Lh: 329.61
    # Bh: 0.82
    # vh: 38.71
    ###########
    
    # Load the JPL ephemerids data
    jpl_ephem_data = SPK.open(config.jpl_ephem_file)
    
    # Get the position of the Earth (km) and its velocity (km/s) at the given Julian date (J2000 epoch)
    # The position is given in the ecliptic coordinates, origin of the coordinate system is in the Solar 
    # system barycentre
    earth_pos, earth_vel = wmpl.Utils.Earth.calcEarthRectangularCoordJPL(jd, jpl_ephem_data)

    # Calculate corrected heliocentrc coordinates
    L_h, B_h, met_v_h = correctedEclipticCoord(L_g, B_g, v_g, earth_vel)


    print('Lh:', np.degrees(L_h))
    print('Bh:', np.degrees(B_h))
    print('Vh:', vectMag(met_v_h))

    print()

    jd = 2455843.314521576278
    print('JD: {:.10f}'.format(jd))
    print('JDdyn: {:.10f}'.format(jd2DynamicalTimeJD(jd)))

    ###########
