""" General mathematical conversions, linear algebra functions, and geometrical functions. 

"""

from __future__ import division, print_function, absolute_import

import datetime

import numpy as np
import scipy.linalg
import scipy.stats
import scipy.spatial
import scipy.optimize

try:
    # If Numba is available, use the jit decorator with specified options
    from numba import njit

except ImportError:
    # If Numba is not available, define a no-op decorator that just returns the function unchanged
    def njit(func, *args, **kwargs):
        return func


# Correlated fractions of the variance of the noise and correlation times (s) which correlatedNoise() compares
NOISE_FRACTIONS = (0.0, 0.25, 0.5, 0.7, 0.85, 0.95)
NOISE_TIMES = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


### BASIC FUNCTIONS ###
##############################################################################################################


def lineFunc(x, m, k):
    """A line function.

    Arguments:
        x: [float] Independent variable.
        m: [float] Slope.
        k: [float] Intercept.

    Return:
        y: [float] Line evaluation.
    """

    return m * x + k


##############################################################################################################


### VECTORS ###
##############################################################################################################

@njit
def vectNorm(vect):
    """Convert a given vector to a unit vector."""

    return vect/vectMag(vect)


@njit
def vectMag(vect):
    """Calculate the magnitude of the given vector."""

    return np.linalg.norm(vect)


def rotateVector(vect, axis, theta):
    """Rotate vector around the given axis by a given angle.

    Arguments:
        vect: [3 element ndarray] vector to be rotated
        axis: [3 element ndarray] axis of rotation
        theta: [float] angle of rotation (radians)

    Return:
        [3 element ndarray] rotated vector

    """

    rot_M = scipy.linalg.expm(np.cross(np.eye(3), axis/vectMag(axis)*theta))

    return np.dot(rot_M, vect)


def rotatePoint(origin, point, angle):
    """
    Rotate a point counterclockwise by a given angle around a given origin.

    The angle should be given in radians.

    Source: http://stackoverflow.com/questions/34372480/rotate-point-about-another-point-in-degrees-python

    Arguments:
        origin: [tuple of floats] (x, y) pair of Cartesian coordinates of the origin
        point: [tuple of floats] (x, y) pair of Cartesian coordinates of the point
        angle: [float] angle of rotation in radians

    Return:
        (qx, qy): [tuple of floats] Cartesian coordinates of the rotated point
    """

    ox, oy = origin
    px, py = point

    qx = ox + np.cos(angle) * (px - ox) - np.sin(angle) * (py - oy)
    qy = oy + np.sin(angle) * (px - ox) + np.cos(angle) * (py - oy)

    return qx, qy


def getRotMatrix(v1, v2):
    """Generates a rotation matrix which is used to rotate from vector v1 to v2.

    Source: http://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d

    """

    # Rotation vector
    w = np.cross(v1, v2)

    # Check if the vectors are 0, then return I matrix
    if np.sum(np.abs(w)) == 0:
        return np.eye(3)

    w = vectNorm(w)

    # Skew-symmetric cross-product matrix
    w_hat = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

    # Rotation angle
    theta = np.arccos(np.dot(vectNorm(v1), vectNorm(v2)))

    # Construct the rotation matrix
    R = np.eye(3) + w_hat * np.sin(theta) + np.dot(w_hat, w_hat) * (1 - np.cos(theta))

    return R



def rotationMatrixX(angle):
    """ Rotation matrix of the coordinate frame about the X axis.

    Arguments:
        angle: [float] Angle of rotation of the frame (radians).

    Return:
        [3x3 ndarray] Rotation matrix, applied to column vectors.
    """

    c, s = np.cos(angle), np.sin(angle)

    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])



def rotationMatrixZ(angle):
    """ Rotation matrix of the coordinate frame about the Z axis.

    Arguments:
        angle: [float] Angle of rotation of the frame (radians).

    Return:
        [3x3 ndarray] Rotation matrix, applied to column vectors.
    """

    c, s = np.cos(angle), np.sin(angle)

    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])



def angleBetweenVectors(a, b):
    """Compute the angle between two vectors.

    Arguments:
        a: [ndarray] First vector.
        b: [ndarray] Second vector.

    Return:
        [float] Angle between a and b (radians).
    """

    # Clip the cosine, which can be slightly above 1 for parallel vectors due to rounding
    return np.arccos(np.clip(np.dot(a, b) / (vectMag(a) * vectMag(b)), -1.0, 1.0))


def vectorFromPointDirectionAndAngle(pos, dir_hat, angle):
    """Compute a new vector given an initial position, direction and and angle between the initial and the
    final position.

    See link for a detailed explanation:
    https://math.stackexchange.com/questions/3297191/finding-the-direction-vector-magnitude-from-position-and-angle

    Arguments:
        pos: [ndarray] Initial position vector.
        dir_path: [ndarray] Direction unit vector.
        angle: [float] Angle between the initial and the final position vectors (radians).

    Return:
        [ndarray] Final position vector.
    """

    dir_hat = vectNorm(dir_hat)

    # Compute the scalar which will scale the unit direction vector
    beta = np.arccos(np.dot(dir_hat, pos) / vectMag(pos)) - angle
    k = vectMag(pos) * np.sin(angle) / np.sin(beta)

    return pos + k * dir_hat


##############################################################################################################


### POLAR/ANGULAR FUNCTIONS ###
##############################################################################################################


def meanAngle(angles):
    """Calculate the mean angle from a list of angles.

    Arguments:
        angles: [list of floats] A list of angles (in radians) used to calculate their mean value.

    Return:
        [float] Mean value of the given angles (in radians).
    """

    angles = np.array(angles)

    return np.arctan2(np.sum(np.sin(angles)), np.sum(np.cos(angles)))


def circPercentile(data, percentile, q0=None):
    """Compute percentiles of angles.

    Source: https://github.com/circstat/pycircstat/blob/53d2efdf54c394fd9ecff8d47eaae165c1458fb0/pycircstat/descriptive.py#L375

    Arguments:
        data: [array-like] Angles in radians, in any range (e.g. 0 to 2 pi or -pi to pi).
        percentile: [float] Percentile in the [0, 100] range.

    Keyword arguments:
        q0: [float] Value of the 0 percentile. None by default, in which case it will be automatically
            determined, respecting the 0/360 discontinuity.

    Return:
        [float] Value of the percentile.

    """

    data = np.array(data)

    if q0 is None:

        # Wrap the angles to 0-360, so angles from -180 to 180 (e.g. longitudes) are also taken, in double
        #   precision so the order of the samples is kept
        data = data.astype(np.float64)%(2*np.pi)

        # Without a value for every sample (e.g. the anomalies of a hyperbolic orbit), the percentile is NaN
        if np.any(np.isnan(data)):
            return np.nan

        # If the data is on the 0/360 discontinuity, adjust the 0th percentile
        if np.abs(np.min(data) - np.max(data)) > np.pi:
            q0 = np.min(data[data > np.pi])

        # If the data is not on the 0/360 break
        else:
            q0 = np.min(data)

    # Normalize the data
    data = (data - q0) % (2 * np.pi)

    # Compute the angular percentile
    return (np.percentile(data, percentile) + q0) % (2 * np.pi)


def normalizeAngleWrap(arr):
    """Given an array with angles which possibly have values close to 0 and 360, normalize all angles
        to 0 (i.e. values > 180 will be negative).

    Arguments:
        arr: [ndarray] Array of angles (radians).


    Return:
        arr: [ndarray] Normalized array of angles (radians).

    """

    min_ang = np.min(arr)
    max_ang = np.max(arr)

    # Check if the data was wrapped
    if abs(max_ang - min_ang) >= np.pi:
        arr = np.array(arr)

        # Subtract 360 from large angles
        arr[arr >= np.pi] -= 2 * np.pi

    return arr


def cartesianToPolar(x, y, z):
    """Converts 3D cartesian coordinates to polar coordinates.

    Arguments:
        x: [float] Px coordinate.
        y: [float] Py coordinate.
        z: [float] Pz coordinate.

    Return:
        (theta, phi): [float] Polar angles in radians (inclination, azimuth).

    """

    theta = np.arccos(z)
    phi = np.arctan2(y, x)

    return theta, phi


def polarToCartesian(theta, phi):
    """Converts 3D spherical coordinates to 3D cartesian coordinates.

    Arguments:
        theta: [float] Inclination in radians.
        phi: [float] Azimuth angle in radians.

    Return:
        (x, y, z): [tuple of floats] Coordinates of the point in 3D cartesian coordinates.
    """

    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)

    return x, y, z


def sphericalToCartesian(r, theta, phi):
    """Convert spherical coordinates to cartesian coordinates.

    Arguments:
        r: [float] Radius
        theta: [float] Inclination in radians.
        phi: [float] Azimuth angle in radians.

    Return:
        (x, y, z): [tuple of floats] Coordinates of the point in 3D cartesian coordinates.
    """

    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    return x, y, z


def cartesianToSpherical(x, y, z):
    """Convert cartesian coordinates to spherical coordinates.

    Arguments:
        x: [float]
        y: [float]
        z: [float]

    Return:
        r, theta, phi: [tuple of floats] Spherical coordinates (angles given in radians)
            r - Radius (radians).
            theta - Elevation (radians).
            phi - Azimuth (radians).
    """

    # Radius
    r = np.sqrt(x**2 + y**2 + z**2)

    # Azimuith
    phi = np.arctan2(y, x)

    # Elevation
    theta = np.arccos(z / r)

    return r, theta, phi


def angleBetweenSphericalCoords(phi1, lambda1, phi2, lambda2):
    """Calculates the angle between two points on a sphere.

    Arguments:
        phi1: [float] Latitude 1 (radians).
        lambda1: [float] Longitude 1 (radians).
        phi2: [float] Latitude 2 (radians).
        lambda2: [float] Longitude 2 (radians).

    Return:
        [float] Angle between two coordinates (radians).
    """

    # Compute the cosine of the angle
    cos_angle = (np.sin(phi1)*np.sin(phi2) + np.cos(phi1)*np.cos(phi2)*np.cos(lambda2 - lambda1))

    # Clamp the value to the valid range of arccos
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # Return the angle in radians
    return np.arccos(cos_angle)


@np.vectorize
def sphericalPointFromHeadingAndDistance(phi, lam, heading, distance):
    """Given RA and Dec, a heading and angular distance, compute coordinates of the point.

    Arguments:
        phi: [float] Latitude (radians).
        lam: [float] Longitude (radians).
        heading: [float] Heading +E of due N in degrees (radians).
        distance: [float] Distance (radians).

    Return:
        phi_new, lam_new: [float] Coordinates of the new point (radians)

    """

    # Compute the new declination
    phi_new = np.arcsin(
        np.sin(phi) * np.cos(distance)
        + np.cos(phi) * np.sin(distance) * np.cos(heading)
    )

    # Handle poles and compute right ascension
    if np.cos(phi_new) == 0:
        lam_new = lam

    else:
        lam_new = (
            lam
            - np.arcsin(np.sin(heading) * np.sin(distance) / np.cos(phi_new))
            + np.pi
        ) % (2 * np.pi) - np.pi

    return phi_new, lam_new % (2 * np.pi)


def isAngleBetween(left, ang, right):
    """Checks if ang is between the angle on the left and right.

    Arguments:
        left: [float] Left (counter-clockwise) angle (radians).
        ang: [float] Angle to check (radians),
        right: [float] Right (clockwise) angle (radiant).

    Return:
        [bool] True if the angle is in between, false otherwise.
    """

    if right - left < 0:
        right = right - left + 2 * np.pi
    else:
        right = right - left

    if ang - left < 0:
        ang = ang - left + 2 * np.pi
    else:
        ang = ang - left

    return ang < right


##############################################################################################################


### 3D FUNCTIONS ###
##############################################################################################################

@njit
def findClosestPoints(P, u, Q, v):
    """Calculate coordinates of closest point of approach (CPA) between lines of sight (LoS) of two
        observers.

        Source: http://geomalgorithms.com/a07-_distance.html

    Arguments:
        P: [3 element vector] position coordinates of the 1st observer
        u: [3 element vector] 1st observer's direction vector
        Q: [3 element vector] position coordinates of the 2nd observer
        v: [3 element vector] 2nd observer's direction vector

    Return:
        S: [3 element vector] point on the 1st observer's LoS closest to the 2nd observer's LoS
        T: [3 element vector] point on the 2nd observer's LoS closest to the 1st observer's LoS
        d: [float] distance between r1 and r2

    """

    # Calculate the difference in position between the observers
    w = P - Q

    # Calculate cosines of angles between various vectors
    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)

    # Calculate the denominator
    denom = (a*c - b**2)

    # Check if the denominator is close to zero, meaning the lines are parallel
    # In that case, return NaNs as the closest points cannot be calculated
    if np.abs(denom) < 1e-10:
        return np.array([np.inf, np.inf, np.inf]), np.array([np.inf, np.inf, np.inf]), np.inf

    sc = (b*e - c*d)/denom
    tc = (a*e - b*d)/denom

    # Point on the 1st observer's line of sight closest to the LoS of the 2nd observer
    S = P + u*sc

    # Point on the 2nd observer's line of sight closest to the LoS of the 1st observer
    T = Q + v*tc

    # Calculate the distance between S and T
    d = np.linalg.norm(S - T)

    return S, T, d


def findClosestPoints_vect(P, u, Q, v):
    """ Calculate the closest points of approach between pairs of lines, as findClosestPoints does for one
        pair. Each argument is either one vector, used for all pairs, or an array with one vector per row.

    Arguments:
        P: [ndarray] Points on the 1st lines.
        u: [ndarray] Direction vectors of the 1st lines.
        Q: [ndarray] Points on the 2nd lines.
        v: [ndarray] Direction vectors of the 2nd lines.

    Return:
        (S, T, d):
            - S: [ndarray] Points on the 1st lines closest to the 2nd lines, one per row.
            - T: [ndarray] Points on the 2nd lines closest to the 1st lines, one per row.
            - d: [ndarray] Distances between the points. The points and the distances of parallel lines are
                infinite.
    """

    # Calculate the difference in position between the points on the lines
    w = P - Q

    # Calculate cosines of angles between various vectors
    a = np.einsum('...j,...j->...', u, u)
    b = np.einsum('...j,...j->...', u, v)
    c = np.einsum('...j,...j->...', v, v)
    d = np.einsum('...j,...j->...', u, w)
    e = np.einsum('...j,...j->...', v, w)

    # Calculate the denominator, close to zero for parallel lines
    denom = a*c - b**2
    parallel = np.atleast_1d(np.abs(denom) < 1e-10)
    denom = np.where(np.abs(denom) < 1e-10, 1.0, denom)

    # Points on the lines closest to the other lines
    S = np.atleast_2d(P + u*np.reshape((b*e - c*d)/denom, (-1, 1)))
    T = np.atleast_2d(Q + v*np.reshape((a*e - b*d)/denom, (-1, 1)))

    # Calculate the distances between the points
    dist = np.linalg.norm(S - T, axis=1)

    # Return infinite points and distances for parallel lines
    S[parallel] = np.inf
    T[parallel] = np.inf
    dist[parallel] = np.inf

    return S, T, dist


def lineAndSphereIntersections(centre, radius, origin, direction):
    """Finds intersections between a sphere of given radius and coordinates of the centre and a line
        defined by an origin and a direction vector.

    Source: http://www.lighthouse3d.com/tutorials/maths/ray-sphere-intersection/

    Argument:
        centre: [3 element ndarray] Coordinates of the centre of the sphere.
        radius: [float] Radius of the sphere.
        origin: [3 element ndarray] Coordinates of the origin of the line.
        direction: [3 element ndarray] 3D direction vector of the line

    Return:
        [list] A list of intersections, every intersections is a 3 element ndarray.
    """

    intersection_list = []

    # Make sure the direction is a unit vector
    direction = vectNorm(direction)

    # Vector pointing from the origin of the line to the centre of the sphere
    v = centre - origin

    # Projection of the centre on the line
    pc = origin + np.dot(direction, v) / vectMag(direction) * direction

    # No solutions
    if vectMag(centre - pc) > radius:
        # No intersection
        return intersection_list

    # Check if the line is only skimming the sphere
    elif vectMag(centre - pc) == radius:
        intersection_list.append(pc)

        return intersection_list

    # There are 2 solutions
    else:
        # Check if the sphere is behind the origin
        if np.dot(v, direction) < 0:
            # Distance from the projection to the intersection
            dist = np.sqrt(radius**2 - vectMag(pc - centre) ** 2)

            # Intersection at the front
            dil = dist - vectMag(pc - origin)
            intersection = origin + direction * dil

            intersection_list.append(intersection)

            # Intersection at the back
            dil = dist + vectMag(pc - origin)
            intersection = origin - direction * dil

            intersection_list.append(intersection)

            return intersection_list

        # If the sphere is in front of the origin
        else:
            # Distance from the projection to the intersection
            dist = np.sqrt(radius**2 - vectMag(pc - centre) ** 2)

            # Intersection at the front
            dil = vectMag(pc - origin) - dist
            intersection = origin + direction * dil

            intersection_list.append(intersection)

            # Intersection at the back
            dil = vectMag(pc - origin) + dist
            intersection = origin + direction * dil

            intersection_list.append(intersection)

            return intersection_list


def pointInsidePolygon(x, y, poly):
    """Checks if the given point (x, y) is inside a polygon.

    Source: http://www.ariel.com.au/a/python-point-int-poly.html

    Arguments:
        x: [float] point x coordinate
        y: [float] point y coordinate
        poly: [2D list] a list of (x, y) pairs which are vertices of a polygon

    Return:
        inside: [bool] True if point inside the polygon, False otherwise
    """

    n = len(poly)
    inside = False

    p1x, p1y = poly[0]

    for i in range(n + 1):
        p2x, p2y = poly[i % n]

        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x

                    if p1x == p2x or x <= xinters:
                        inside = not inside

        p1x, p1y = p2x, p2y

    return inside


def pointInsideConvexHull(hull_vertices, point):
    """Checks whether the given point is inside the 3D hull defined by given vertices.

    Arguments:
        hull_vertices: [2D ndarray] 2D numpy array containing 3D coordinates (x, y, z) of hull vertices.
        point: [ndarray] (x, y, z) coordinates of the test point.

    Return:
        [bool]: True if point is inside the hull, False otherwise.

    """

    # Create a convex hull from the given hull vertices
    hull = scipy.spatial.ConvexHull(hull_vertices)

    # Create a new hull by adding the point we are checking
    new_hull = scipy.spatial.ConvexHull(np.concatenate((hull.points, [point])))

    # Check if the veretices have remained the same
    if np.array_equal(new_hull.vertices, hull.vertices):
        return True

    return False


def samplePointsFromHull(hull_vertices, n_points):
    """Randomly samples points inside the given convex hull.

    Arguments:
        hull_vertices: [2D ndarray] 2D numpy array containing 3D coordinates (x, y, z) of hull vertices.
        n_points: [int] Number of points to sample from the hull.

    Return:
        samples_hull: [list] A list of points sampled from the hull.
    """

    # Find a rectangular cuboid which envelops the given hull
    min_point = np.array([np.inf, np.inf, np.inf])
    max_point = np.array([-np.inf, -np.inf, -np.inf])

    for vert in hull_vertices:
        min_point = np.min([min_point, vert], axis=0)
        max_point = np.max([max_point, vert], axis=0)

    samples_hull = []

    while True:
        # Draw a sample from the rectangular cuboid
        x = np.random.uniform(min_point[0], max_point[0])
        y = np.random.uniform(min_point[1], max_point[1])
        z = np.random.uniform(min_point[2], max_point[2])

        point = np.array([x, y, z])

        # Check if the point is inside the hull
        if pointInsideConvexHull(hull_vertices, point):
            samples_hull.append(point)

        # Check if enough points were samples
        if len(samples_hull) == n_points:
            break

    return np.array(samples_hull)


def estimateHullOverlapRatio(hull1, hull2, niter=200, volume=False):
    """Given two convex hulls, estimate their overlap ratio by randomly generating points inside the first
        and counting how many are inside the other. The ratio between the common and all points is the
        estimate of the overlap ratio.

    Arguments:
        hull1: [list] A list of points in the first convex hull.
        hull2: [list] A list of point in the second convex hull.

    Keyword arguments:
        niter: [int] Number of iterations for generating the points. 200 by default.
        volume: [bool] If True, the common volume between the cameras will be returned instead of the ratio.

    """

    inside_count = 0

    # Randomly generate a point inside the first convex hull
    test_points = samplePointsFromHull(hull1, niter)

    ## TEST
    # inside_points = []
    ###

    # Do niter iterations
    for i in range(niter):
        # Check if the point is inside the other hull
        inside = pointInsideConvexHull(hull2, test_points[i])

        if inside:
            inside_count += 1

            ## TEST
            # inside_points.append(test_points[i])

    ratio = float(inside_count) / niter

    # from mpl_toolkits.mplot3d import Axes3D
    # import matplotlib.pyplot as plt

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')

    # colors = ['g', 'y']
    # for verts, color in zip([hull1, hull2], colors):

    #     hull = scipy.spatial.ConvexHull(verts)

    #     # Plot vertices
    #     ax.plot(verts.T[0], verts.T[1], verts.T[2], c=color)

    #     # Plot edges
    #     for simp in hull.simplices:

    #         # Cycle to the first coordinate
    #         simp = np.append(simp, simp[0])

    #         # Plot the edge
    #         ax.plot(verts[simp, 0], verts[simp, 1], verts[simp, 2], c=color)

    # # Plot convex hull1 vertices
    # #ax.scatter(hull1[:, 0], hull1[:, 1], hull1[:, 2], c='g')

    # # Plot convex hull2 vertices
    # #ax.scatter(hull2[:, 0], hull2[:, 1], hull2[:, 2], c='y')

    # # Plot all points
    # for pt in test_points:

    #     # Plot corner
    #     ax.scatter(*pt, c='b')

    # # Plot points inside both hulls
    # for pt in inside_points:

    #     # Plot corner
    #     ax.scatter(*pt, c='r')

    # # ax.set_xlim([-1, 1])
    # # ax.set_ylim([-1, 1])
    # # ax.set_zlim([-1, 1])
    # plt.show()

    # Return common volume if it was requested
    if volume:
        return ratio * scipy.spatial.ConvexHull(hull1).volume

    # Return ratio otherwise
    else:
        return ratio


##############################################################################################################


def circularInterval(angles, ci):
    """ The confidence interval of angles on one continuous arc: the angles are unwrapped to within pi of
        their circular mean, which puts the cut of the circle opposite the mean, before the percentiles are
        taken, so the lower end is below the upper one.

    Arguments:
        angles: [array-like] Angles (radians).
        ci: [float] Confidence interval, e.g. 95 (%).

    Return:
        (lower, upper): [float] The ends of the interval (radians), within pi of the circular mean.
    """

    angles = np.asarray(angles, dtype=float)
    mean = scipy.stats.circmean(angles)
    unwrapped = mean + (angles - mean + np.pi)%(2*np.pi) - np.pi
    lower, upper = np.percentile(unwrapped, [50 - ci/2.0, 50 + ci/2.0])

    return float(lower), float(upper)



def confidenceInterval(data, ci, angle=False):
    """Compute confidence intervals for the given data.

    Arguments:
        data: [array-like] Input data.
        ci: [float] Confidence interval. E.g. 95%.

    Keyword arguments:
        angle: [bool] Whether the data is an angle or not (radians). False by default.

    Return:
        (lower, upper): [tuple] Lower and upper values in the confidence interval.
    """

    # Compute percentiles, given the confidence interval
    perc_l = 50 - ci / 2
    perc_u = 50 + ci / 2

    # Compute the confidence interval for angular values (radians)
    if angle:
        val_l = circPercentile(data, perc_l)
        val_u = circPercentile(data, perc_u)

    else:
        val_l = np.percentile(data, perc_l)
        val_u = np.percentile(data, perc_u)

    return val_l, val_u


def RMSD(x, weights=None):
    """Root-mean-square deviation of measurements vs. model.

    Arguments:
        x: [ndarray] An array of model and measurement differences.

    Return:
        [float] RMSD
    """

    if weights is None:
        weights = np.ones_like(x)

    return np.sqrt(np.sum(weights * x**2) / np.sum(weights))



def medianStddev(stddev_list, n_samples=100000):
    """ Compute the standard deviation of the median of independent normally distributed values, by
        sampling them. A fixed seed is used, so the result is repeatable and the global random state is not
        changed.

    Arguments:
        stddev_list: [list] Standard deviations of the individual values. Values which are None or not
            finite are taken as exact.

    Keyword arguments:
        n_samples: [int] Number of samples. 100000 by default.

    Return:
        [float] Standard deviation of the median.
    """

    # Take values without a valid standard deviation as exact
    stddev_list = np.array([sd if ((sd is not None) and np.isfinite(sd)) else 0.0 for sd in stddev_list])

    if len(stddev_list) == 0:
        return 0.0

    # Sample the values and compute the spread of their median
    rng = np.random.RandomState(0)
    samples = rng.normal(0, 1, (n_samples, len(stddev_list)))*stddev_list

    return np.std(np.median(samples, axis=1))



def weightedMedian(x, weights):
    """ Compute the weighted median, the value which minimizes the weighted sum of absolute deviations.

    Arguments:
        x: [ndarray] Values.
        weights: [ndarray] Non-negative weights of the values.

    Return:
        [float] Weighted median. If the weights of the values on both sides of a value are equal, it is the
            mean of the two middle values.
    """

    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    # Sort the values and accumulate their weights
    sort_ind = np.argsort(x)
    x = x[sort_ind]
    weights_cum = np.cumsum(weights[sort_ind])
    weight_half = 0.5*weights_cum[-1]

    # Take the first value at which the accumulated weight reaches one half
    i = np.searchsorted(weights_cum, weight_half)

    # Take the mean with the next value if the weights are split exactly at this value
    if np.isclose(weights_cum[i], weight_half) and (i + 1 < len(x)):
        return 0.5*(x[i] + x[i + 1])

    return x[i]



def weightedQuantiles(x, weights, quantiles):
    """ Compute quantiles of weighted values. They are interpolated linearly, so that equal weights give the
        same values as the 'hazen' method of numpy.quantile.

    Arguments:
        x: [ndarray] Values.
        weights: [ndarray] Non-negative weights of the values, at least one of which is above zero.
        quantiles: [ndarray] The quantiles, from 0 to 1.

    Return:
        [ndarray] Values of the quantiles.
    """

    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    # Values without a weight would change the interpolation
    x, weights = x[weights > 0], weights[weights > 0]

    # Put every value in the middle of its weight
    sort_ind = np.argsort(x)
    weights = weights[sort_ind]
    positions = (np.cumsum(weights) - 0.5*weights)/np.sum(weights)

    return np.interp(quantiles, positions, x[sort_ind])



def integratedAutocorrTime(data, max_lag=None):
    """ Compute the integrated autocorrelation time of a series, 1 plus twice the sum of its
        autocorrelations at the lags 1, 2, ... up to the first one which is not positive. It is about 1 for
        independent values. For values correlated in time it is the factor by which the variance of their
        mean, and of a parameter fitted to them with a smooth model, exceeds that of independent values.

    Arguments:
        data: [ndarray] Values of the series, in time order.

    Keyword arguments:
        max_lag: [int] The sum runs over the lags below max_lag. A third of the number of values by default.

    Return:
        [float] Integrated autocorrelation time, NaN if all values are the same.
    """

    data = np.asarray(data, dtype=np.float64)
    data = data - np.mean(data)
    variance = np.sum(data**2)

    if variance <= 0:
        return np.nan

    if max_lag is None:
        max_lag = len(data)//3

    # Add the autocorrelations until the first one which is not positive
    tau = 1.0
    for lag in range(1, max_lag):

        rho = np.sum(data[lag:]*data[:-lag])/variance
        if rho <= 0:
            break

        tau += 2*rho

    return tau



def correlatedNoise(t, residuals, series, std_min, derivatives=None, fractions=NOISE_FRACTIONS, \
    corr_times=NOISE_TIMES):
    """ Estimate the noise of one or more series of points from their residuals: the robust scatter of every
        series, and the fraction of its variance which is correlated and the correlation time, which are taken
        to be the same for all series. The correlated part of two points of a series falls exponentially with
        the time between them. The fraction and the time have the largest restricted likelihood, as the fitted
        parameters absorb a part of the correlated noise, which would come out too small and too short.

    Arguments:
        t: [ndarray] Times of the points (s).
        residuals: [ndarray] Residuals of the points.
        series: [ndarray] Number or name of the series of every point.
        std_min: [float] Smallest scatter of a series.

    Keyword arguments:
        derivatives: [ndarray] Derivatives of the residuals by the fitted parameters, one column for each.
            None by default, if they are not known.
        fractions: [list] Correlated fractions of the variance which are compared. NOISE_FRACTIONS by default.
        corr_times: [list] Correlation times which are compared (s). NOISE_TIMES by default.

    Return:
        (std_list, fraction, corr_time, whitening):
            - std_list: [ndarray] Standard deviation of every series, sorted by its number or name.
            - fraction: [float] Correlated fraction of the variance.
            - corr_time: [float] Correlation time (s).
            - whitening: [list] Indices of the points of every series, and the matrix which makes their
                residuals independent and of unit variance.
    """

    groups = [np.where(series == i)[0] for i in np.unique(series)]
    std_list = np.array([1.4826*np.median(np.abs(residuals[ind] - np.median(residuals[ind]))) \
        for ind in groups])

    # Give the median scatter to the series with too few points for one, and at least the smallest one to all
    few = np.array([len(ind) < 5 for ind in groups])
    if np.any(few) and not np.all(few):
        std_list[few] = np.median(std_list[~few])
    std_list = np.maximum(std_list, std_min)

    residuals = np.copy(residuals)
    for ind, std in zip(groups, std_list):
        residuals[ind] = np.clip(residuals[ind], -4*std, 4*std)

    # Leave out the parameters with no effect, as the length of a jump with no growth
    n_dof = len(residuals)
    if derivatives is not None:
        derivatives = derivatives[:, np.any(derivatives != 0, axis=0)]
        n_dof = max(n_dof - derivatives.shape[1], 1)

    best = None
    for fraction in fractions:
        for corr_time in corr_times:

            log_like = 0.0
            whitening = []
            for ind, std in zip(groups, std_list):
                time_diff = np.abs(t[ind][:, None] - t[ind][None, :])
                chol = np.linalg.cholesky((1 - fraction)*np.eye(len(ind)) \
                    + fraction*np.exp(-time_diff/corr_time))
                log_like -= np.sum(np.log(np.diag(chol)))
                whitening.append((ind, np.linalg.inv(chol)/std))

            # Leave the part of the residuals which the parameters cannot absorb
            res_white = whitenSeries(residuals, whitening)
            if derivatives is not None:
                q, r = np.linalg.qr(whitenSeries(derivatives, whitening))
                res_white = res_white - q.dot(q.T.dot(res_white))
                log_like -= np.sum(np.log(np.maximum(np.abs(np.diag(r)), 1e-300)))

            scale = np.sqrt(max(np.sum(res_white**2)/n_dof, 1e-12))
            log_like -= n_dof*np.log(scale)

            if (best is None) or (log_like > best[0]):
                best = (log_like, fraction, corr_time, scale, whitening)

    _, fraction, corr_time, scale, whitening = best

    return std_list*scale, fraction, corr_time, [(ind, matrix/scale) for ind, matrix in whitening]



def whitenSeries(values, whitening):
    """ Make the residuals of one or more series of points, or every column of their derivatives, independent
        and of unit variance.

    Arguments:
        values: [ndarray] Residuals of the points, or their derivatives with one row for every point.
        whitening: [list] Indices of the points and matrix of every series, from correlatedNoise().

    Return:
        [ndarray] The whitened values.
    """

    whitened = np.empty_like(values)
    for ind, matrix in whitening:
        whitened[ind] = matrix.dot(values[ind])

    return whitened



def jackknifeInterval(estimate, estimates_without, ci=95.0):
    """ Jackknife interval of an estimate from its values with every sample left out in turn, the estimate
        +/- t*sigma, with sigma = sqrt((n - 1)/n*sum((x_i - x_mean)**2)) the jackknife standard error of the n
        values x_i and t the quantile of Student's t distribution with n - 1 degrees of freedom. For the mean
        of a sample it is the Student's t interval of the mean.

    Arguments:
        estimate: [float] Estimate from all samples.
        estimates_without: [ndarray] Estimate without every sample in turn.

    Keyword arguments:
        ci: [float] Confidence level of the interval (percent). 95 by default.

    Return:
        (lower, upper): [tuple of floats] Limits of the interval, NaN with fewer than two values.
    """

    estimates_without = np.asarray(estimates_without, dtype=np.float64)
    n = len(estimates_without)

    if n < 2:
        return np.nan, np.nan

    sigma = np.sqrt((n - 1)/n*np.sum((estimates_without - np.mean(estimates_without))**2))
    half_width = scipy.stats.t.ppf(0.5 + ci/200.0, n - 1)*sigma

    return estimate - half_width, estimate + half_width



def mergeClosePoints(x_array, y_array, delta, x_datetime=False, method="avg"):
    """Finds if points have similar sample values on the independent axis x (if they are within delta) and
        averages all y values.

    Arguments:
        x_array: [list] A list of x values (must be of the same length as y_array!).
        y_array: [list] A list of y values (must be of the same length as x_array!).
        delta: [float] Threshold distance between two points in x to merge them. Can be sampling of data (e.g.
            half the fps).

    Keyword arguments:
        x_datatime: [bool] Should be True if X is an array of datetime objects. False by default.
        method: [str] Method of merging: "avg", "max", or "min". "avg" is set by default.

    Return:
        x_final, y_final: [tuple of lists] Processed x and y arrays.

    """

    x_final = []
    y_final = []
    skip = 0

    # Step through all x values
    for i, x in enumerate(x_array):
        if skip > 0:
            skip -= 1
            continue

        # Calculate the difference between this point and all others
        diff = np.abs(x_array - x)

        # Convert the difference to seconds if X array elements are datetime
        if x_datetime:
            diff_iter = (time_diff.total_seconds() for time_diff in diff)
            diff = np.fromiter(diff_iter, np.float64, count=len(diff))

        # Count the number of close points to this element
        count = np.count_nonzero(diff < delta)

        # If there are more than one, average them and put them to the list
        if count > 1:
            skip += count - 1

            # Choose either to take the mean, max, or min of the points in the window
            if method.lower() == "max":
                y = np.max(y_array[i: i + count])

            elif method.lower() == "min":
                y = np.min(y_array[i: i + count])

            else:
                y = np.mean(y_array[i: i + count])

        # If there are no close points, add the current point to the list
        else:
            y = y_array[i]

        x_final.append(x)
        y_final.append(y)

    return x_final, y_final


def movingAverage(arr, n=3):
    """Perform a moving average on an array with the window size n.

    Arguments:
        arr: [ndarray] Numpy array of values.

    Keyword arguments:
        n: [int] Averaging window.

    Return:
        [ndarray] Averaged array. The size of the array is always by n-1 smaller than the input array.

    """

    ret = np.cumsum(arr, dtype=float)

    ret[n:] = ret[n:] - ret[:-n]

    return ret[n - 1:] / n


def subsampleAverage(arr, n=3):
    """Average the given array and subsample it.

    Source: https://stackoverflow.com/a/10847914/6002120

    Arguments:
        arr: [ndarray] Numpy array of values.

    Keyword arguments:
        n: [int] Averaging window.

    Return:
        [ndarray] Subsampled array.

    """

    end = n * int(len(arr) / n)

    return np.mean(arr[:end].reshape(-1, n), 1)


def checkContinuity(sequence):
    """Given a sequence of 1s and 0s, check if there is exactly one continuous sequence of 1s.

    Arguments:
        sequence: [list] A list of 0s and 1s.

    Return:
        (status, first_index, last_index): [bool], [int], [int] True if the sequence contains exactly one
            continuous string of 1s, False otherwise. first_index and last_index are indices of the beginning
            and the end of the sequence.

    Examples:

        Input: [1, 1, 1, 1, 1, 1]
        Output: True, 0, 5

        Input: [0, 1, 1, 1, 1, 1, 1, 1, 1, 0]
        Output: True, 1, 8

        Input: [0, 0, 0, 0, 0]
        Output: False, 0, 0

        Input: [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
        Output: False, 0, 0
    """

    sequence = np.array(sequence)

    # Compute element-wise differences
    diffs = sequence[:-1] - sequence[1:]

    # Check if the number of differences is 2 or less, indicating one continuous sequence
    if np.count_nonzero(diffs) == 0:
        # Make sure there are more then one 1s in the sequence
        if np.count_nonzero(sequence == 1) > 1:
            return True, 0, len(sequence) - 1

    elif np.count_nonzero(diffs) == 1:
        # Find the index at which the change occurs
        change_indx = np.argwhere(diffs != 0)[0][0]

        # If the first part are zeros
        if diffs[change_indx] < 0:
            return True, change_indx + 1, len(sequence) - 1

        else:
            return True, 0, change_indx

    elif np.count_nonzero(diffs) == 2:
        # Check if that continuous sequence is a sequence of ones, or a sequence of zeros
        first, last = np.argwhere(diffs != 0)

        if np.count_nonzero(sequence[first[0] + 1: last[0]] == 1):
            return True, first[0] + 1, last[0]

    return False, 0, 0


def isGraphConnected(nodes, edges):
    """ Check if every node of an undirected graph can be reached from every other node.

    Arguments:
        nodes: [list] Nodes of the graph.
        edges: [list] Pairs of nodes joined by an edge. Edges with a node not in the list are not used.

    Return:
        [bool] True if the graph is connected, also when it has one node or none.
    """

    nodes = set(nodes)
    if len(nodes) < 2:
        return True

    # Collect the neighbours of every node
    neighbours = {node: set() for node in nodes}
    for node1, node2 in edges:
        if (node1 in nodes) and (node2 in nodes):
            neighbours[node1].add(node2)
            neighbours[node2].add(node1)

    # Walk the graph from one node
    first_node = next(iter(nodes))
    reached = {first_node}
    to_visit = [first_node]
    while to_visit:
        for neighbour in neighbours[to_visit.pop()] - reached:
            reached.add(neighbour)
            to_visit.append(neighbour)


    return reached == nodes


def histogramEdgesEqualDataNumber(x, nbins):
    """Given the data, divide the histogram edges in such a way that every bin has the same number of
        data points.

        Source: https://stackoverflow.com/questions/37649342/matplotlib-how-to-make-a-histogram-with-bins-of-equal-area/37667480

    Arguments:
        x: [list] Input data.
        nbins: [int] Number of bins.

    """

    npt = len(x)
    return np.interp(np.linspace(0, npt, nbins + 1), np.arange(npt), np.sort(x))


def padOrTruncate(array, size):
    """Given the array, either pad ti with zeros or cut it to the given size.

    Arguments:
        array: [ndarray] Input numpy array.
        size: [int] Output array size.

    Return:
        [ndarray] Array with the fixed size.
    """

    if array.shape[0] > size:
        return array[0:size]

    else:
        return np.hstack((array, np.zeros(size - array.shape[0])))


### OPTIMIZATION ###
##############################################################################################################


def fitConfidenceInterval(x_data, y_data, conf=0.95, x_array=None, func=None):
    """Fits a line to the data and calculates the confidence interval.

    Source: https://gist.github.com/rsnemmen/f2c03beb391db809c90f

    Arguments:
        x_data: [ndarray] Independent variable data.
        y_data: [ndarray] Dependent variable data.

    Keyword arguments:
        conf: [float] Confidence interval (fraction, 0.0 to 1.0).
        x_array: [ndarray] Array for evaluating the confidence interval on. Usually used as an independent
            variable array for plotting.
        func: [function] Function to fit. None by default, which means a line will be fit.


    Return:
        line_params, lcb, ucb, x_array:
            line_params: [list] Fitted line parameters.
            sd: [float] Standard deviation of the fit in Y.
            lcb: [ndarray] Lower bound values evaluated on x_array.
            ucb: [ndarray] Upper bound values evaluated on x_array.
            x_array: [ndarray] Independent variable array for lcb and ucb evaluation.
    """

    if func is None:
        func = lineFunc

    # Fit a line
    fit_params, _ = scipy.optimize.curve_fit(func, x_data, y_data)

    alpha = 1.0 - conf
    n = x_data.size

    # Array for evaluation the fit and the confidence interval on
    if x_array is None:
        x_array = np.linspace(x_data.min(), x_data.max(), 100)

    # Predicted values (best-fit model)
    y_array = func(x_array, *fit_params)

    # Auxiliary definitions
    sxd = np.sum((x_data - x_data.mean()) ** 2)
    sx = (x_array - x_data.mean()) ** 2

    # Quantile of Student's t distribution for p=1-alpha/2
    q = scipy.stats.t.ppf(1.0 - alpha / 2.0, n - 2)

    # Std. deviation of an individual measurement (Bevington, eq. 6.15)
    N = np.size(x_data)
    sd = 1.0 / (N - 2.0) * np.sum((y_data - func(x_data, *fit_params)) ** 2)
    sd = np.sqrt(sd)

    # Confidence band
    dy = q * sd * np.sqrt(1 + 1.0 / n + sx / sxd)

    # Upper confidence band
    ucb = y_array + dy

    # Lower confidence band
    lcb = y_array - dy

    return fit_params, sd, lcb, ucb, x_array


##############################################################################################################


### TIME FUNCTIONS ###
##############################################################################################################


def generateDatetimeBins(dt_beg, dt_end, bin_days=7, utc_hour_break=12, tzinfo=None, reverse=False):
    """ Given a beginning and end datetime, bin this time range into bins bin_days long. For bins a day or
        longer, the bin edges will be at utc_hour_break UTC. 12:00 UTC is chosen because at that time it is
        midnight at the International Date Line, which keeps most nights inside one bin. It does not keep
        all of them there: 12:00 UTC is local midnight in New Zealand and falls in the evening in Australia,
        so nights there can straddle an edge. Callers that select data by night folder must therefore also
        look at the folder from the previous day (CorrelateRMS does). Bins shorter than a day are not
        snapped, since snapping would collapse them all onto the same hour; their edges fall every bin_days
        after dt_beg, and they do split nights.

    Arguments:
        dt_beg: [datetime] Begin datetime.
        dt_end: [datetime] End datetime.

    Keyword arguments:
        bin_days: [float] Length of bin in days.
        utc_hour_break: [float] UTC hour when the break in time will occur, i.e. this will be the edges of the
            time bins. Only applied when bin_days is a day or longer.
        tzinfo: [tz] pytz timezone object used for times. None by default.

    Return:
        [list] A list of (bin_beg, bin_end) datetime pairs.
    """

    # Convert input times to UTC
    dt_beg = dt_beg.replace(tzinfo=tzinfo)
    dt_end = dt_end.replace(tzinfo=tzinfo)

    # Compute the total number of bins - add one to cater for cases where the end time is after 12:00,
    # the code will stop once it's reached the end date anyway. 
    n_bins = np.ceil((dt_end - dt_beg).total_seconds() / (bin_days * 86400)) + 1

    # Generate time bins
    time_bins = []
    for i in range(int(n_bins)):
        # Generate the bin beginning edge
        if i == 0:
            # For the first bin beginning, use the initial time
            bin_beg = dt_beg

        else:
            bin_beg = dt_beg + datetime.timedelta(days=i * bin_days)
            if bin_days > 0.999:
                bin_beg = bin_beg.replace(hour=int(utc_hour_break), minute=0, second=0, microsecond=0)

        # Generate the bin ending edge
        bin_end = bin_beg + datetime.timedelta(days=bin_days)
        if bin_days > 0.999:
            bin_end = bin_end.replace(hour=int(utc_hour_break), minute=0, second=0, microsecond=0)

        # Check that the ending bin is not beyond the end dt
        end_reached = False
        if bin_end > dt_end:
            bin_end = dt_end
            end_reached = True

        time_bins.append([bin_beg, bin_end])

        # Stop iterating if the end was reached
        if end_reached:
            break

    if reverse:
        time_bins.reverse()

    return time_bins


def generateMonthyTimeBins(dt_beg, dt_end):
    """Given a range of datetimes, generate pairs of datetimes ranging exactly a month so that all pairs
        fully encompass the given input time range.

    Arguments:
        dt_beg: [datetime] First time.
        dt_end: [datetime] Last time.

    Return:
        [list] A list of datetime tuples (month_beg, month_end).

    """

    monthly_bins = []

    # Compute the next beginning of the month after dt_end
    month_end_prev = (
        datetime.datetime(dt_end.year, dt_end.month, 1, 0, 0, 0)
        + datetime.timedelta(days=32)
    ).replace(day=1)
    month_end_next = datetime.datetime(dt_end.year, dt_end.month, 1, 0, 0, 0)

    # Go backwards one month until the beginning dt is reached
    while dt_beg < month_end_next:
        monthly_bins.append([month_end_next, month_end_prev])

        month_end_temp = month_end_next
        month_end_next = (month_end_prev - datetime.timedelta(days=32)).replace(day=1)
        month_end_prev = month_end_temp

    monthly_bins.append([month_end_next, month_end_prev])

    return monthly_bins


##############################################################################################################



def expSegmentIntegral(rho_0, scale, dh):
    """ Integrate rho_0*exp(scale*x) for x from 0 to dh, stably when scale*dh is near 0.

    Arguments:
        rho_0: [float or ndarray] Density at the bottom of the segment (kg/m^3).
        scale: [float or ndarray] Exponential scale of the segment (1/m).
        dh: [float or ndarray] Height above the bottom of the segment (m).

    Return:
        [float or ndarray] Air column (kg/m^2).
    """

    x = np.asarray(scale*dh, dtype=np.float64)
    x_safe = np.where(x == 0, 1.0, x)

    return rho_0*dh*np.where(x == 0, 1.0, np.expm1(x_safe)/x_safe)



def hermiteInterpolate(grid_t, grid_pos, grid_vel, times):
    """ Interpolate states between stored ones with cubic Hermite polynomials, which use the positions and the
        velocities at both ends of an interval.

    Arguments:
        grid_t: [ndarray] Times of the stored states, at least two.
        grid_pos: [ndarray] Positions of the stored states, shape (M, 3).
        grid_vel: [ndarray] Velocities of the stored states, the derivatives of the positions with time, shape
            (M, 3).
        times: [ndarray] Times to interpolate at, within the stored ones.

    Return:
        (positions, velocities): [ndarray] Interpolated positions and velocities, shape (N, 3).
    """

    # Sort the grid by time, as a backward propagation stores it in reverse
    order = np.argsort(grid_t)
    grid_t, grid_pos, grid_vel = grid_t[order], grid_pos[order], grid_vel[order]

    i = np.clip(np.searchsorted(grid_t, times, side='right') - 1, 0, len(grid_t) - 2)
    h = (grid_t[i + 1] - grid_t[i])[:, None]
    s = ((times - grid_t[i])[:, None])/h

    p0, p1 = grid_pos[i], grid_pos[i + 1]
    m0, m1 = grid_vel[i]*h, grid_vel[i + 1]*h

    h00 = 2*s**3 - 3*s**2 + 1
    h10 = s**3 - 2*s**2 + s
    h01 = -2*s**3 + 3*s**2
    h11 = s**3 - s**2

    positions = h00*p0 + h10*m0 + h01*p1 + h11*m1

    # Derivatives of the basis functions give the velocities
    d00 = 6*s**2 - 6*s
    d10 = 3*s**2 - 4*s + 1
    d01 = -6*s**2 + 6*s
    d11 = 3*s**2 - 2*s

    velocities = (d00*p0 + d10*m0 + d01*p1 + d11*m1)/h

    return positions, velocities



def valuesAtEnds(t, values, window):
    """ Compute the values of a quantity at its first and last time over the noise of its points, from a
        parabola fitted to the points close to each of them.

    Arguments:
        t: [ndarray] Times of the points, sorted.
        values: [ndarray] Values of the points, NaN if they are not known.
        window: [float] Time from each end within which the points are fitted. If they are at fewer than 10
            distinct times, those of the 10 closest ones are taken.

    Return:
        (first, last): [tuple] Values at the first and the last time, NaN if the one there is not known.
    """

    known = np.isfinite(values)

    ends = []
    for i in (0, -1):

        if not known[i]:
            ends.append(np.nan)
            continue

        # Take the known points close to the end
        distance = np.abs(t - t[i])
        near = known & (distance <= max(window, np.unique(distance[known])[:10][-1]))

        # The constant term of the parabola is its value at the end
        degree = min(2, len(np.unique(t[near])) - 1)
        ends.append(np.polyfit(t[near] - t[i], values[near], degree)[-1])

    return ends[0], ends[1]



def scaleByNoise(values, noise, noise_rel):
    """ Convert the values to a scale on which their noise is 1 everywhere, if it has a constant part and a
        part which is relative to the value.

    The scale is linear for the values below the constant noise, and logarithmic for the high ones. There, a
    model which is too high by some factor is as many sigmas away as one which is too low by the same factor.

    Arguments:
        values: [float or ndarray] Values.
        noise: [float] Constant noise, in the units of the values.
        noise_rel: [float] Noise relative to the value, 0 if there is only the constant noise.

    Return:
        [float or ndarray] Scaled values.
    """

    if noise_rel == 0:
        return values/noise

    return np.arcsinh(noise_rel*values/noise)/noise_rel



def boundedLeastSquaresStep(jacobian, residuals, step_min, step_max, damping=1e-3):
    """ Compute the step of the parameters which minimizes the sum of the squared residuals inside of a box,
        if the residuals change linearly with the parameters (Gauss-Newton step).

    Arguments:
        jacobian: [ndarray] Derivatives of the residuals (rows) by the parameters (columns).
        residuals: [ndarray] Residuals at the present parameters.
        step_min: [ndarray] Lowest step of every parameter.
        step_max: [ndarray] Highest step of every parameter. A parameter with the same lowest and highest step
            is not changed.

    Keyword arguments:
        damping: [float] Damping of the step (Levenberg-Marquardt), relative to the largest norm of the
            columns of the Jacobian. 1e-3 by default. It keeps the parameters which do not change the
            residuals at their values.

    Return:
        [ndarray] Step of every parameter.
    """

    step = np.array(step_min, dtype=float)
    norms = np.linalg.norm(jacobian, axis=0)

    # Skip the parameters which cannot be changed
    free = step_max > step_min
    if (not np.any(free)) or (np.max(norms) == 0):
        return np.clip(np.zeros(len(step)), step_min, step_max)

    # Move the steps which are fixed at a value which is not zero to the residuals
    residuals = residuals + np.dot(jacobian[:, ~free], step[~free])

    # Add one residual per parameter for the damping
    n_free = np.count_nonzero(free)
    matrix = np.vstack([jacobian[:, free], damping*np.max(norms)*np.eye(n_free)])
    solution = scipy.optimize.lsq_linear(matrix, -np.append(residuals, np.zeros(n_free)), \
        bounds=(step_min[free], step_max[free]), method='bvls')

    step[free] = np.clip(solution.x, step_min[free], step_max[free])

    return step



def percentileSigma(percentiles):
    """ The standard deviation of a Gaussian from its 16th and 84th percentiles, half the distance between
        them.

    Arguments:
        percentiles: [list] The 16th, 50th and 84th percentiles, or None.

    Return:
        [float] The standard deviation, or None without the percentiles.
    """

    if percentiles is None:
        return None

    return 0.5*(percentiles[2] - percentiles[0])



def boundaryDistance(nominal, values, boundary):
    """ How far a nominal value is from a boundary of the decision, in units of its Monte Carlo spread, and
        which runs are on the other side.

    Arguments:
        nominal: [float] The nominal value.
        values: [list] The values of the runs, None for a run without one.
        boundary: [float] The boundary.

    Return:
        (z, sigma, sides): The distance in sigma [float] (None without a spread), the spread [float], and
            for each run whether it is on the other side of the boundary from the nominal value [list of bool,
            None for a run without a value].
    """

    known = np.array([x for x in values if x is not None], dtype=float)
    if (nominal is None) or (len(known) < 2):
        return None, None, None

    sigma = float(np.std(known))
    sides = [None if x is None else bool(np.sign(x - boundary) != np.sign(nominal - boundary)) \
        for x in values]
    z = abs(nominal - boundary)/sigma if sigma > 0 else np.inf

    return float(z), sigma, sides



if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt

    ### TESTS

    # Cx, Cy
    cx, cy = 229, 163

    # Rotated (true):
    # x, y - 233, 440

    # Rotated (calc):
    # x, y - 359, 128

    # Rot img size: 673, 767

    img0 = 480
    img1 = 640
    img_rot0 = 767
    img_rot1 = 673

    angle = -np.radians(69.59197792)

    cx_rot, cy_rot = rotatePoint((320, 240), (cx, cy), angle)

    y_diff = (img_rot0 - img0) / 2
    x_diff = (img_rot1 - img1) / 2

    print(cx_rot + x_diff, cy_rot + y_diff)

    # Test cartesian to spherical transform
    x = -3125996.00181
    y = 5180605.28206
    z = 4272017.20178

    print("X, Y, Z")
    print(x, y, z)

    # Convert to spherical
    r, theta, phi = cartesianToSpherical(x, y, z)

    print("r, phi, theta")
    print(r, phi, theta)

    # Convert back to cartesian
    x2, y2, z2 = sphericalToCartesian(r, theta, phi)

    print("Converted X, Y, Z")
    print(x2, y2, z2)

    # Generate fake data, fit a line and get confidence interval
    x_data = np.linspace(1, 10, 100)
    y_data = np.random.normal(0, 1, size=len(x_data))

    # Fit a line with the given confidence interval
    line_params, lcb, ucb, x_array = fitConfidenceInterval(x_data, y_data, conf=0.95)

    plt.scatter(x_data, y_data)
    plt.plot(x_array, lineFunc(x_array, *line_params))
    plt.plot(x_array, lcb)
    plt.plot(x_array, ucb)

    plt.plot()

    plt.show()

    sys.exit()

    # Test hull functions
    #from mpl_toolkits.mplot3d import Axes3D
    import matplotlib.pyplot as plt

    # Define hull points
    hull_vertices = np.array(
        [
            [100, 100, 120],
            [98, 10, 120],
            [5, 8, 120],
            [3, 103, 120],
            [80, 78, 70],
            [81, 21, 70],
            [22, 23, 70],
            [19, 85, 70],
        ]
    )

    # Point to check
    point = np.array([10, 50, 80])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    print(
        "Point", point, "inside the hull:", pointInsideConvexHull(hull_vertices, point)
    )

    # Take samples from the hull
    samples_hull = samplePointsFromHull(hull_vertices, 100)

    # Plot point
    ax.scatter(*point, c="r")

    # Plot hull
    ax.scatter(hull_vertices[:, 0], hull_vertices[:, 1], hull_vertices[:, 2], c="b")

    # Plot samples
    ax.scatter(samples_hull[:, 0], samples_hull[:, 1], samples_hull[:, 2], c="g")

    plt.show()
