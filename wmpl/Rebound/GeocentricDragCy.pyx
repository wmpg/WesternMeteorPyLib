# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
""" Compiled drag force of the air on an object bound to the Earth, which REBOUNDx calls as a custom force in
    the propagation of wmpl.Rebound.GeocentricRebound. It computes the same acceleration as
    wmpl.Trajectory.GeocentricForces.dragAccelerationScalar() with the ballistic coefficient of
    GeocentricRebound.BallisticCoeffModel, without Python objects in the force call.

The parameters of each propagation (the density tables, the change of the density along the track, the plane
of the track, the model of the ballistic coefficient) are kept in a slot of a table here. The slot of a
simulation is stored in the radius of its object particle, which the propagation does not use otherwise. The
layout of the particles and of the simulation is set from REBOUND at run time, as it differs between REBOUND
4 and 5.
"""

from libc.math cimport sqrt, atan2, sin, cos, exp, pow, fabs
from libc.stdint cimport uintptr_t
from libc.stdlib cimport malloc, free


# Number of slots of parameters, the longest density table and the most profiles along the track
cdef enum:
    MAX_SLOTS = 256
    MAX_TABLE = 1024
    MAX_NODES = 128


cdef struct DragParams:

    # Density tables, heights in m and log10 of the density in kg/m^3, and the change of the log density along
    #   the track per km
    int n_table
    double ht[MAX_TABLE]
    double log10_rho[MAX_TABLE]
    int has_track
    double gradient[MAX_TABLE]

    # Profiles at points along the track, between which the log density is interpolated with the distance
    #   along it: their number (0 without them), distances from the middle of the track (km) and the log10
    #   of the density of each, one table after the other
    int n_nodes
    double node_s[MAX_NODES]
    double* node_log10_rho

    # Plane of the track in the Earth-fixed frame, distance of its middle (km), the sidereal angle at the
    #   Julian date of the profile (rad) and the time of the time 0 of the propagation since that date (s)
    double e1[3]
    double e2[3]
    double s_mid
    double gst
    double atmosphere_dt

    # Model of the ballistic coefficient: 0 constant, 1 two values with a smooth change, 2 changing linearly
    #   in log over the observed time, 3 changing linearly over the observed time
    int coeff_model
    double log_coeff_1
    double log_coeff_2
    double t_switch
    double width
    double slope
    double t_ref
    double duration


cdef DragParams slots[MAX_SLOTS]
cdef int slot_used[MAX_SLOTS]
cdef int next_slot = 0

# Constants of the Earth and of the density model, set from Python
cdef double r_eq = 0.0
cdef double r_pol = 0.0
cdef double e2_earth = 0.0
cdef double ep2_earth = 0.0
cdef double omega_earth = 0.0
cdef double r_mean = 0.0
cdef double max_along_track = 0.0
cdef double drag_top_ht = 0.0

# Layout of the REBOUND structures (bytes)
cdef size_t particle_size = 0
cdef size_t offset_x = 0
cdef size_t offset_vx = 0
cdef size_t offset_ax = 0
cdef size_t offset_r = 0
cdef size_t offset_t = 0



cdef inline double geodeticHeight(double x, double y, double z) noexcept nogil:
    """ Height above the WGS84 ellipsoid (km) by the method of Bowring, as geodeticHeightScalar(). """

    cdef double p = sqrt(x*x + y*y)
    cdef double theta = atan2(z*r_eq, p*r_pol)
    cdef double lat = atan2(z + ep2_earth*r_pol*pow(sin(theta), 3), p - e2_earth*r_eq*pow(cos(theta), 3))
    cdef double cos_lat = cos(lat)
    cdef double sin_lat

    if fabs(cos_lat) < 1e-6:
        return fabs(z) - r_pol

    sin_lat = sin(lat)

    return p/cos_lat - r_eq/sqrt(1.0 - e2_earth*sin_lat*sin_lat)



cdef inline double alongTrack(DragParams* par, double x, double y, double z, double dt) noexcept nogil:
    """ Distance along the track from its middle (km), as AtmosphereProfile.alongTrackScalar(). """

    cdef double theta = par.gst + omega_earth*dt
    cdef double cos_t = cos(theta)
    cdef double sin_t = sin(theta)
    cdef double xe = cos_t*x + sin_t*y
    cdef double ye = -sin_t*x + cos_t*y
    cdef double dist

    dist = r_mean*atan2(xe*par.e2[0] + ye*par.e2[1] + z*par.e2[2], xe*par.e1[0] + ye*par.e1[1] \
        + z*par.e1[2]) - par.s_mid

    if dist > max_along_track:
        return max_along_track

    if dist < -max_along_track:
        return -max_along_track

    return dist



cdef inline double nodeLogDensity(DragParams* par, int i, double frac, double dist) noexcept nogil:
    """ Log10 of the density between the profiles along the track, as AtmosphereProfile.densityScalar(). """

    cdef int lo = 0
    cdef int hi = par.n_nodes
    cdef int mid, k
    cdef double w, log_0, log_1
    cdef double* table_0
    cdef double* table_1

    # The index of bisect_right minus one, limited to the profiles
    while lo < hi:
        mid = (lo + hi)//2
        if dist < par.node_s[mid]:
            hi = mid
        else:
            lo = mid + 1

    k = lo - 1
    if k < 0:
        k = 0
    if k > par.n_nodes - 2:
        k = par.n_nodes - 2

    w = (dist - par.node_s[k])/(par.node_s[k + 1] - par.node_s[k])
    if w < 0.0:
        w = 0.0
    if w > 1.0:
        w = 1.0

    table_0 = par.node_log10_rho + k*par.n_table
    table_1 = par.node_log10_rho + (k + 1)*par.n_table
    log_0 = table_0[i] + frac*(table_0[i + 1] - table_0[i])
    log_1 = table_1[i] + frac*(table_1[i + 1] - table_1[i])

    return log_0 + w*(log_1 - log_0)



cdef inline double density(DragParams* par, double ht, double dist) noexcept nogil:
    """ Air density (kg/m^3), as AtmosphereProfile.densityScalar(). """

    cdef double ht_m = 1000.0*ht
    cdef int lo = 0
    cdef int hi = par.n_table
    cdef int mid, i
    cdef double frac, log_rho

    if ht > drag_top_ht:
        return 0.0

    # The index of bisect_right minus one, limited to the table
    while lo < hi:
        mid = (lo + hi)//2
        if ht_m < par.ht[mid]:
            hi = mid
        else:
            lo = mid + 1

    i = lo - 1
    if i < 0:
        i = 0
    if i > par.n_table - 2:
        i = par.n_table - 2

    frac = (ht_m - par.ht[i])/(par.ht[i + 1] - par.ht[i])

    # Between the profiles along the track, constant beyond the first and the last one
    if par.n_nodes > 0:
        return pow(10.0, nodeLogDensity(par, i, frac, dist))

    log_rho = par.log10_rho[i] + frac*(par.log10_rho[i + 1] - par.log10_rho[i])

    if par.has_track:
        log_rho += (par.gradient[i] + frac*(par.gradient[i + 1] - par.gradient[i]))*dist

    return pow(10.0, log_rho)



cdef inline double ballisticCoeff(DragParams* par, double t) noexcept nogil:
    """ Ballistic coefficient (m^2/kg) at the given time, as BallisticCoeffModel. """

    cdef double arg, frac

    if par.coeff_model == 1:
        arg = (t - par.t_switch)/par.width
        if arg > 50.0:
            arg = 50.0
        if arg < -50.0:
            arg = -50.0
        return pow(10.0, par.log_coeff_1 + (par.log_coeff_2 - par.log_coeff_1)/(1.0 + exp(-arg)))

    if par.coeff_model == 2:
        frac = (t - par.t_ref)/par.duration
        if frac < 0.0:
            frac = 0.0
        if frac > 1.0:
            frac = 1.0
        return pow(10.0, par.log_coeff_1 + par.slope*frac)

    if par.coeff_model == 3:
        frac = (t - par.t_ref)/par.duration
        if frac < 0.0:
            frac = 0.0
        if frac > 1.0:
            frac = 1.0
        return pow(10.0, par.log_coeff_1)*(1.0 + (pow(10.0, par.slope) - 1.0)*frac)

    return pow(10.0, par.log_coeff_1)



cdef void dragForce(void* sim, void* force, char* particles, int n_particles) noexcept nogil:
    """ The REBOUNDx custom force: adds the drag of the rotating air to the acceleration of the object, the
        particle 1.
    """

    cdef char* part = particles + particle_size
    cdef double* pos = <double*>(part + offset_x)
    cdef double* vel = <double*>(part + offset_vx)
    cdef double* acc = <double*>(part + offset_ax)
    cdef int slot = <int>(<double*>(part + offset_r))[0]
    cdef double t = (<double*>((<char*>sim) + offset_t))[0]
    cdef DragParams* par
    cdef double x, y, z, ht, dist, rho, vrx, vry, vrz, factor

    if (slot < 0) or (slot >= MAX_SLOTS):
        return

    par = &slots[slot]

    x = pos[0]
    y = pos[1]
    z = pos[2]

    ht = geodeticHeight(x, y, z)
    if ht > drag_top_ht:
        return

    dist = 0.0
    if par.has_track:
        dist = alongTrack(par, x, y, z, t + par.atmosphere_dt)

    rho = density(par, ht, dist)
    if rho <= 0.0:
        return

    # Velocity relative to the air, which rotates with the ground
    vrx = vel[0] + omega_earth*y
    vry = vel[1] - omega_earth*x
    vrz = vel[2]
    factor = -1000.0*rho*ballisticCoeff(par, t)*sqrt(vrx*vrx + vry*vry + vrz*vrz)

    acc[0] += factor*vrx
    acc[1] += factor*vry
    acc[2] += factor*vrz



def setConstants(double r_eq_km, double r_pol_km, double omega, double r_mean_km, double max_along_km, \
    double top_ht_km, size_t size_particle, size_t off_x, size_t off_vx, size_t off_ax, size_t off_r, \
    size_t off_t):
    """ Set the constants of the Earth and the layout of the REBOUND structures.

    Arguments:
        r_eq_km: [float] Equatorial radius of the WGS84 ellipsoid (km).
        r_pol_km: [float] Polar radius of the WGS84 ellipsoid (km).
        omega: [float] Rotation rate of the Earth (rad/s).
        r_mean_km: [float] Mean radius of the Earth for distances along the track (km).
        max_along_km: [float] Largest distance along the track from its middle (km).
        top_ht_km: [float] Height above which there is no drag (km).
        size_particle: [int] Size of a REBOUND particle (bytes).
        off_x: [int] Offset of x in a particle (bytes).
        off_vx: [int] Offset of vx in a particle (bytes).
        off_ax: [int] Offset of ax in a particle (bytes).
        off_r: [int] Offset of r in a particle (bytes).
        off_t: [int] Offset of t in a simulation (bytes).
    """

    global r_eq, r_pol, e2_earth, ep2_earth, omega_earth, r_mean, max_along_track, drag_top_ht
    global particle_size, offset_x, offset_vx, offset_ax, offset_r, offset_t

    r_eq = r_eq_km
    r_pol = r_pol_km
    e2_earth = 1.0 - (r_pol_km/r_eq_km)**2
    ep2_earth = (r_eq_km**2 - r_pol_km**2)/r_pol_km**2
    omega_earth = omega
    r_mean = r_mean_km
    max_along_track = max_along_km
    drag_top_ht = top_ht_km

    particle_size = size_particle
    offset_x = off_x
    offset_vx = off_vx
    offset_ax = off_ax
    offset_r = off_r
    offset_t = off_t



def registerParams(double[:] table_ht, double[:] table_log10_rho, gradient, e1, e2, double s_mid, \
    double gst, double atmosphere_dt, int coeff_model, double log_coeff_1, double log_coeff_2, \
    double t_switch, double width, double slope, double t_ref, double duration, node_s=None, \
    node_log10_rho=None):
    """ Store the parameters of a propagation in the next free slot.

    Arguments:
        table_ht: [ndarray] Heights of the density table (m).
        table_log10_rho: [ndarray] Log10 of the density (kg/m^3).
        gradient: [ndarray] Change of the log density along the track per km, or None without a track.
        e1: [tuple] First unit vector of the plane of the track (Earth-fixed).
        e2: [tuple] Second unit vector of the plane of the track (Earth-fixed).
        s_mid: [float] Distance of the middle of the track (km).
        gst: [float] Sidereal angle at the Julian date of the profile (rad).
        atmosphere_dt: [float] Time of the time 0 of the propagation since the Julian date of the profile (s).
        coeff_model: [int] Model of the ballistic coefficient, 0 constant, 1 two values, 2 linear in log, 3
            linear.
        log_coeff_1: [float] Log10 of the (first) ballistic coefficient.
        log_coeff_2: [float] Log10 of the second ballistic coefficient.
        t_switch: [float] Time of the change between the two (s).
        width: [float] Width of the change (s).
        slope: [float] Change of the log10 over the observed time.
        t_ref: [float] Beginning of the observed time (s).
        duration: [float] Observed time (s).

    Keyword arguments:
        node_s: [ndarray] Distances of the profiles along the track from its middle (km), increasing. None by
            default, without them.
        node_log10_rho: [ndarray] Log10 of the density of each profile at the heights of the table (kg/m^3),
            shape (len(node_s), len(table_ht)). None by default.

    Return:
        [int] The slot, or -1 if a table is too long, there are too many profiles, or all slots are used by
            live simulations.
    """

    global next_slot

    cdef int n = table_ht.shape[0]
    cdef int n_nodes = 0
    cdef int slot, i, k
    cdef DragParams* par
    cdef double* nodes = NULL

    if (n < 2) or (n > MAX_TABLE):
        return -1

    if node_s is not None:
        n_nodes = len(node_s)
        if (n_nodes < 2) or (n_nodes > MAX_NODES):
            return -1

    # Take the next free slot, the ones of live simulations are kept until they are released
    slot = -1
    for k in range(MAX_SLOTS):
        i = (next_slot + k)%MAX_SLOTS
        if not slot_used[i]:
            slot = i
            break

    if slot < 0:
        return -1

    # The tables of the profiles along the track are kept until the slot is released
    if n_nodes > 0:
        nodes = <double*>malloc(n_nodes*n*sizeof(double))
        if nodes == NULL:
            return -1

        for k in range(n_nodes):
            for i in range(n):
                nodes[k*n + i] = node_log10_rho[k][i]

    slot_used[slot] = 1
    next_slot = (slot + 1)%MAX_SLOTS
    par = &slots[slot]

    par.n_nodes = n_nodes
    par.node_log10_rho = nodes
    for k in range(n_nodes):
        par.node_s[k] = node_s[k]

    par.n_table = n
    for i in range(n):
        par.ht[i] = table_ht[i]
        par.log10_rho[i] = table_log10_rho[i]

    par.has_track = 0
    if (gradient is not None) or (n_nodes > 0):
        par.has_track = 1

    if gradient is not None:
        for i in range(n):
            par.gradient[i] = gradient[i]

    for i in range(3):
        par.e1[i] = e1[i]
        par.e2[i] = e2[i]

    par.s_mid = s_mid
    par.gst = gst
    par.atmosphere_dt = atmosphere_dt

    par.coeff_model = coeff_model
    par.log_coeff_1 = log_coeff_1
    par.log_coeff_2 = log_coeff_2
    par.t_switch = t_switch
    par.width = width
    par.slope = slope
    par.t_ref = t_ref
    par.duration = duration

    return slot



def releaseSlot(int slot):
    """ Free the slot of a simulation which is no longer used.

    Arguments:
        slot: [int] The slot.
    """

    if (slot >= 0) and (slot < MAX_SLOTS):

        if slots[slot].node_log10_rho != NULL:
            free(slots[slot].node_log10_rho)
            slots[slot].node_log10_rho = NULL

        slots[slot].n_nodes = 0
        slot_used[slot] = 0



def forceAddress():
    """ Address of the compiled force function, for the REBOUNDx custom force. """

    return <uintptr_t>&dragForce
