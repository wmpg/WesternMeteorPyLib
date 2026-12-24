""" Loading of the measured wake profiles and their comparison with the simulated wake. """

from __future__ import print_function, division, absolute_import

import contextlib
import glob
import io
import os

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.signal

from wmpl.MetSim.GUI import loadWakeFile


# Part of the wake which is compared with the simulation, behind and in front of the leading fragment (m)
WAKE_LENGTH_BEHIND = 200.0
WAKE_LENGTH_FRONT = 40.0

# Largest shift between the measured and the simulated leading fragment (m)
WAKE_MAX_SHIFT = 20.0

# Length over which the noise of the background and the relative error of the wake are correlated (m)
WAKE_NOISE_CORRELATION = 5.0
WAKE_ERROR_CORRELATION = 10.0

# Part of the variance of the background which is not correlated between the neighbouring points
WAKE_WHITE_NOISE = 0.8

# Fewest points of a profile
WAKE_MIN_POINTS = 20

# Widths of the narrow and the wide part of the point spread function (m), and the part of the light in the
#   wide one, used if they cannot be measured
WAKE_PSF = (3.5, 20.0, 0.4)

# Length of the wake which MetSim has to save, with the light which is blurred into the compared part (m)
WAKE_EXTENSION = WAKE_LENGTH_BEHIND + WAKE_MAX_SHIFT + 3*WAKE_PSF[1]

# Longest time step of a simulation with the wake (s)
WAKE_MAX_DT = 0.005

# Range of the relative error of the wake if it is not in the prior file
WAKE_NOISE_RANGE = (0.02, 1.0)

# Spacing of the grid on which the simulated wake is computed (m)
WAKE_GRID_STEP = 0.25



class WakeError(ValueError):
    """ Raised if the wake profiles cannot be used. """



class WakeProfile(object):
    def __init__(self, site_id, frame_n, height, length, intensity, noise_floor=None, psf=WAKE_PSF):
        """ Measured brightness of a meteor along its track in one video frame.

        Arguments:
            site_id: [str] Name of the site.
            frame_n: [int] Number of the frame.
            height: [float] Height of the leading fragment (m).
            length: [ndarray] Distance from the leading fragment, negative behind it (m).
            intensity: [ndarray] Brightness, in the units of the camera.

        Keyword arguments:
            noise_floor: [float] Standard deviation of the background, in the units of the intensity. None by
                default, in which case it has to be set before the likelihood is computed.
            psf: [tuple] Widths of the narrow and the wide part of the point spread function (m), and the part
                of the light in the wide one. WAKE_PSF by default.
        """

        self.site_id = str(site_id)
        self.frame_n = int(frame_n)
        self.height = float(height)

        # Sort the points from the end of the wake to the front
        order = np.argsort(length)
        self.length = np.array(length, dtype=np.float64)[order]
        self.intensity = np.array(intensity, dtype=np.float64)[order]

        self.noise_floor = noise_floor
        self.psf = tuple(psf)

        self.whitening = None



    def __getstate__(self):
        """ Leave out the whitening matrices, which are computed again when they are needed. """

        state = dict(self.__dict__)
        state['whitening'] = None

        return state



    def toDict(self):
        """ Return the measurements as a dictionary which can be saved to JSON. """

        return {'site_id': self.site_id, 'frame_n': self.frame_n, 'height': self.height, \
            'length': self.length.tolist(), 'intensity': self.intensity.tolist(), \
            'noise_floor': self.noise_floor, 'psf': list(self.psf)}



    def smoothIntensity(self):
        """ Smooth the profile, to get the brightness to which the relative error applies.

        Return:
            [ndarray] Smoothed intensity, not below zero.
        """

        # Average the neighbouring points with a Gaussian as wide as the point spread function
        weights = np.exp(-0.5*((self.length[:, np.newaxis] - self.length)/WAKE_PSF[0])**2)

        return np.clip(weights.dot(self.intensity)/np.sum(weights, axis=1), 0, None)



    def prepare(self):
        """ Compute the matrix which makes the noise of the points independent.

        The covariance of the points is F + r^2*G, where F is the noise of the background, G the relative
        error of the wake and r its size. Both are diagonal after the same transformation, so r can be
        sampled without computing the matrices again.
        """

        distance = np.abs(self.length[:, np.newaxis] - self.length)

        # Covariance of the background
        floor_cov = self.noise_floor**2*(WAKE_WHITE_NOISE*np.eye(len(self.length)) \
            + (1.0 - WAKE_WHITE_NOISE)*np.exp(-distance/WAKE_NOISE_CORRELATION))

        # Covariance of the relative error
        signal = self.smoothIntensity()
        error_cov = np.outer(signal, signal)*np.exp(-distance/WAKE_ERROR_CORRELATION)

        # Solve for both together
        error_variance, vectors = scipy.linalg.eigh(error_cov, floor_cov)
        error_variance = np.clip(error_variance, 0, None)
        log_det_floor = np.linalg.slogdet(floor_cov)[1]

        self.whitening = (vectors.T, vectors.T.dot(self.intensity), np.sum(vectors, axis=0), error_variance, \
            log_det_floor)



    def logLikelihood(self, sim_length, sim_luminosity, noise_wake, return_fit=False):
        """ Compute the log likelihood of the profile for a simulated wake.

        The brightness scale and the background of the camera are not known, and the leading fragment is not
        measured exactly. The likelihood is integrated over all three.

        Arguments:
            sim_length: [ndarray] Distance from the simulated leading fragment, increasing and negative
                behind it (m). None if nothing is left of the meteoroid at this height.
            sim_luminosity: [ndarray] Simulated luminosity per unit length.
            noise_wake: [float] Relative error of the wake.

        Keyword arguments:
            return_fit: [bool] Also return the most likely simulated profile. False by default.

        Return:
            log_likelihood: [float] Logarithm of the likelihood. If return_fit is True, a tuple is returned
                with the shift of the simulated wake (m), the brightness scale and the background.
        """

        if self.whitening is None:
            self.prepare()

        vectors, intensity, background, error_variance, log_det_floor = self.whitening

        # Weights of the transformed points
        weights = 1.0/(1.0 + noise_wake**2*error_variance)

        # Allow for a brightness scale up to about twice the peak, and for a background up to the peak
        peak = np.max(self.smoothIntensity())
        scale_precision, background_precision = 1.0/(2*peak)**2, 1.0/peak**2

        # Normalize the simulated wake
        if (sim_length is None) or (not np.max(sim_luminosity) > 0):
            sim_length, sim_luminosity = np.array([-1.0, 1.0]), np.zeros(2)
        else:
            sim_luminosity = sim_luminosity/np.max(sim_luminosity)

        # Terms which do not depend on the shift
        yy = np.sum(weights*intensity**2)
        yb = np.sum(weights*intensity*background)
        bb = np.sum(weights*background**2) + background_precision
        log_det = log_det_floor - np.sum(np.log(weights)) - np.log(scale_precision*background_precision)

        def shiftLikelihood(shifts):

            # Transform the simulated profile for every shift
            model = np.interp(self.length[:, np.newaxis] - shifts, sim_length, sim_luminosity, left=0, \
                right=0)
            model = vectors.dot(model)

            # Solve for the brightness scale and the background
            mm = weights.dot(model**2) + scale_precision
            mb = (weights*background).dot(model)
            my = (weights*intensity).dot(model)
            det = mm*bb - mb**2
            scale, offset = (my*bb - yb*mb)/det, (yb*mm - my*mb)/det
            chi2 = yy - scale*my - offset*yb

            return -0.5*(chi2 + log_det + np.log(det) + len(self.length)*np.log(2*np.pi)), scale, offset

        # Find the best shift on a coarse grid, and integrate over a finer one around it
        shifts = np.arange(-WAKE_MAX_SHIFT, WAKE_MAX_SHIFT + 0.5, 1.0)
        coarse, _, _ = shiftLikelihood(shifts)
        fine_shifts = shifts[np.argmax(coarse)] + np.arange(-1.5, 1.51, 0.1)
        fine, scale, offset = shiftLikelihood(fine_shifts)

        # Add up the coarse grid outside of the fine one
        outside = np.abs(shifts - shifts[np.argmax(coarse)]) > 1.5
        terms = np.append(fine + np.log(0.1), coarse[outside])
        log_likelihood = np.logaddexp.reduce(terms) - np.log(2*WAKE_MAX_SHIFT)

        if return_fit:
            best = np.argmax(fine)
            return log_likelihood, (fine_shifts[best], scale[best], offset[best])

        return log_likelihood



    def simulatedProfile(self, wakes):
        """ Compute the simulated profile as seen by the camera of this site.

        Arguments:
            wakes: [list] Simulated wakes and their weights, see matchWakes. Empty if nothing is left of the
                meteoroid.

        Return:
            length, luminosity: [tuple of ndarrays] Distance from the leading fragment (m) and luminosity per
                unit length, None and None if there is no light.
        """

        wakes = [(wake, weight) for wake, weight in wakes if len(wake.length_points)]
        if not wakes:
            return None, None

        # Make a fine grid along the track
        margin = WAKE_MAX_SHIFT + 3*self.psf[1]
        begin = np.min(self.length) - margin
        n_grid = int(np.ceil((np.max(self.length) + margin - begin)/WAKE_GRID_STEP)) + 1

        # Add the change of the luminosity per unit length at both ends of the light of every fragment
        change = np.zeros(n_grid)
        for wake, weight in wakes:
            back, front = lightExtent(wake)
            density = weight*wake.luminosity_points/(front - back)
            for ends, sign in ((back, 1.0), (front, -1.0)):
                position = np.clip((ends - begin)/WAKE_GRID_STEP, 0, n_grid - 1.001)
                index = position.astype(int)
                part = position - index
                change += np.bincount(index, weights=sign*(1.0 - part)*density, minlength=n_grid) \
                    + np.bincount(index + 1, weights=sign*part*density, minlength=n_grid)
        light = np.cumsum(change)*WAKE_GRID_STEP

        # Blur it with the point spread function
        offset = np.arange(-int(3*self.psf[1]/WAKE_GRID_STEP), int(3*self.psf[1]/WAKE_GRID_STEP) + 1) \
            *WAKE_GRID_STEP
        kernel = pointSpread(offset, *self.psf)

        return begin + np.arange(n_grid)*WAKE_GRID_STEP, scipy.signal.fftconvolve(light, kernel, mode='same')



def lightExtent(wake):
    """ Compute over which length the light of every simulated fragment is spread.

    MetSim releases the eroded grains once in every time step, which makes separate groups of grains along the
    wake. In reality the grains are released all the time, so the light of a group is spread halfway to the
    groups of the same grains released before and after it.

    Arguments:
        wake: [Wake object] Simulated wake.

    Return:
        back, front: [tuple of ndarrays] Ends of the light of every fragment, relative to the leading fragment
            (m).
    """

    # The lag of a grain grows about with the square of the time since its release, so take the points halfway
    #   between the groups in the square root of the lag
    length = wake.length_points
    root = np.sign(length)*np.sqrt(np.abs(length))
    back_gap, front_gap = np.zeros(len(length)), np.zeros(len(length))

    # Sort the fragments by the initial mass, and by the length for the same mass
    mass = np.array([frag.m_init for frag in wake.frag_list])
    order = np.lexsort((length, mass))
    same = np.isclose(mass[order][1:], mass[order][:-1], rtol=1e-9, atol=0)
    gap = np.where(same, np.diff(root[order]), 0.0)
    back_gap[order[1:]], front_gap[order[:-1]] = gap, gap

    # Use the gap of the other side for the first and the last group, and do not bridge the breaks in the
    #   erosion
    back_gap, front_gap = np.where(back_gap > 0, back_gap, front_gap), \
        np.where(front_gap > 0, front_gap, back_gap)
    back_gap, front_gap = np.minimum(back_gap, 2*front_gap), np.minimum(front_gap, 2*back_gap)

    back_root, front_root = root - back_gap/2, root + front_gap/2
    back, front = np.sign(back_root)*back_root**2, np.sign(front_root)*front_root**2

    # Spread the light at least over one step of the grid
    missing = np.clip(WAKE_GRID_STEP - (front - back), 0, None)

    return back - missing/2, front + missing/2



def pointSpread(x, core, halo, halo_part):
    """ Point spread function made of a narrow and a wide Gaussian.

    Arguments:
        x: [ndarray] Distance from the center (m).
        core: [float] Standard deviation of the narrow part (m).
        halo: [float] Standard deviation of the wide part (m).
        halo_part: [float] Part of the light in the wide part.

    Return:
        [ndarray] Light per unit length.
    """

    return ((1.0 - halo_part)*np.exp(-0.5*(x/core)**2)/core + halo_part*np.exp(-0.5*(x/halo)**2)/halo) \
        /np.sqrt(2*np.pi)



def measurePointSpread(profiles):
    """ Measure the point spread function on the front side of the wakes, where there is only the light of the
        leading fragment.

    Arguments:
        profiles: [list of WakeProfile objects] Profiles of one site, with the background noise.

    Return:
        psf: [tuple] Widths of the narrow and the wide part (m), and the part of the light in the wide one.
            None if it cannot be measured.
    """

    psf_list = []
    for profile in profiles:

        # Skip the profiles without a bright leading fragment
        signal = profile.smoothIntensity()
        peak_length = profile.length[np.argmax(signal)]
        front = profile.length > peak_length - 2.0
        if (np.max(signal) < 20*profile.noise_floor) or (abs(peak_length) > 12.0) or (np.sum(front) < 15):
            continue

        length, intensity = profile.length[front] - peak_length, profile.intensity[front]/np.max(signal)
        noise = np.hypot(profile.noise_floor/np.max(signal), 0.05*np.clip(intensity, 0, None))

        # Fit the brightness, the position, the point spread function and the background
        def residuals(params):
            scale, center, core, halo, halo_part, background = params
            return (scale*pointSpread(length - center, core, halo, halo_part) + background - intensity)/noise

        fit = scipy.optimize.least_squares(residuals, [10.0, 0.0, 3.0, 20.0, 0.4, 0.0], \
            bounds=([0, -10, 1, 8, 0, -0.1], [1000, 10, 10, 50, 0.9, 0.1]), x_scale=[10, 1, 1, 10, 0.1, 0.01])
        psf_list.append(fit.x[2:5])

    if len(psf_list) < 3:
        return None

    # The grains close to the leading fragment can only make it look wider
    psf_list = np.array(psf_list)

    return float(np.percentile(psf_list[:, 0], 30)), float(np.median(psf_list[:, 1])), \
        float(np.median(psf_list[:, 2]))



def measureBackgroundNoise(profiles):
    """ Measure the noise of the background far in front of the meteor.

    Arguments:
        profiles: [list of WakeProfile objects] Profiles of one site.

    Return:
        [float] Standard deviation, in the units of the intensity.
    """

    variances = []
    for profile in profiles:

        # Take the last points in front of the meteor, and remove their slope
        n_front = min(20, max(6, int(np.sum(profile.length > 25.0))))
        length, intensity = profile.length[-n_front:], profile.intensity[-n_front:]
        residuals = intensity - np.polyval(np.polyfit(length, intensity, 1), length)
        variances.append(np.sum(residuals**2)/(n_front - 2))

    return float(np.sqrt(np.median(variances)))



def loadWakeProfiles(traj, wake_dir, psf=None):
    """ Load the wake profiles measured with mirfit.

    Arguments:
        traj: [Trajectory object] Trajectory with the sites on which the wake was measured.
        wake_dir: [str] Path to the folder with the wid_<site>_<frame>.txt files.

    Keyword arguments:
        psf: [tuple] Widths of the narrow and the wide part of the point spread function (m), and the part of
            the light in the wide one. None by default, in which case it is measured for every site.

    Return:
        [list of WakeProfile objects] Profiles, from the highest to the lowest.
    """

    profiles = []
    for file_path in sorted(glob.glob(os.path.join(wake_dir, 'wid_*_*.txt'))):

        # Load the file without its messages
        with contextlib.redirect_stdout(io.StringIO()):
            container = loadWakeFile(traj, file_path)

        if container is None:
            continue

        # Take the height at the leading fragment
        numbers = np.array([point.n for point in container.points])
        height = container.points[np.argmin(np.abs(numbers))].ht

        # The lengths in the files are positive behind the leading fragment
        length = -np.array([point.leading_frag_length for point in container.points])
        intensity = np.array([point.intens_sum for point in container.points])

        # Use the part of the wake close to the leading fragment
        used = np.isfinite(length) & np.isfinite(intensity) & (length > -WAKE_LENGTH_BEHIND) \
            & (length < WAKE_LENGTH_FRONT)
        if np.sum(used) < WAKE_MIN_POINTS:
            continue

        profiles.append(WakeProfile(container.site_id, container.frame_n, height, length[used], \
            intensity[used]))

    # Measure the noise and the point spread function of every site
    for site_id in sorted(set([profile.site_id for profile in profiles])):

        site_profiles = [profile for profile in profiles if profile.site_id == site_id]
        noise_floor = measureBackgroundNoise(site_profiles)
        for profile in site_profiles:
            profile.noise_floor = noise_floor

        site_psf = psf
        if site_psf is None:
            site_psf = measurePointSpread(site_profiles)
            if site_psf is None:
                print("NOTE: The point spread function of site {:s} cannot be measured, using the " \
                    "default.".format(site_id))
                site_psf = WAKE_PSF

        print("Wake of site {:s}: {:d} profiles, noise {:.0f}, point spread function {:.1f} m and {:.0f} m " \
            "with {:.0f}% of the light".format(site_id, len(site_profiles), noise_floor, site_psf[0], site_psf[1], \
            100*site_psf[2]))
        for profile in site_profiles:
            profile.psf = tuple(site_psf)

    return sorted(profiles, key=lambda profile: -profile.height)



def wakeHeightsToSimulate(profiles, const):
    """ Compute the heights at which MetSim has to save the wake, so that there is a step just before and just
        after every measured height.

    Arguments:
        profiles: [list of WakeProfile objects] Measured profiles.
        const: [Constants object] Constants of the simulation.

    Return:
        [list] Heights (m).
    """

    # The light of a step comes from its middle, and the steps are the longest at the beginning
    half_step = 0.5*const.dt*const.v_init*np.cos(const.zenith_angle)

    return [profile.height + shift for profile in profiles for shift in (half_step, -half_step)]



def matchWakes(profiles, simulation_results):
    """ Find the simulated wakes just above and below every measured profile.

    Arguments:
        profiles: [list of WakeProfile objects] Measured profiles.
        simulation_results: [SimulationResults object] Simulation with the wakes.

    Return:
        [list] For every profile a list of simulated wakes and their weights, which add up to 1. The list is
            empty if the simulated meteoroid did not reach the height.
    """

    # Take the heights in the middle of the steps, where the light comes from
    const = simulation_results.const
    half_step = 0.5*const.dt*np.cos(const.zenith_angle)
    wakes = [(height + half_step*vel, wake) for height, vel, wake in \
        zip(simulation_results.leading_frag_height_arr, simulation_results.leading_frag_vel_arr, \
        simulation_results.wake_results) if wake is not None]
    heights = np.array([height for height, _ in wakes])

    matched = []
    for profile in profiles:

        above, below = np.where(heights > profile.height)[0], np.where(heights <= profile.height)[0]

        if len(below) == 0:
            matched.append([])
            continue

        # Interpolate linearly between the two steps
        below = below[np.argmax(heights[below])]
        if len(above) == 0:
            matched.append([(wakes[below][1], 1.0)])
            continue

        above = above[np.argmin(heights[above])]
        weight = (profile.height - heights[below])/(heights[above] - heights[below])
        matched.append([(wakes[above][1], weight), (wakes[below][1], 1.0 - weight)])

    return matched



def logLikelihoodWake(simulation_results, profiles, noise_wake):
    """ Compute the log likelihood of all measured wake profiles.

    Arguments:
        simulation_results: [SimulationResults object] Simulation with the wakes.
        profiles: [list of WakeProfile objects] Measured profiles.
        noise_wake: [float] Relative error of the wake.

    Return:
        [float] Logarithm of the likelihood.
    """

    log_likelihood = 0.0
    for profile, wakes in zip(profiles, matchWakes(profiles, simulation_results)):
        sim_length, sim_luminosity = profile.simulatedProfile(wakes)
        log_likelihood += profile.logLikelihood(sim_length, sim_luminosity, noise_wake)

    return log_likelihood
