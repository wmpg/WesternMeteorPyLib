""" Loading of the measured wake profiles and their comparison with the simulated wake. """

from __future__ import print_function, division, absolute_import

import contextlib
import glob
import hashlib
import io
import os
import re
import shutil

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.signal

from wmpl.MetSim.GUI import loadWakeFile, wakeStation
from wmpl.Utils.Math import angleBetweenSphericalCoords, scaleByNoise
from wmpl.Utils.Pickling import loadPickle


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

# Standard deviation of the natural logarithm of the brightness scale around the measured peak, and of the
#   background in units of its noise
WAKE_SCALE_SIGMA = 1.0
WAKE_BACKGROUND_SIGMA = 5.0

# Number of fitted profiles
WAKE_N_PROFILES = 10

# Largest median angle between the leading fragments in the wake files and the picks of the meteor (deg)
WAKE_MAX_SEPARATION = 0.1

# Folder in the output folder to which the wake files are copied
WAKE_COPY_FOLDER = 'wake_files'

# Fewest points of a profile
WAKE_MIN_POINTS = 20

# Widths of the narrow and the wide part of the point spread function (m), and the part of the light in the
#   wide one
WAKE_PSF = (3.5, 20.0, 0.4)

# Median widths of both parts in units of the spacing of the points, used if they cannot be measured
WAKE_PSF_SPACINGS = (2.6, 13.7)

# Limits of the widths of both parts (m)
WAKE_PSF_CORE_RANGE = (1.0, 10.0)
WAKE_PSF_HALO_RANGE = (8.0, 50.0)

# Fewest points in front of the leading fragment from which the point spread function is measured
WAKE_PSF_MIN_POINTS = 8

# Longest time step of a simulation with the wake (s)
WAKE_MAX_DT = 0.005

# Usual relative error of the wake, and its range if it is not in the prior file
WAKE_NOISE = 0.2
WAKE_NOISE_RANGE = (0.02, 1.0)

# Spacing of the grid on which the simulated wake is computed (m)
WAKE_GRID_STEP = 0.25



class WakeError(ValueError):
    """ Raised if the wake profiles cannot be used. """



class WakeProfile(object):
    def __init__(self, site_id, frame_n, height, length, intensity, noise_floor=None, psf=WAKE_PSF, \
        fitted=True):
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
            fitted: [bool] Use the profile in the likelihood, and not only in the plots. True by default.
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
        self.fitted = bool(fitted)

        self.prepared = None



    def __getstate__(self):
        """ Leave out the correlation matrices, which are computed again when they are needed. """

        state = dict(self.__dict__)
        state['prepared'] = None

        return state



    def toDict(self):
        """ Return the measurements as a dictionary which can be saved to JSON. """

        return {'site_id': self.site_id, 'frame_n': self.frame_n, 'height': self.height, \
            'length': self.length.tolist(), 'intensity': self.intensity.tolist(), \
            'noise_floor': self.noise_floor, 'psf': list(self.psf), \
            'fitted': self.fitted}



    def smoothIntensity(self):
        """ Smooth the profile, to get the brightness to which the relative error applies.

        Return:
            [ndarray] Smoothed intensity, not below zero.
        """

        # Average the neighbouring points with a Gaussian as wide as the point spread function
        weights = np.exp(-0.5*((self.length[:, np.newaxis] - self.length)/WAKE_PSF[0])**2)

        return np.clip(weights.dot(self.intensity)/np.sum(weights, axis=1), 0, None)



    def prepare(self):
        """ Compute what does not depend on the simulation: the smoothed brightness and how the noise of the
            background and the relative error are correlated between the points.
        """

        distance = np.abs(self.length[:, np.newaxis] - self.length)

        floor_corr = WAKE_WHITE_NOISE*np.eye(len(self.length)) \
            + (1.0 - WAKE_WHITE_NOISE)*np.exp(-distance/WAKE_NOISE_CORRELATION)
        error_corr = np.exp(-distance/WAKE_ERROR_CORRELATION)

        self.prepared = (self.smoothIntensity(), floor_corr, error_corr)



    def logLikelihood(self, sim_length, sim_luminosity, noise_wake, return_fit=False):
        """ Compute the log likelihood of the profile for a simulated wake.

        The difference is relative to the brightness for the bright points and absolute for the faint ones,
        see scaleByNoise. The brightness scale and the background of the camera are not known, and the leading
        fragment is not measured exactly, so the likelihood is integrated over all three. The first two are
        assumed to have a normal distribution around the best values.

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

        if self.prepared is None:
            self.prepare()

        signal, floor_corr, error_corr = self.prepared
        noise_floor = self.noise_floor

        # Weigh the background noise and the relative error by their part in the noise of every point
        total_noise = np.hypot(noise_floor, noise_wake*signal)
        floor_part, error_part = noise_floor/total_noise, noise_wake*signal/total_noise
        cholesky = np.linalg.cholesky(np.outer(floor_part, floor_part)*floor_corr \
            + np.outer(error_part, error_part)*error_corr)

        # Use a prior for the logarithm of the brightness scale and for the background
        log_peak = np.log(np.max(signal))
        scale_precision = 1.0/WAKE_SCALE_SIGMA**2
        background_precision = 1.0/(WAKE_BACKGROUND_SIGMA*noise_floor)**2

        # Compute the terms which do not depend on the simulation
        observed = scaleByNoise(self.intensity, noise_floor, noise_wake)
        constant = 0.5*np.log(scale_precision*background_precision) - np.sum(np.log(np.diag(cholesky))) \
            - np.sum(np.log(np.hypot(noise_floor, noise_wake*self.intensity))) \
            - 0.5*len(self.length)*np.log(2*np.pi)

        # Normalize the simulated wake
        if (sim_length is None) or (not np.max(sim_luminosity) > 0):
            sim_length, sim_luminosity = np.array([-1.0, 1.0]), np.zeros(2)
        else:
            sim_luminosity = sim_luminosity/np.max(sim_luminosity)

        def shiftLikelihood(shifts, n_steps):

            model = np.interp(self.length[:, np.newaxis] - shifts, sim_length, sim_luminosity, left=0, \
                right=0)
            log_scale, background = np.full(len(shifts), log_peak), np.zeros(len(shifts))

            # Find the best scale and background of every shift with the Gauss-Newton method
            for i in range(n_steps + 1):

                # Compute the residuals and their derivatives, without the correlation of the noise
                light = np.exp(log_scale)*model
                slope = 1.0/np.hypot(noise_floor, noise_wake*(light + background))
                residuals = observed[:, np.newaxis] \
                    - scaleByNoise(light + background, noise_floor, noise_wake)
                residuals, d_scale, d_background = np.split(scipy.linalg.solve_triangular(cholesky, \
                    np.hstack([residuals, slope*light, slope]), lower=True, check_finite=False), 3, axis=1)

                # Compute the second derivatives
                h_scale = np.sum(d_scale**2, axis=0) + scale_precision
                h_background = np.sum(d_background**2, axis=0) + background_precision
                h_both = np.sum(d_scale*d_background, axis=0)
                det = h_scale*h_background - h_both**2

                if i == n_steps:
                    break

                # Move to the best values
                g_scale = np.sum(d_scale*residuals, axis=0) - scale_precision*(log_scale - log_peak)
                g_background = np.sum(d_background*residuals, axis=0) - background_precision*background
                log_scale = log_scale + np.clip((h_background*g_scale - h_both*g_background)/det, -1, 1)
                background = background + (h_scale*g_background - h_both*g_scale)/det

            chi2 = np.sum(residuals**2, axis=0) + scale_precision*(log_scale - log_peak)**2 \
                + background_precision*background**2

            return constant - 0.5*chi2 - 0.5*np.log(det), np.exp(log_scale), background

        # Find the best shift on a coarse grid, and integrate over a finer one around it
        shifts = np.arange(-WAKE_MAX_SHIFT, WAKE_MAX_SHIFT + 0.5, 1.0)
        coarse, _, _ = shiftLikelihood(shifts, 6)
        fine_shifts = shifts[np.argmax(coarse)] + np.arange(-1.5, 1.51, 0.1)
        fine_shifts = fine_shifts[np.abs(fine_shifts) < WAKE_MAX_SHIFT + 0.05]
        fine, scale, background = shiftLikelihood(fine_shifts, 10)

        # Add up the coarse grid outside of the fine one
        outside = np.abs(shifts - shifts[np.argmax(coarse)]) > 1.5
        terms = np.append(fine + np.log(0.1), coarse[outside])
        log_likelihood = np.logaddexp.reduce(terms) - np.log(2*WAKE_MAX_SHIFT)

        if return_fit:
            best = np.argmax(fine)
            return log_likelihood, (fine_shifts[best], scale[best], background[best])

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
    mass = wake.mass_init_points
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
    """ Measure the point spread function on the front side of the wakes, where there is mostly the light of
        the leading fragment.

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
        if (np.max(signal) < 20*profile.noise_floor) or (abs(peak_length) > 12.0) \
            or (np.sum(front) < WAKE_PSF_MIN_POINTS):
            continue

        length, intensity = profile.length[front] - peak_length, profile.intensity[front]/np.max(signal)
        noise_floor = profile.noise_floor/np.max(signal)
        noise = np.hypot(noise_floor, 0.05*np.clip(intensity, 0, None))

        # Fit the brightness, the position, the point spread function and the background, which could take the
        #   light of the wide part if it was not limited to its noise
        def residuals(params):
            scale, center, core, halo, halo_part, background = params
            return (scale*pointSpread(length - center, core, halo, halo_part) + background - intensity)/noise

        fit = scipy.optimize.least_squares(residuals, [10.0, 0.0, 3.0, 20.0, 0.4, 0.0], \
            bounds=([0, -10, WAKE_PSF_CORE_RANGE[0], WAKE_PSF_HALO_RANGE[0], 0, -noise_floor], \
                [1000, 10, WAKE_PSF_CORE_RANGE[1], WAKE_PSF_HALO_RANGE[1], 0.9, noise_floor]), \
            x_scale=[10, 1, 1, 10, 0.1, noise_floor])
        psf_list.append(fit.x[2:5])

    if len(psf_list) < 3:
        return None

    # The grains close to the leading fragment can only make it look wider
    psf_list = np.array(psf_list)

    return float(np.percentile(psf_list[:, 0], 30)), float(np.median(psf_list[:, 1])), \
        float(np.median(psf_list[:, 2]))



def defaultPointSpread(profiles):
    """ Compute the usual point spread function of a site from the spacing of the points along the wake, which
        is larger where the track is foreshortened.

    Arguments:
        profiles: [list of WakeProfile objects] Profiles of one site.

    Return:
        psf: [tuple] Widths of the narrow and the wide part (m), and the part of the light in the wide one.
    """

    spacing = np.median([np.median(np.abs(np.diff(profile.length))) for profile in profiles])

    return float(np.clip(WAKE_PSF_SPACINGS[0]*spacing, *WAKE_PSF_CORE_RANGE)), \
        float(np.clip(WAKE_PSF_SPACINGS[1]*spacing, *WAKE_PSF_HALO_RANGE)), WAKE_PSF[2]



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



def chooseWakeProfiles(profiles, n_profiles):
    """ Choose the profiles which are fitted, and mark the others as not fitted.

    The neighbouring frames show almost the same wake. The profiles of every site are split by height into
    parts with the same number of profiles, and the one with the brightest leading fragment compared to the
    noise is taken from every part. A site with few profiles leaves the rest of its share to the others.

    Arguments:
        profiles: [list of WakeProfile objects] Profiles with the background noise.
        n_profiles: [int] Number of fitted profiles of all sites together. All are fitted if it is 0.
    """

    if (n_profiles <= 0) or (n_profiles >= len(profiles)):
        return

    # Sort the profiles of every site by height
    site_ids = sorted(set([profile.site_id for profile in profiles]))
    sites = [sorted([profile for profile in profiles if profile.site_id == site_id], \
        key=lambda profile: -profile.height) for site_id in site_ids]

    # Divide the profiles between the sites in turns, with at least one for each
    n_parts = [1]*len(sites)
    while sum(n_parts) < n_profiles:
        available = [i for i in range(len(sites)) if n_parts[i] < len(sites[i])]
        i = min(available, key=lambda i: n_parts[i])
        n_parts[i] += 1

    for site_profiles, n_site in zip(sites, n_parts):

        # Take the brightness at the leading fragment, as there may be a star further away
        snr = np.array([np.max(profile.smoothIntensity()[np.abs(profile.length) < WAKE_MAX_SHIFT], \
            initial=0)/profile.noise_floor for profile in site_profiles])

        for profile in site_profiles:
            profile.fitted = False

        for part in np.array_split(np.arange(len(site_profiles)), n_site):
            site_profiles[part[np.argmax(snr[part])]].fitted = True



def findWakeFiles(traj, wake_dir):
    """ Find the wake files of the sites in the trajectory.

    Arguments:
        traj: [Trajectory object] Trajectory.
        wake_dir: [str] Path to the folder with the wid_<site>_<frame>.txt files.

    Return:
        wake_files: [list of str] Paths to the files, sorted by name.
    """

    wake_files = []
    for file_path in sorted(glob.glob(os.path.join(glob.escape(wake_dir), 'wid_*_*.txt'))):

        # Take the site as loadWakeFile does, without the zeros in front, and skip the copies of the files
        match = re.match(r'wid_(\d+)_\d+\.txt$', os.path.basename(file_path))
        if match and (wakeStation(traj, str(int(match.group(1)))) is not None):
            wake_files.append(file_path)

    return wake_files



def isWakeOfTrajectory(traj, wake_files):
    """ Check that the wake was measured on the meteor of the trajectory. The wake files only have the numbers
        of the site and the frame, so the directions of the leading fragment are compared with the picks. They
        have to agree for one site, as the picks of the other one can be from a different plate.

    Arguments:
        traj: [Trajectory object] Trajectory.
        wake_files: [list of str] Paths to the wake files of the sites in the trajectory.

    Return:
        [bool] True if the leading fragments are on the track of the meteor.
    """

    separations = {}
    for file_path in wake_files:

        site_id = str(int(os.path.basename(file_path).split('_')[1]))
        obs = wakeStation(traj, site_id)

        with open(file_path) as f:
            for line in f:
                values = line.split()
                if len(values) and (values[0] == '0'):

                    # The files have the zenith angle, and the azimuth +N of due E
                    elev = np.pi/2 - np.radians(float(values[1]))
                    azim = np.pi/2 - np.radians(float(values[2]))
                    if np.isfinite(elev) and np.isfinite(azim):
                        separations.setdefault(site_id, []).append(np.min(angleBetweenSphericalCoords(elev, \
                            azim, np.array(obs.elev_data), np.array(obs.azim_data))))

    return any([np.degrees(np.median(site)) < WAKE_MAX_SEPARATION for site in separations.values()])



def findWakeFolder(file_paths):
    """ Find the folder with the wake files of an event, in the folders of its pickle files and in all their
        subfolders. In an output folder, it is the copy of the files which the last run used.

    Arguments:
        file_paths: [list of str] Paths to the files with the observations.

    Return:
        [str] Path to the folder, an empty string if there is none.
    """

    # Find all folders with wake files
    folders = []
    for file_path in file_paths:
        event_folder = os.path.dirname(file_path) or '.'
        for folder, subfolders, names in os.walk(event_folder):

            # Skip the copies in the output folders of other runs
            if (folder != event_folder) and (WAKE_COPY_FOLDER in subfolders):
                subfolders.remove(WAKE_COPY_FOLDER)

            if any([name.startswith('wid_') for name in names]) and (folder not in folders):
                folders.append(folder)

    if not folders:
        return ""

    # Take the folders with the wake of this meteor, and those with the same files only once
    wake_folders = {}
    for file_path in [path for path in file_paths if path.endswith('.pickle')]:

        # Use the first trajectory which has the sites of the wake
        if wake_folders:
            break

        traj = loadPickle(*os.path.split(file_path))
        for folder in sorted(folders):

            wake_files = findWakeFiles(traj, folder)
            if wake_files and isWakeOfTrajectory(traj, wake_files):

                if os.path.basename(folder) == WAKE_COPY_FOLDER:
                    return folder

                wake_folders.setdefault(wakeFilesHash(wake_files), folder)

    if not wake_folders:
        print("NOTE: The wake files in {:s} are not used, as they do not have the sites or the track of this " \
            "meteor. Use --wake if they belong to it.".format(", ".join(sorted(folders))))
        return ""

    if len(wake_folders) > 1:
        raise WakeError("There are several folders with the wake: {:s}. Choose one with --wake.".format( \
            ", ".join(wake_folders.values())))

    return list(wake_folders.values())[0]



def copyWakeFiles(wake_files, out_folder):
    """ Copy the wake files to the output folder, so that the run can be resumed and plotted without the
        original ones, e.g. on another computer.

    Arguments:
        wake_files: [list of str] Paths to the files, which are all in the same folder.
        out_folder: [str] Path to the output folder.

    Return:
        [list of str] Paths to the wake files in the output folder, or an empty list if there are no existing
            files to copy.
    """

    if (wake_files is None) or (len(wake_files) == 0):
        return []

    wake_files = [str(file_path) for file_path in wake_files if os.path.isfile(str(file_path))]
    if not wake_files:
        return []

    # The files are found without a copy if they are already in the output folder
    wake_dir, out_dir = [os.path.join(os.path.realpath(folder), '') for folder in \
        (os.path.dirname(wake_files[0]), out_folder)]
    if wake_dir.startswith(out_dir):
        return wake_files

    copy_folder = os.path.join(out_folder, WAKE_COPY_FOLDER)
    os.makedirs(copy_folder, exist_ok=True)

    # Remove the files of an earlier run with another wake
    names = [os.path.basename(file_path) for file_path in wake_files]
    for file_path in glob.glob(os.path.join(glob.escape(copy_folder), 'wid_*')):
        if os.path.basename(file_path) not in names:
            os.remove(file_path)

    copied_files = []
    for file_path in wake_files:
        shutil.copy(file_path, copy_folder)
        copied_files.append(os.path.join(copy_folder, os.path.basename(file_path)))

    print("Wake files copied to output folder:", copy_folder)

    return copied_files



def wakeFilesHash(wake_files):
    """ Compute a hash of the content of the wake files.

    Arguments:
        wake_files: [list of str] Paths to the files.

    Return:
        [str] Hash.
    """

    content = hashlib.md5()
    for file_path in wake_files:
        with open(file_path, 'rb') as f:
            content.update(f.read())

    return content.hexdigest()



def loadWakeProfiles(traj, wake_dir, psf=None, n_profiles=WAKE_N_PROFILES):
    """ Load the wake profiles measured with mirfit.

    Arguments:
        traj: [Trajectory object] Trajectory with the sites on which the wake was measured.
        wake_dir: [str] Path to the folder with the wid_<site>_<frame>.txt files.

    Keyword arguments:
        psf: [tuple] Widths of the narrow and the wide part of the point spread function (m), and the part of
            the light in the wide one. None by default, in which case it is measured for every site.
        n_profiles: [int] Number of fitted profiles, 0 for all. WAKE_N_PROFILES by default.

    Return:
        [list of WakeProfile objects] Profiles, from the highest to the lowest.
    """

    profiles = []
    wake_files = findWakeFiles(traj, wake_dir)
    for file_path in wake_files:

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
        if (np.sum(used) < WAKE_MIN_POINTS) or (not np.any(intensity[used] > 0)):
            continue

        profiles.append(WakeProfile(container.site_id, container.frame_n, height, length[used], \
            intensity[used]))

    if len(profiles) < len(wake_files):
        print("NOTE: {:d} of {:d} wake files are not used, as they are empty, have no light or have fewer " \
            "than {:d} points near the leading fragment.".format(len(wake_files) - len(profiles), \
            len(wake_files), WAKE_MIN_POINTS))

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
                    "usual one for the spacing of its points.".format(site_id))
                site_psf = defaultPointSpread(site_profiles)

        print("Wake of site {:s}: {:d} profiles, noise {:.0f}, point spread function {:.1f} m and {:.0f} m " \
            "with {:.0f}% of the light".format(site_id, len(site_profiles), noise_floor, *site_psf[:2], \
            100*site_psf[2]))

        for profile in site_profiles:
            profile.psf = tuple(site_psf)

    chooseWakeProfiles(profiles, n_profiles)

    if profiles:
        print("Chosen {:d} of {:d} wake profiles for the fit".format( \
            sum([profile.fitted for profile in profiles]), len(profiles)))

    return sorted(profiles, key=lambda profile: -profile.height)



def wakeExtension(profiles):
    """ Compute the length of the wake which MetSim has to save, with the light which is blurred into the
        compared part.

    Arguments:
        profiles: [list of WakeProfile objects] Measured profiles.

    Return:
        [float] Length (m).
    """

    return WAKE_LENGTH_BEHIND + WAKE_MAX_SHIFT + 5*max([profile.psf[1] for profile in profiles])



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



def bestWakeNoise(simulation_results, profiles):
    """ Find the relative error of the wake for which a simulation is the most likely.

    Arguments:
        simulation_results: [SimulationResults object] Simulation with the wakes.
        profiles: [list of WakeProfile objects] Measured profiles.

    Return:
        [float] Relative error, within WAKE_NOISE_RANGE.
    """

    fit = scipy.optimize.minimize_scalar(lambda log_noise: \
        -logLikelihoodWake(simulation_results, profiles, 10**log_noise), \
        bounds=np.log10(WAKE_NOISE_RANGE), method='bounded', options={'xatol': 0.01})

    return float(10**fit.x)



def logLikelihoodWake(simulation_results, profiles, noise_wake):
    """ Compute the log likelihood of the fitted wake profiles.

    Arguments:
        simulation_results: [SimulationResults object] Simulation with the wakes.
        profiles: [list of WakeProfile objects] Measured profiles.
        noise_wake: [float] Relative error of the wake.

    Return:
        [float] Logarithm of the likelihood.
    """

    profiles = [profile for profile in profiles if profile.fitted]

    log_likelihood = 0.0
    for profile, wakes in zip(profiles, matchWakes(profiles, simulation_results)):
        sim_length, sim_luminosity = profile.simulatedProfile(wakes)
        log_likelihood += profile.logLikelihood(sim_length, sim_luminosity, noise_wake)

    return log_likelihood
