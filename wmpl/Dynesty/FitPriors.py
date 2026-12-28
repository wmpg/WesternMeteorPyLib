""" Make the prior files of the MetSim nested sampling from a manual MetSim fit. """

from __future__ import print_function, division, absolute_import

import copy
import os
from collections import defaultdict

import numpy as np

from wmpl.Dynesty.Priors import FINAL_MASS_PARAMETERS
from wmpl.MetSim.GUI import copyConstants, loadConstants
from wmpl.MetSim.MetSimErosion import constantsToInertial


# Settings which are taken from the manual fit and are never sampled
FIT_SETTINGS = ('shape_factor', 'shape_change_coeff', 'mu', 'lum_eff_type', 'lum_eff', 'dt', 'h_init', \
    'r_earth', 'm_kill', 'v_kill', 'h_kill', 'len_kill', 'P_0m', 'erosion_on', 'erosion_bins_per_10mass', \
    'erosion_grain_distribution', 'disruption_on')

# Highest speed at which the simulation is stopped (m/s)
V_KILL_MAX = 1000

# Ranges of the parameters around the value of the manual fit:
#   - norm: normal distribution with the given standard deviation
#   - factor: from the value divided by the factor to the value times the factor, uniform in the logarithm
#   - width: the value plus and minus the width
# The last two values are the limits of the range
MAIN_RANGES = {
    'v_init': ('norm', 500, None, None),
    'zenith_angle': ('norm', 0.01, None, None),
    'm_init': ('factor', 5, None, None),
    'rho': ('factor', 2, 100, 8000),
    'sigma': ('factor', 5, None, None),
    'gamma': ('factor', 1.5, None, None),
    'rho_grain': ('width', 500, 1000, 8000)}

EROSION_RANGES = {
    'erosion_height_start': ('width', 3000, None, None),
    'erosion_coeff': ('factor', 10, None, None),
    'erosion_mass_index': ('width', 0.5, 1, 3),
    'erosion_mass_min': ('factor', 10, None, None),
    'erosion_mass_max': ('factor', 10, None, None)}

EROSION_CHANGE_RANGES = {
    'erosion_height_change': ('width', 3000, None, None),
    'erosion_rho_change': ('factor', 2, 100, 8000),
    'erosion_sigma_change': ('factor', 5, None, None),
    'erosion_coeff_change': ('factor', 10, None, None)}

DISRUPTION_RANGES = {
    'compressive_strength': ('factor', 10, None, None),
    'disruption_erosion_coeff': ('factor', 10, None, None),
    'disruption_mass_index': ('width', 0.5, 1, 3),
    'disruption_mass_min_ratio': ('factor', 3, None, 1),
    'disruption_mass_max_ratio': ('factor', 3, None, 1),
    'disruption_mass_grain_ratio': ('width', 0.25, 0, 1)}

FRAGMENTATION_RANGES = {
    'height': ('width', 3000, None, None),
    'mass_percent': ('factor', 2, None, 100),
    'sigma': ('factor', 5, None, None),
    'gamma': ('factor', 1.5, None, None),
    'erosion_coeff': ('factor', 10, None, None),
    'grain_mass_min': ('factor', 10, None, None),
    'grain_mass_max': ('factor', 10, None, None),
    'mass_index': ('width', 0.5, 1, 3)}

# Kinds of the priors which can be chosen by the kinds of the usual ranges
PRIOR_KINDS = {'norm': 'norm', 'factor': 'log', 'width': 'uniform'}

# Limits of the parameters with a normal prior, in standard deviations from the mean
NORMAL_PRIOR_LIMIT = 3.0

# Parameters which are kept equal to another one if they are equal in the manual fit
TIED_PARAMETERS = {'erosion_rho_change': 'rho', 'erosion_sigma_change': 'sigma', \
    'erosion_coeff_change': 'erosion_coeff', 'disruption_erosion_coeff': 'erosion_coeff'}

# Parameters which are only sampled if they are chosen
SAMPLED_IF_CHOSEN = ('zenith_angle', 'gamma', 'rho_grain')

# Parameters of the types of fragmentation entries
FRAGMENTATION_PARAMETERS = {
    'M': ('sigma', 'gamma', 'erosion_coeff', 'grain_mass_min', 'grain_mass_max', 'mass_index'),
    'A': ('sigma', 'gamma'),
    'F': ('number', 'mass_percent', 'sigma', 'gamma'),
    'EF': ('number', 'mass_percent', 'sigma', 'gamma', 'erosion_coeff', 'grain_mass_min', 'grain_mass_max', \
        'mass_index'),
    'D': ('mass_percent', 'gamma', 'grain_mass_min', 'grain_mass_max', 'mass_index')}

# The noise of the manual fit is not known, and is larger than the scatter of the measurements if the model
#   does not follow all details of a fireball
NOISE_LINES = ('noise_lag,n_lag0/3,n_lag0*100,log', 'noise_lum,n_lum0/3,np.maximum(n_lum0*100,lum_max),log')

# Noise of the light curve of a fireball which brightens by many magnitudes, with a constant noise for the
#   faint points, which can be well below the scatter of the bright ones, and a noise relative to the
#   luminosity
REL_NOISE_LINES = ('noise_lum,np.minimum(n_lum0/3,lum_min/10),np.maximum(n_lum0*100,lum_max),log', \
    'noise_lum_rel,0.001,1,log')


# The reported height of the peak of a USG light curve is not exact, 1 km is used as its standard deviation
USG_PEAK_LINE = 'peak_height,1000,h_peak,norm'

# Noise of the USG light curve, with a constant noise floor and an error relative to the luminosity
USG_NOISE_LINES = ('noise_lum,n_lum0,fix', 'noise_lum_rel,0.001,1,log')



class FitPriorsError(ValueError):
    """ The priors cannot be made from the manual fit. """



def priorRange(value, value_range):
    """ Compute the range of a parameter around the value of the manual fit.

    Arguments:
        value: [float] Value of the manual fit.
        value_range: [tuple] Kind and size of the range, and its limits, see MAIN_RANGES.

    Return:
        range_min, range_max, flag: [tuple] Limits of the range, or the standard deviation and the mean for
            the normal distribution, and the flag of the prior file. None if there is no range around the
            value.
    """

    kind, size, limit_min, limit_max = value_range

    if kind == 'norm':
        return size, value, 'norm'

    if kind == 'factor':

        # There is no range in the logarithm around zero
        if value <= 0:
            return None

        range_min, range_max, flag = value/size, value*size, 'log'

    else:
        range_min, range_max, flag = value - size, value + size, ""

    # Keep the value of the manual fit in the range if it is outside of the limits
    if limit_min is not None:
        range_min = max(range_min, min(limit_min, value))
    if limit_max is not None:
        range_max = min(range_max, max(limit_max, value))

    return range_min, range_max, flag



def isInRange(value, range_min, range_max):
    """ Check if a value is in a range. A value at one of the limits can be outside of it by the rounding of
        its logarithm.

    Arguments:
        value: [float] The value.
        range_min: [float] Lowest value.
        range_max: [float] Highest value.

    Return:
        [bool] True if it is in the range.
    """

    margin = 1e-9*(range_max - range_min)

    return range_min - margin <= value <= range_max + margin



def chosenRange(name, value, limits, value_range):
    """ Check the range which was chosen for a parameter.

    Arguments:
        name: [str] Name of the parameter.
        value: [float] Value of the manual fit.
        limits: [tuple] Lowest and highest value, and the kind of the prior, see priorsFromConstants.
        value_range: [tuple] Range which is used if none is chosen, see MAIN_RANGES.

    Return:
        range_min, range_max, flag: [tuple] Limits of the range, or the standard deviation and the mean for
            the normal distribution, and the flag of the prior file. If no kind is given, the logarithm is
            used for the same parameters as without a chosen range, unless the range begins at zero.
    """

    range_min, range_max = limits[:2]
    kind = limits[2] if len(limits) > 2 else None

    if kind not in (None, ) + tuple(PRIOR_KINDS.values()):
        raise FitPriorsError("The prior of {:s} has an unknown kind: {:s}".format(name, kind))

    if kind == 'norm':

        # The values are swapped when the file is read if the mean is below the standard deviation
        mean, sigma = range_min, range_max
        if not (0 < sigma < mean):
            raise FitPriorsError("The sigma of {:s}, {:g}, has to be above zero and below its mean, " \
                "{:g}".format(name, sigma, mean))

        chosenRange(name, value, (mean - NORMAL_PRIOR_LIMIT*sigma, mean + NORMAL_PRIOR_LIMIT*sigma), \
            value_range)

        return sigma, mean, 'norm'

    if not (range_min < range_max):
        raise FitPriorsError("The range of {:s} from {:g} to {:g} is empty".format(name, range_min, \
            range_max))

    if not isInRange(value, range_min, range_max):
        raise FitPriorsError("The range of {:s} from {:g} to {:g} does not include its value {:g}".format( \
            name, range_min, range_max, value))

    if (kind == 'log') and (range_min <= 0):
        raise FitPriorsError("The logarithmic range of {:s} has to begin above zero".format(name))

    if kind is None:
        kind = 'log' if (value_range[0] == 'factor') and (range_min > 0) else 'uniform'

    return range_min, range_max, 'log' if kind == 'log' else ""



def inertialRanges(const, ranges):
    """ Convert the chosen ranges of the speed and the zenith angle to the inertial frame.

    Arguments:
        const: [Constants object] Constants of the manual fit relative to the ground, with their v_rotation.
        ranges: [dict] Ranges of the parameters by their name, see priorsFromConstants.

    Return:
        [dict] The ranges with the converted speed and zenith angle.
    """

    ranges = dict(ranges)
    for name in ('v_init', 'zenith_angle'):

        if name not in ranges:
            continue

        # Convert the values at one standard deviation from the mean for a normal prior
        limits, kind = ranges[name][:2], ranges[name][2:]
        if kind == ('norm', ):
            limits = (limits[0] - limits[1], limits[0] + limits[1])

        # Take the zenith angles at the speed of the manual fit
        limits_inertial = []
        for limit in limits:
            const_limit = copy.copy(const)
            setattr(const_limit, name, limit)
            limits_inertial.append(getattr(constantsToInertial(const_limit), name))

        if kind == ('norm', ):
            lower, upper = limits_inertial
            limits_inertial = [(lower + upper)/2, (upper - lower)/2]

        ranges[name] = tuple(limits_inertial) + tuple(kind)

    return ranges



def fixedPriorLine(name, value):
    """ Write the line of the prior file for a fixed parameter.

    Arguments:
        name: [str] Name of the parameter.
        value: [float, bool, str or None] Value. None is only used in the fragmentation entries, for a value
            which the entry does not change.

    Return:
        [str] Line of the prior file.
    """

    # Convert the numpy numbers, so that they are written with all digits and without the type
    if isinstance(value, np.generic):
        value = value.item()

    return "{:s},{!r},fix".format(name, value)



def fragmentationHeightRanges(entries):
    """ Compute the ranges of the heights of the fragmentation entries. The range of an entry ends in the
        middle to the next entry at another height, so that these entries keep their order.

    Arguments:
        entries: [list] Fragmentation entries of the manual fit.

    Return:
        [list of tuple] Range of every height, see MAIN_RANGES.
    """

    _, size, _, _ = FRAGMENTATION_RANGES['height']

    height_ranges = []
    for entry in entries:

        # Take the entries in the same direction
        heights = [other.height for other in entries if other.upward_only == entry.upward_only]

        limit_min = max([(height + entry.height)/2 for height in heights if height < entry.height], \
            default=None)
        limit_max = min([(height + entry.height)/2 for height in heights if height > entry.height], \
            default=None)

        height_ranges.append(('width', size, limit_min, limit_max))

    return height_ranges



def fragmentationEntryNames(entries):
    """ Name the fragmentation entries by their type and their number, as they are when the file with the
        priors is read.

    Arguments:
        entries: [list] Fragmentation entries.

    Return:
        [list of str] Names, e.g. EF0.
    """

    entry_names = []
    entry_count = defaultdict(int)
    for entry in entries:
        entry_names.append("{:s}{:d}".format(entry.frag_type, entry_count[entry.frag_type]))
        entry_count[entry.frag_type] += 1

    return entry_names



def tiedParameters(const):
    """ Find the parameters which are kept equal to another one, as they are equal in the manual fit. These
        are the ones in TIED_PARAMETERS, and the heights of the fragmentation entries at the same height,
        which are applied in their order.

    Arguments:
        const: [Constants object] Constants of the manual fit.

    Return:
        [dict] Name of the other parameter for every such parameter, e.g. {'height_EF1': 'height_EF0'}.
    """

    tied = {name: tied_name for name, tied_name in TIED_PARAMETERS.items() \
        if getattr(const, name) == getattr(const, tied_name)}

    first_heights = {}
    for entry, entry_name in zip(const.fragmentation_entries, \
        fragmentationEntryNames(const.fragmentation_entries)):

        height_name = "height_{:s}".format(entry_name)
        first_name = first_heights.setdefault((entry.height, entry.upward_only), height_name)
        if first_name != height_name:
            tied[height_name] = first_name

    return tied



def hasErosionChange(const):
    """ Check if the manual fit changes the main fragment at the height of the erosion change.

    Arguments:
        const: [Constants object] Constants of the manual fit.

    Return:
        [bool] True if a parameter is changed at a height which is simulated.
    """

    if (not const.erosion_on) or (const.erosion_height_change <= const.h_kill):
        return False

    return (const.erosion_rho_change != const.rho) or (const.erosion_sigma_change != const.sigma) \
        or (const.erosion_coeff_change != const.erosion_coeff)



def mainRanges(const):
    """ Choose the ranges of the parameters which are used in the manual fit.

    Arguments:
        const: [Constants object] Constants of the manual fit.

    Return:
        [dict] Range of every parameter, see MAIN_RANGES.
    """

    ranges = dict(MAIN_RANGES)

    if const.erosion_on:
        ranges.update(EROSION_RANGES)

    if hasErosionChange(const):
        ranges.update(EROSION_CHANGE_RANGES)

    if const.disruption_on:
        ranges.update(DISRUPTION_RANGES)

    return ranges



def parameterRanges(const):
    """ Choose the ranges of all parameters of the manual fit which can be fitted, also the ones of the
        fragmentation entries.

    Arguments:
        const: [Constants object] Constants of the manual fit.

    Return:
        [dict] Range of every parameter, see MAIN_RANGES, by the names of the parameters, e.g. rho or
            height_EF0.
    """

    ranges = mainRanges(const)

    entries = const.fragmentation_entries if const.fragmentation_on else []
    for entry, entry_name, height_range in zip(entries, fragmentationEntryNames(entries), \
        fragmentationHeightRanges(entries)):

        ranges["height_{:s}".format(entry_name)] = height_range

        for name in FRAGMENTATION_PARAMETERS[entry.frag_type]:

            # Skip the values which the entry does not change
            if (name not in FRAGMENTATION_RANGES) or (getattr(entry, name) is None):
                continue

            # An entry which takes all of the mass ends the fragment
            if (name == 'mass_percent') and (entry.mass_percent == 100):
                continue

            ranges["{:s}_{:s}".format(name, entry_name)] = FRAGMENTATION_RANGES[name]

    return ranges



def isChosen(name, entry_name, fit_params):
    """ Check if a parameter is sampled.

    Arguments:
        name: [str] Name of the parameter.
        entry_name: [str] Name of the fragmentation entry, e.g. EF0, an empty string for the main parameters.
        fit_params: [list of str] Names of the chosen parameters or entries, None for the usual ones.

    Return:
        [bool] True if the parameter is sampled.
    """

    if fit_params is None:
        return (name not in SAMPLED_IF_CHOSEN) or bool(entry_name)

    if entry_name:
        return (entry_name in fit_params) or ("{:s}_{:s}".format(name, entry_name) in fit_params)

    return name in fit_params



def priorsFromConstants(const, fit_params=None, ranges=None, keep_settings=False, rel_noise=False):
    """ Write the priors around the values of a manual MetSim fit. The parameters which are not sampled are
        fixed to the manual fit.

    Arguments:
        const: [Constants object] Constants of the manual fit, with their v_rotation if they are relative to
            the ground.

    Keyword arguments:
        fit_params: [list of str] Parameters to sample, by the name (e.g. rho or height_EF0), or by the
            fragmentation entry for all its parameters (e.g. EF0). None by default, which samples all
            parameters except for the zenith angle, the drag coefficient of the main fragment and the density
            of the grains.
        ranges: [dict] Lowest and highest value of the parameters, by the same names and in the units of the
            constants, e.g. {'rho': (2000, 4000)}. The kind of the prior can be given as a third value,
            'uniform' or 'log', and the usual one of the parameter is used if it is not given. For a normal
            prior these are the mean, the standard deviation and 'norm', e.g. {'rho': (3500, 200, 'norm')}.
            None by default, which uses the ranges around the values of the manual fit. Parameters which are
            not sampled can be included.
        keep_settings: [bool] Keep all settings of the manual fit, so that the simulation with its values is
            the same. False by default, when the simulation continues to low speeds.
        rel_noise: [bool] Sample also a noise relative to the luminosity. False by default.

    Return:
        prior_lines, extraprior_lines, sampled: [tuple] Lists of the lines of the prior and the extraprior
            file, and the values of the sampled parameters in the manual fit (dictionary).
    """

    # The priors are inertial, as the speed of the trajectory
    chosen_ranges = inertialRanges(const, ranges or {})
    const = constantsToInertial(copyConstants(const))
    if not const.fragmentation_on:
        const.fragmentation_entries = []

    tied_parameters = tiedParameters(const)
    value_ranges = parameterRanges(const)

    if not keep_settings:

        # Simulate to low speeds, so that the simulation does not end before the last observed point
        const.v_kill = min(const.v_kill, V_KILL_MAX)

        # Move a change which is not used to the ground, so that it does not undo the sampled parameters
        if not hasErosionChange(const):
            const.erosion_height_change = 1

        # Only tie the parameters which are used
        tied_parameters = {name: tied_name for name, tied_name in tied_parameters.items() \
            if (name in value_ranges) or (name not in TIED_PARAMETERS)}

    sampled = {}
    available = []

    def _priorLine(name, value, entry_name=""):

        full_name = "{:s}_{:s}".format(name, entry_name) if entry_name else name
        value_range = value_ranges.get(full_name)
        tied = (full_name in tied_parameters) and (full_name not in (fit_params or []))

        if value_range is not None:
            limits = priorRange(value, value_range)

            # A range can also be chosen for a value of zero
            if (limits is not None) or (full_name in chosen_ranges):
                available.append(full_name)

            if isChosen(name, entry_name, fit_params) and (not tied) and (full_name in available):

                if full_name in chosen_ranges:
                    limits = chosenRange(full_name, value, chosen_ranges[full_name], value_range)

                sampled[full_name] = value
                range_min, range_max, flag = limits
                return "{:s},{!r},{!r}{:s}".format(name, float(range_min), float(range_max), \
                    "," + flag if flag else "")

        # The name of the other parameter is used in place of a value
        if tied:
            return "{:s},{:s},fix".format(name, tied_parameters[full_name])

        return fixedPriorLine(name, value)


    ### Main parameters ###

    # A density which decreases at the second height would be rejected if both densities are sampled
    if hasErosionChange(const) and (const.erosion_rho_change < const.rho) and isChosen('rho', "", fit_params):

        if 'erosion_rho_change' in (fit_params or []):
            raise FitPriorsError("erosion_rho_change is lower than rho in the manual fit, so they cannot " \
                "be fitted together")

        print("NOTE: erosion_rho_change is fixed, as it is lower than rho in the manual fit. To fit it, do " \
            "not fit rho.")
        value_ranges.pop('erosion_rho_change')
        chosen_ranges.pop('erosion_rho_change', None)

    prior_lines = []
    for all_ranges in (MAIN_RANGES, EROSION_RANGES, EROSION_CHANGE_RANGES, DISRUPTION_RANGES):
        for name in all_ranges:
            prior_lines.append(_priorLine(name, getattr(const, name)))

    prior_lines += [fixedPriorLine(name, getattr(const, name)) for name in FIT_SETTINGS]
    if keep_settings:
        prior_lines.append(fixedPriorLine('erosion_grain_fractions', const.erosion_grain_fractions))

    prior_lines += [line for line in NOISE_LINES if not (rel_noise and line.startswith('noise_lum,'))]
    if rel_noise:
        prior_lines += list(REL_NOISE_LINES)


    ### Fragmentation entries ###

    extraprior_lines = []
    entries = const.fragmentation_entries
    entry_names = fragmentationEntryNames(entries)
    for entry, entry_name in zip(entries, entry_names):

        extraprior_lines += ["", "# {:s}".format(entry_name), "- {:s}".format(entry.frag_type)]
        for name in ('height', ) + FRAGMENTATION_PARAMETERS[entry.frag_type]:
            extraprior_lines.append(_priorLine(name, getattr(entry, name), entry_name))

        # Write the names of the fragments and the direction only if they are used
        for name in ('name', 'parent', 'upward_only'):
            if getattr(entry, name, None):
                extraprior_lines.append(fixedPriorLine(name, getattr(entry, name)))


    # Check the names of the chosen parameters
    unknown = [name for name in (fit_params or []) if name not in available + entry_names]
    unknown += [name for name in chosen_ranges if name not in available + unknown]
    if unknown:
        raise FitPriorsError("The manual fit has no parameters {:s} which can be fitted, choose from: " \
            "{:s}".format(", ".join(unknown), ", ".join(entry_names + available)))

    return prior_lines, extraprior_lines, sampled



def loadManualFitFile(metsim_json):
    """ Load a manual fit saved by the MetSim GUI.

    Arguments:
        metsim_json: [str] Path to the JSON file.

    Return:
        const, const_json: [tuple] Constants of the fit, and the content of the file (dictionary).
    """

    if not os.path.isfile(metsim_json):
        raise FitPriorsError("The MetSim file {:s} was not found".format(metsim_json))

    # Check that it is the file of a fit, as the values which are not in it would be the default ones
    try:
        const, const_json = loadConstants(metsim_json)
    except (ValueError, TypeError) as e:
        raise FitPriorsError("{:s} could not be read as a MetSim fit: {}".format(metsim_json, e))

    const_values = const_json.get('const', const_json)
    if any([name not in const_values for name in ('m_init', 'v_init', 'rho', 'sigma')]):
        raise FitPriorsError("{:s} is not a fit saved by the MetSim GUI".format(metsim_json))

    return const, const_json



def writePriorsFromFit(metsim_json, output_dir, fit_params=None, usg_input=False, rel_noise=False, \
    mag_offset=None, final_mass=None, final_mass_min=None, final_mass_error=None):
    """ Write the prior and the extraprior file from a manual MetSim fit.

    Arguments:
        metsim_json: [str] Path to the JSON file saved by the MetSim GUI.
        output_dir: [str] Path to the folder of the prior files.

    Keyword arguments:
        fit_params: [list of str] Parameters to sample, see priorsFromConstants. None by default, which
            samples the usual ones.
        usg_input: [bool] The observations are a USG light curve, so the height of its peak is also sampled.
            False by default.
        rel_noise: [bool] Sample also a noise relative to the luminosity, as for the USG light curves, where
            it is always sampled. False by default.
        mag_offset: [float] Standard deviation of the error in the calibration of the light curve (mag),
            which is then also sampled. None by default, which does not sample it.
        final_mass: [float] Mass of the recovered meteorite (kg). None by default.
        final_mass_min: [float] Lower limit of the final mass (kg). None by default.
        final_mass_error: [float] Relative error of the final mass or its limit. None by default, which takes
            Likelihood.FINAL_MASS_ERROR.

    Return:
        prior_file, extraprior_file, sampled: [tuple] Paths to the files, and the values of the sampled
            parameters in the manual fit (dictionary). The extraprior file has no entries if the manual fit
            has no fragmentation, so that no other one is used.
    """

    const, _ = loadManualFitFile(metsim_json)

    if const.atm_density_model == 'polynomial':
        print("NOTE: The run uses the tabulated atmosphere of the observations and not the polynomial one " \
            "of the manual fit, so the simulations are slightly different.")

    prior_lines, extraprior_lines, sampled = priorsFromConstants(const, fit_params=fit_params, \
        rel_noise=(rel_noise and (not usg_input)))

    if usg_input:
        prior_lines = [line for line in prior_lines if line not in NOISE_LINES]
        prior_lines += list(USG_NOISE_LINES) + [USG_PEAK_LINE]

        # Keep the height of the peak of an earlier fit
        if getattr(const, 'peak_height', None):
            sampled['peak_height'] = float(const.peak_height)

    if mag_offset is not None:
        prior_lines.append('mag_offset,{!r},0,norm'.format(float(mag_offset)))
        sampled['mag_offset'] = 0.0

    # Add the measured final mass
    prior_lines += [fixedPriorLine(name, float(value)) for name, value \
        in zip(FINAL_MASS_PARAMETERS, (final_mass, final_mass_min, final_mass_error)) if value is not None]

    name = os.path.splitext(os.path.basename(metsim_json))[0]
    file_paths = []
    for lines, extension in ((prior_lines, '.prior'), (extraprior_lines, '.extraprior')):

        file_paths.append(os.path.join(output_dir, name + extension))
        with open(file_paths[-1], 'w') as f:
            f.write("# Made from the manual MetSim fit {:s}\n".format(os.path.basename(metsim_json)))
            f.write("\n".join(lines) + "\n")

    print("Priors made from the manual fit {:s}".format(metsim_json))
    print("Fitted parameters ({:d}): {:s}".format(len(sampled), ", ".join(sampled)))

    return file_paths[0], file_paths[1], sampled
