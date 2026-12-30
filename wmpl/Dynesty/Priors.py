""" Read the prior files of the MetSim nested sampling and transform the unit cube to the priors. """

from __future__ import print_function, division, absolute_import

import io
from collections import defaultdict

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gammainccinv, ndtri

from wmpl.Dynesty.Wake import WAKE_NOISE, WAKE_NOISE_RANGE


# Data which can be fitted, with the name of its noise
FIT_DATA_NOISE = {'lum': 'noise_lum', 'lag': 'noise_lag', 'wake': 'noise_wake'}

# Data of the observations in which the available data is not given
DEFAULT_FIT_DATA = ('lum', 'lag')

# Measured final mass of the main fragment (kg), its lower limit (kg) and the relative error of both. They are
#   given as fixed values.
FINAL_MASS_PARAMETERS = ('final_mass', 'final_mass_min', 'final_mass_error')



def faintestLuminosity(luminosity):
    """ Find the luminosity of the faintest point which is above zero.

    Arguments:
        luminosity: [ndarray] Luminosity of the light curve (W).

    Return:
        [float] Luminosity of the faintest point (W), NaN if there is none above zero.
    """

    luminosity = np.asarray(luminosity)
    luminosity = luminosity[luminosity > 0]

    return float(np.min(luminosity)) if len(luminosity) else np.nan



def lightCurveHeights(object_meteor):
    """ Find the heights at the beginning, the end and the peak of the light curve.

    Arguments:
        object_meteor: [object] Meteor object containing observational data.

    Return:
        h_beg, h_end, h_peak: [tuple of float] Highest height, lowest height and height of the brightest
            point (m), NaN if there is no light curve.
    """

    height_lum = object_meteor.height_lum
    if len(height_lum) == 0:
        return np.nan, np.nan, np.nan

    return float(np.max(height_lum)), float(np.min(height_lum)), \
        float(height_lum[np.argmax(object_meteor.luminosity)])



def openPriorFile(prior):
    """ Open a prior or an extraprior file, which can also be given by its lines.

    Arguments:
        prior: [str or list of str] Path to the file, or its lines.

    Return:
        [file object] The open file.
    """

    if isinstance(prior, list):
        return io.StringIO("\n".join(prior))

    return open(prior, 'r')



def splitPriorLine(line):
    """ Split a line of a prior file at the commas, but not at the ones inside brackets or quotes.

    Arguments:
        line: [str] Line of the file.

    Return:
        [list of str] Parts of the line, without the comment and the spaces around them.
    """

    parts = [""]
    depth = 0
    quote = None
    for char in line:

        # Find the ends of the quotes and brackets
        if quote is not None:
            quote = None if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1

        # Skip the comment
        elif char == '#':
            break

        elif (char == ',') and (depth == 0):
            parts.append("")
            continue

        parts[-1] += char

    return [part.strip() for part in parts]



def loadPriorsAndGenerateBounds(object_meteor, file_path="", user_inputs=None):
    """ Read the prior file and generate the bounds, flags, and fixed values for the dynesty sampler.

    Arguments:
        object_meteor: [object] Meteor object containing observational data.

    Keyword arguments:
        file_path: [str or list of str] Path to the prior file, or its lines. Empty string by default.
        user_inputs: [dict] Dictionary of user override values. None by default.

    Return:
        bounds: [list] List of tuples defining the bounds for each parameter.
        flags_dict: [dict] Dictionary of flags for parameter transformation (e.g., 'log', 'norm').
        fixed_values: [dict] Dictionary of fixed parameter values.

    """

    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Heights (compute defaults from object if not provided)
    h_beg_default, h_end_default, h_peak_default = lightCurveHeights(object_meteor)

    h_beg  = float(user_inputs.get("h_beg",  h_beg_default))
    h_end  = float(user_inputs.get("h_end",  h_end_default))
    h_peak = float(user_inputs.get("h_peak", h_peak_default))
    v_0 = user_inputs.get("v_0", user_inputs.get("v_init", getattr(object_meteor, "v_init", np.nan)))
    m_0 = user_inputs.get("m_0", user_inputs.get("m_init", getattr(object_meteor, "m_init", np.nan)))
    zc_0 = user_inputs.get("zc_0", user_inputs.get("zenith_angle", getattr(object_meteor, "zenith_angle", np.nan)))
    n_lag0 = user_inputs.get("n_lag0", getattr(object_meteor, "noise_lag", np.nan))
    n_lum0 = user_inputs.get("n_lum0", getattr(object_meteor, "noise_lum", np.nan))

    # Helper: prefer user override, else object_meteor attr/dict
    def get_estimate(name):
        if name in user_inputs and user_inputs[name] is not None and not (isinstance(user_inputs[name], float) and np.isnan(user_inputs[name])):
            return user_inputs[name]
        if hasattr(object_meteor, name):
            return getattr(object_meteor, name)
        if name in getattr(object_meteor, "__dict__", {}):
            return object_meteor.__dict__[name]
        return None

    # Default bounds
    default_bounds = {
        "v_init": (500, np.nan),
        "zenith_angle": (0.01, np.nan),
        "m_init": (np.nan, np.nan),
        "rho": (100, 4000),
        "sigma": (0.001/1e6, 0.05/1e6),
        "erosion_height_start": (
            h_beg - 100 - (h_beg - h_peak)/2,
            h_beg + 100 + (h_beg - h_peak)/2),
        # h_beg -100- (h_beg - h_peak),\
        # h_beg +100+ abs(h_beg - h_end)), 
        "erosion_coeff": (1/1e12, 2/1e6),  # log transformation applied later
        "erosion_mass_index": (1, 3),
        "erosion_mass_min": (5e-12, 1e-9),  # log transformation applied later
        "erosion_mass_max": (1e-10, 1e-7),  # log transformation applied later
        "rho_grain": (3000, 3500),
        "erosion_height_change": (h_end - 100, h_beg + 100),
        "erosion_rho_change": (100, 4000),
        "erosion_sigma_change": (0.001/1e6, 0.05/1e6),
        "erosion_coeff_change": (1/1e12, 2/1e6),  # log transformation applied later
        # From the cross-section kept to the shape kept
        "shape_change_coeff": (0.0, 2/3.0),
        "noise_lag": (10, object_meteor.noise_lag), # more of a peak around the real value
        "noise_lum": (5, object_meteor.noise_lum) # look for more values at higher uncertainty can be because of the noise
    }

    default_flags = {
        "v_init": ["norm"],
        "zenith_angle": ["norm"],
        "m_init": [],
        "rho": [],
        "sigma": [],
        "erosion_height_start": [],
        "erosion_coeff": ["log"],
        "erosion_mass_index": [],
        "erosion_mass_min": ["log"],
        "erosion_mass_max": ["log"],
        "rho_grain": [],
        "erosion_height_change": [],
        "erosion_coeff_change": ["log"],
        "erosion_rho_change": [],
        "erosion_sigma_change": [],
        "shape_change_coeff": [],
        "noise_lag": ["invgamma"],
        "noise_lum": ["invgamma"]
    }

    rho_grain_real = 3000
    if hasattr(object_meteor, 'const'):
        if hasattr(object_meteor.const, 'rho_grain'):
            rho_grain_real = object_meteor.const.rho_grain
        else:
            if isinstance(object_meteor.const, dict):
                if "rho_grain" in object_meteor.const:
                    rho_grain_real = object_meteor.const["rho_grain"]
                # check if object_meteor.const.rho_grain exist as key
                if "rho_grain" in object_meteor.const.keys():
                    rho_grain_real = object_meteor.const["rho_grain"]

    if file_path == "":
        print("No prior file provided. Using default bounds.")
        default_bounds.pop("zenith_angle")
        default_bounds.pop("rho_grain")
        default_bounds.pop("erosion_height_change")
        default_bounds.pop("erosion_coeff_change")
        default_bounds.pop("erosion_rho_change")
        default_bounds.pop("erosion_sigma_change")
        default_bounds.pop("shape_change_coeff")

        bounds = [default_bounds[key] for key in default_bounds]
        flags_dict = {key: default_flags.get(key, []) for key in default_bounds}
        # for the one that have log transformation, apply it
        for i, key in enumerate(default_bounds):
            if "log" in flags_dict[key]:
                bounds[i] = np.log10(bounds[i][0]), np.log10(bounds[i][1])
        # check if any of the values are np.nan and replace them with the object_meteor values
        for i, key in enumerate(default_bounds):
            bounds[i] = list(bounds[i])
            est = get_estimate(key)
            # now check if the values are np.nan and if the flag key is 'norm' then divide by 10
            if np.isnan(bounds[i][0]) and est is not None:
                bounds[i][0] = est - 10**int(np.floor(np.log10(abs(est))))
            if np.isnan(bounds[i][1]) and est is not None and "norm" in flags_dict[key]:
                bounds[i][1] = est
            elif np.isnan(bounds[i][1]) and est is not None:
                bounds[i][1] = est + 10**int(np.floor(np.log10(abs(est))))
            bounds[i] = tuple(bounds[i])
            
        # check if still any bounds are np.nan and raise an error
        for i, key in enumerate(default_bounds):
            if np.isnan(bounds[i][0]) or np.isnan(bounds[i][1]):
                raise ValueError(f"The value for {key} is np.nan and it is not in the dictionary")

        fixed_values = {
            "zenith_angle": float(get_estimate("zenith_angle") if get_estimate("zenith_angle") is not None else object_meteor.zenith_angle),
            "rho_grain": rho_grain_real,
            "erosion_height_change": 1,
            "erosion_coeff_change": 1/1e7,
            "erosion_rho_change": rho_grain_real,
            "erosion_sigma_change": 0.001/1e6
        }

    else:
        bounds = []
        flags_dict = {}
        fixed_values = {}

        eval_ctx = {
            "h_beg": h_beg, "h_end": h_end, "h_peak": h_peak,
            "v_0": v_0, "m_0": m_0, "zc_0": zc_0, "n_lag0": n_lag0, "n_lum0": n_lum0,
            "lum_max": float(np.max(object_meteor.luminosity)) if len(object_meteor.luminosity) else np.nan,
            "lum_min": faintestLuminosity(object_meteor.luminosity),
            "np": np
        }

        def safe_eval(value):
            try:
                return eval(value, {"__builtins__": {}, "np": np, **eval_ctx}, {})
            except Exception:
                return value

        # Skip the noise of the data which was not observed, as it cannot be estimated
        available_data = getattr(object_meteor, 'available_data', DEFAULT_FIT_DATA)
        unused_noise = [FIT_DATA_NOISE[data] for data in FIT_DATA_NOISE if data not in available_data]

        with openPriorFile(file_path) as file:
            for line in file:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue

                # Split the line into its parts, without the spaces around them
                parts = splitPriorLine(line)
                name = parts[0].strip()

                if name in unused_noise:
                    continue

                if "fix" in parts:
                    val = parts[1].strip() if len(parts) > 1 else "nan"
                    evaluated_val = safe_eval(val)
                    # print(f"Fixing parameter '{name}' to value: {evaluated_val}")
                    fixed_values[name] = np.nan if str(val).lower() == "nan" else evaluated_val
                    # Only proceed with fallback logic if it's numeric and NaN
                    if isinstance(fixed_values[name], (int, float)) and np.isnan(fixed_values[name]):
                        est = get_estimate(name)
                        if est is not None:
                            fixed_values[name] = est
                        elif name == "erosion_height_start":
                            fixed_values[name] = h_beg
                        elif name == "shape_change_coeff":
                            fixed_values[name] = 2/3.0
                        else:
                            fixed_values[name] = np.mean(default_bounds[name])
                    continue

                min_val = parts[1].strip() if len(parts) > 1 else "nan"
                max_val = parts[2].strip() if len(parts) > 2 else "nan"
                flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []
                # Handle NaN values and default replacement
                min_val = safe_eval(min_val) if isinstance(min_val, str) and min_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[0]
                max_val = safe_eval(max_val) if isinstance(max_val, str) and max_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[1]
                # print(f"Setting bounds for '{name}': min={min_val}, max={max_val}, flags={flags}")

                min_val, max_val, flags = boundsMinMaxFlags(
                    name, object_meteor, min_val, max_val, flags, default_bounds, default_flags
                )
                # Store flags
                flags_dict[name] = flags
                bounds.append((min_val, max_val))

    # The recovered mass is a measurement and not a parameter of the simulation
    for name in FINAL_MASS_PARAMETERS:
        if name in flags_dict:
            raise ValueError("Give {:s} as a fixed value, e.g. {:s},0.8,fix, and the relative error as " \
                "final_mass_error,0.05,fix".format(name, name))

    variable_loaded = list(fixed_values.keys()) + list(flags_dict.keys())

    if 'v_init' not in variable_loaded:
        fixed_values['v_init'] = float(get_estimate("v_init") if get_estimate("v_init") is not None else object_meteor.v_init)
    if 'zenith_angle' not in variable_loaded:
        fixed_values['zenith_angle'] = float(get_estimate("zenith_angle") if get_estimate("zenith_angle") is not None else object_meteor.zenith_angle)
    if 'm_init' not in variable_loaded:
        fixed_values['m_init'] = float(get_estimate("m_init") if get_estimate("m_init") is not None else object_meteor.m_init)
    if 'rho_grain' not in variable_loaded:
        fixed_values['rho_grain'] = rho_grain_real
    if 'erosion_height_change' not in variable_loaded:
        fixed_values['erosion_height_change'] = 1

    if len(bounds) + len(fixed_values) < 10:
        raise ValueError("The number of bounds and fixed values should 10 or above")

    return bounds, flags_dict, fixed_values



def appendExtraPriorsToBounds(object_meteor, bounds, flags_dict, fixed_values, file_path, user_inputs=None):
    """ Append extra priors from a .extraprior file to existing bounds, flags, and fixed values.

    Adds numbering to identical fragment types (e.g., M0, M1).
    Ensures all required fragmentation parameters are present per block context.
    
    Arguments:
        object_meteor: [object] Meteor object containing observational data.
        bounds: [list] Existing bounds list.
        flags_dict: [dict] Existing flags dictionary.
        fixed_values: [dict] Existing fixed values dictionary.
        file_path: [str or list of str] Path to the extra prior file, or its lines.

    Keyword arguments:
        user_inputs: [dict] Dictionary of user override values. None by default.

    Return:
        bounds: [list] Updated bounds list.
        flags_dict: [dict] Updated flags dictionary.
        fixed_values: [dict] Updated fixed values dictionary.

    """
    
    # optional user overrides
    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Heights (compute defaults from object if not provided)
    h_beg_default, h_end_default, h_peak_default = lightCurveHeights(object_meteor)

    h_beg  = float(user_inputs.get("h_beg",  h_beg_default))
    h_end  = float(user_inputs.get("h_end",  h_end_default))
    h_peak = float(user_inputs.get("h_peak", h_peak_default))

    # Also allow v_0/m_0/zc_0 naming if you want to reference them in expressions
    v_0 = user_inputs.get("v_0", user_inputs.get("v_init", getattr(object_meteor, "v_init", np.nan)))
    m_0 = user_inputs.get("m_0", user_inputs.get("m_init", getattr(object_meteor, "m_init", np.nan)))
    zc_0 = user_inputs.get("zc_0", user_inputs.get("zenith_angle", getattr(object_meteor, "zenith_angle", np.nan)))
    n_lag0 = user_inputs.get("n_lag0", getattr(object_meteor, "noise_lag", np.nan))
    n_lum0 = user_inputs.get("n_lum0", getattr(object_meteor, "noise_lum", np.nan))

    flare_start_end, flare_start_init = findStrongestFlare(object_meteor.height_lum, object_meteor.absolute_magnitudes)

    default_bounds = {
        "height": (flare_start_end, flare_start_init),
        "sigma": (0.001/1e6, 0.05/1e6),
        "erosion_coeff": (1/1e12, 2/1e6),
        "grain_mass_min": (5e-12, 1e-9),
        "grain_mass_max": (1e-10, 1e-7),
        "mass_index": (1, 3),
        "gamma": (0.5, 1),
        "mass_percent": (10, 100),
        "number": (1, 3)
    }

    default_flags = {
        "height": [],
        "sigma": [],
        "erosion_coeff": [],
        "grain_mass_min": [],
        "grain_mass_max": [],
        "mass_index": [],
        "gamma": [],
        "mass_percent": [],
        "number": []
    }

    # copy to the default_bounds the one from bounds that are already defined
    for i, bound in enumerate(bounds):
        orig_key = list(flags_dict.keys())[i]
        key = orig_key

        if key == "erosion_mass_index":
            key = "mass_index"
        elif key == "erosion_mass_min":
            key = "grain_mass_min"
        elif key == "erosion_mass_max":
            key = "grain_mass_max"

        if key in default_bounds:
            default_bounds[key] = bound
            # print(f"Updated default_bounds[{key}] = {bound}")

            # Convert the bounds of the log parameters, given as log10, back to linear values
            if "log" in flags_dict.get(orig_key, []):
                default_bounds[key] = (10**bound[0], 10**bound[1])

            # small fix: if we remapped the name, fetch flags from the original key
            default_flags[key] = flags_dict.get(orig_key, [])
            # print(f"Updated default_flags[{key}] = {flags_dict.get(orig_key, [])}")

    extraprior_bounds = []
    extraprior_flags = {}
    extraprior_fixed = {}

    current_type = None
    current_index = -1
    current_defined_vars = []

    # safe_eval can use user-friendly symbols
    eval_ctx = {
        "h_beg": h_beg, "h_end": h_end, "h_peak": h_peak,
        "flare_start_init": flare_start_init, "flare_start_end": flare_start_end,
        "v_0": v_0, "m_0": m_0, "zc_0": zc_0, "n_lag0": n_lag0, "n_lum0": n_lum0,
        "lum_max": float(np.max(object_meteor.luminosity)) if len(object_meteor.luminosity) else np.nan,
        "lum_min": faintestLuminosity(object_meteor.luminosity),
        "np": np
    }

    def safe_eval(value):
        try:
            return eval(value, {"__builtins__": {}, "np": np, **eval_ctx}, {})
        except Exception:
            return value

    def defaultFixedValue(name):
        """ Compute the value of a parameter without a prior from the default bounds.

        Arguments:
            name: [str] Name of the parameter.

        Return:
            [float] Mean of the distribution if it is given by the spread and the mean, the middle of the
                bounds in log10 for the log parameters, and the middle of the bounds otherwise.
        """

        bound_min, bound_max = default_bounds[name]

        if ("norm" in default_flags[name]) or ("invgamma" in default_flags[name]):
            return float(bound_max)

        if "log" in default_flags[name]:
            return float(np.sqrt(bound_min*bound_max))

        return float(np.mean([bound_min, bound_max]))

    # make indexing per-fragment-type (M0, M1, F0, ...)
    type_counts = defaultdict(int)

    # Number of the blocks in the file, kept as the fixed value order_<suffix>: the entries are applied in
    #   this order, which matters for the entries performed on the same time step (e.g. the dust of the rest
    #   of a fragment after an eroding fragment, at the same height)
    block_count = 0

    def finalize_fragment_block():
        nonlocal current_type, current_index, current_defined_vars, extraprior_fixed
        if current_type is None:
            return

        suffix = f"{current_type}{current_index}"

        if current_type == "M":
            required_vars = ["height", "erosion_coeff"]
        elif current_type == "A":
            required_vars = ["height", "sigma", "gamma"]
        elif current_type == "F":
            required_vars = ["height", "number", "mass_percent", "sigma"]
        elif current_type == "EF":
            required_vars = ["height", "number", "mass_percent", "erosion_coeff",
                             "grain_mass_min", "grain_mass_max", "mass_index"]
        elif current_type == "D":
            required_vars = ["height", "mass_percent", "grain_mass_min", "grain_mass_max", "mass_index"]
        else:
            required_vars = []

        for var in required_vars:
            var_name = f"{var}_{suffix}"
            if var_name in extraprior_fixed or var_name in extraprior_flags:
                continue

            # use sensible defaults for FIXED missing required vars (because fixed values won't be repaired later)
            if var == "height":
                default_val = float(h_beg)  # "first frame height" equivalent
            elif var == "number":
                default_val = 1
            elif var == "mass_percent":
                default_val = 10
            elif var == "gamma":
                default_val = 1.2
            elif var == "mass_index":
                default_val = 2.0
            elif var == "sigma":
                # Use typical default (mid of bounds, or pick a known canonical if you prefer)
                default_val = defaultFixedValue("sigma")
            elif var == "erosion_coeff":
                default_val = defaultFixedValue("erosion_coeff")
            elif var == "grain_mass_min":
                default_val = defaultFixedValue("grain_mass_min")
            elif var == "grain_mass_max":
                default_val = defaultFixedValue("grain_mass_max")
            else:
                default_val = 1

            extraprior_fixed[var_name] = default_val
            print(f"Added missing required param as FIX: {var_name} = {default_val}")

        current_defined_vars.clear()

    with openPriorFile(file_path) as file:
        for line in file:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            if line.startswith('- '):
                finalize_fragment_block()
                current_type = line[2:].strip()
                current_index = type_counts[current_type]
                type_counts[current_type] += 1
                extraprior_fixed['order_{:s}{:d}'.format(current_type, current_index)] = block_count
                block_count += 1
                continue

            # Split the line into its parts, without the spaces around them
            parts = splitPriorLine(line)
            name = parts[0].strip()
            var_name = f"{name}_{current_type}{current_index}"

            if "fix" in parts:
                val = parts[1].strip() if len(parts) > 1 else "nan"
                evaluated_val = safe_eval(val)
                extraprior_fixed[var_name] = np.nan if str(evaluated_val).lower() == "nan" else evaluated_val
                # Only proceed with fallback logic if it's numeric and NaN
                if isinstance(extraprior_fixed[var_name], (int, float)) and np.isnan(extraprior_fixed[var_name]):
                    if "number" in var_name:
                        extraprior_fixed[var_name] = 1
                    elif "mass_percent" in var_name:
                        extraprior_fixed[var_name] = 10
                    elif "height" in var_name:
                        extraprior_fixed[var_name] = float(h_beg)
                    elif name in default_bounds:
                        extraprior_fixed[var_name] = defaultFixedValue(name)
                    else:
                        extraprior_fixed[var_name] = 1
                continue

            min_val = parts[1].strip() if len(parts) > 1 else "nan"
            max_val = parts[2].strip() if len(parts) > 2 else "nan"
            flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []
            # Handle NaN values and default replacement
            min_val = safe_eval(min_val) if isinstance(min_val, str) and min_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[0]
            max_val = safe_eval(max_val) if isinstance(max_val, str) and max_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[1]

            min_val, max_val, flags = boundsMinMaxFlags(name, object_meteor, min_val, max_val, flags, default_bounds, default_flags)

            extraprior_flags[var_name] = flags
            extraprior_bounds.append((min_val, max_val))

    finalize_fragment_block()

    bounds.extend(extraprior_bounds)
    flags_dict.update(extraprior_flags)
    fixed_values.update(extraprior_fixed)

    return bounds, flags_dict, fixed_values



def boundsMinMaxFlags(name, object_meteor, min_val, max_val, flags, default_bounds, default_flags):
    """ Calculate the bounds, min, max, and flags for a given parameter.

    Arguments:
        name: [str] Name of the parameter.
        object_meteor: [object] Meteor object containing observational data.
        min_val: [float] Minimum value for the parameter.
        max_val: [float] Maximum value for the parameter.
        flags: [list] List of flags for the parameter.
        default_bounds: [dict] Dictionary of default bounds.
        default_flags: [dict] Dictionary of default flags.

    Return:
        min_val: [float] Calculated minimum value.
        max_val: [float] Calculated maximum value.
        flags: [list] List of flags for the parameter.
    
    """

    # Use the usual relative error of the wake where it is not given, as the alpha or the sigma and the mode
    #   or the mean if the prior has a peak, and as the range otherwise
    if name == 'noise_wake':

        default_min, default_max = WAKE_NOISE_RANGE
        if "invgamma" in flags:
            default_min, default_max = 10, WAKE_NOISE
        elif "norm" in flags:
            default_min, default_max = WAKE_NOISE/2, WAKE_NOISE

        min_val = default_min if (min_val != min_val) else min_val
        max_val = default_max if (max_val != max_val) else max_val

    # check if min_val is a string and replace it with np.nan
    if isinstance(min_val, str):
        # raise an error
        raise ValueError(f"{name} : ERROR loading min_val = {min_val}")
        # print(f"{name} : ERROR loading max_val = {max_val}, converting to default value")
        # min_val = np.nan
    if isinstance(max_val, str):
        raise ValueError(f"{name} : ERROR loading max_val = {max_val}")
        # print(f"{name} : ERROR loading max_val = {max_val}, converting to default value")
        # max_val = np.nan

    #### vel, mass, zenith ####
    # check if name=='v_init' or zenith_angle or m_init or erosion_height_start values are np.nan and replace them with the object_meteor values
    if np.isnan(min_val) and name in object_meteor.__dict__ and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            min_val = object_meteor.__dict__[name]/10/2
    if np.isnan(min_val) and name in object_meteor.__dict__:
        # if norm in default_flags[name] then divide by 10
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = object_meteor.__dict__[name] + default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            # min_val = object_meteor.__dict__[name] - 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))))#object_meteor.__dict__[name]/10/2
            min_val = 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))) - 1)#object_meteor.__dict__[name]/10/2

    if np.isnan(max_val) and name in object_meteor.__dict__ and ("norm" in flags or "invgamma" in flags):
        max_val = object_meteor.__dict__[name]
    if np.isnan(max_val) and name in object_meteor.__dict__:
        # if norm in default_flags[name] then divide by 10
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            max_val = object_meteor.__dict__[name] + default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            # max_val = object_meteor.__dict__[name] + 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))))#object_meteor.__dict__[name]/10/2
            max_val = 2*10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))) + 1)#object_meteor.__dict__[name]/10/2
                    
    #### rest of variables ####
    if np.isnan(min_val) and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            min_val = (default_bounds.get(name, (np.nan, np.nan))[1]-default_bounds.get(name, (np.nan, np.nan))[0])/10/2
    elif np.isnan(min_val):
        min_val = default_bounds.get(name, (np.nan, np.nan))[0]
    
    if np.isnan(max_val) and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            max_val = default_bounds.get(name, (np.nan, np.nan))[1]
        else:
            max_val = np.mean([default_bounds.get(name,(np.nan, np.nan))[1],default_bounds.get(name,(np.nan, np.nan))[0]])
    elif np.isnan(max_val):
        max_val = default_bounds.get(name, (np.nan, np.nan))[1]
    
    # check if min_val > max_val, then swap them cannot have negative values
    # The standard deviation of the magnitude offset is always larger than its mean, which is around zero
    if min_val > max_val and "invgamma" not in flags and name != 'mag_offset':
        print(f"Min/sigma > MAX/mean : Swapping {min_val} and {max_val} for {name}")
        min_val, max_val = max_val, min_val
                
    # Apply log10 transformation if needed
    if "log" in flags:
        # check if any values is 0 and if it is, replace it with the default value
        if min_val == 0:
            min_val = 1/1e12
        # Apply log10 transformation
        min_val, max_val = np.log10(min_val), np.log10(max_val)

    # check if any of the values are np.nan raise an error
    if np.isnan(min_val) or np.isnan(max_val):
        raise ValueError(f"The value for {name} is np.nan and it is not in the dictionary")
    # check if inf in the values and raise an error
    if np.isinf(min_val) or np.isinf(max_val):
        raise ValueError(f"The value for {name} is inf and it is not in the dictionary")
    
    return min_val, max_val, flags



def findStrongestFlare(height, magnitude, preflare_points=-1, sigma_threshold=3):
    """ Detect all flares (onset to end) and select the strongest one based on envelope length.
    
    Arguments:
        height: [array-like] Heights (descending order).
        magnitude: [array-like] Absolute magnitude (brightness).

    Keyword arguments:
        preflare_points: [int] Number of points to fit baseline parabola. -1 by default (auto-detect).
        sigma_threshold: [float] Sigma threshold for flare detection. 3 by default.

    Return:
        min_height: [float] Minimum height of the strongest flare onset range.
        max_height: [float] Maximum height of the strongest flare onset range.

    """

    # There are no flares without a light curve
    if len(height) == 0:
        return np.nan, np.nan

    def parabola(x, a, b, c):
        return a*x**2 + b*x + c
    
    height_real = height

    height = np.array(height)
    magnitude = np.array(magnitude)

    # Normalize height for numerical stability
    height_norm = height/1e5

    if preflare_points <= 1:
        # preflare_points = int(len(height)/3)
        preflare_points = int(np.argmin(magnitude)/2)
        if preflare_points <= 1:
            print("No flares detected.")
            return np.max(height_real)+100, np.min(height_real)-100

    lower_bounds = [0, -np.inf, -np.inf]
    upper_bounds = [np.inf, np.inf, np.inf]

    # Fit parabola with bounds
    popt, _ = curve_fit(
        parabola,
        height_norm[:preflare_points],
        magnitude[:preflare_points],
        bounds=(lower_bounds, upper_bounds)
    )
    # Compute parabola fit
    parabola_fit = parabola(height_norm, *popt)

    # Compute residuals (observed - parabola)
    residuals = magnitude - parabola_fit

    # Baseline residual stats
    baseline_mean = np.mean(residuals[:preflare_points])
    baseline_std = np.std(residuals[:preflare_points])

    # Loop to find all flare onset and end pairs
    flares = []
    in_flare = False
    onset_idx = None

    for idx in range(preflare_points, len(residuals)):
        if not in_flare:
            # Flare onset detection
            if residuals[idx] < baseline_mean - sigma_threshold*baseline_std:
                onset_idx = idx
                in_flare = True
        else:
            # Flare end detection (merge-back to parabola)
            if residuals[idx] >= baseline_mean - sigma_threshold*baseline_std:
                end_idx = idx
                flares.append((onset_idx, end_idx))
                in_flare = False

    # Handle case where flare never merged back
    if in_flare and onset_idx is not None:
        flares.append((onset_idx, len(residuals)-1))

    if not flares:
        print("No flares detected.")
        return np.max(height_real)+100, np.min(height_real)-100

    # Select flare with largest envelope length
    flare_lengths = [abs(height[start] - height[end]) for start, end in flares]
    strongest_idx = np.argmax(flare_lengths)
    strongest_onset_idx, strongest_end_idx = flares[strongest_idx]

    strongest_flare_onset = height[strongest_onset_idx]
    strongest_flare_end = height[strongest_end_idx]

    # now find the peak of the flare in betwenen strongest_flare_onset and strongest_flare_end
    flare_peak_idx = np.argmin(magnitude[strongest_onset_idx:strongest_end_idx]) + strongest_onset_idx
    strongest_flare_peak = height[flare_peak_idx]

    # Compute search range around onset
    # envelope_length = flare_lengths[strongest_idx]
    # search_range = envelope_fraction*envelope_length
    search_range = abs(strongest_flare_peak-strongest_flare_onset)/2
    # flare_start_range = (strongest_flare_onset - search_range, strongest_flare_onset + search_range)
    print(f"Strongest flare detected: Onset={strongest_flare_onset}, End={strongest_flare_end}, Peak={strongest_flare_peak}")
    return strongest_flare_onset - search_range, strongest_flare_onset + search_range



def readSimParams(file_path, user_inputs=None, object_meteor=None):
    """
    check if present and read the prior file and return the bounds, flags, and fixed values.
    """

    # default values
    noise_lag_prior = np.nan
    noise_lum_prior = np.nan
    P_0m = np.nan
    fps = np.nan

    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Build optional eval context (so expressions like n_lag0 work)
    # NOTE: object_meteor is optional; if not given, h_* fall back to NaN.
    h_beg = np.nan
    h_end = np.nan
    h_peak = np.nan
    if object_meteor is not None and hasattr(object_meteor, "height_lum") and hasattr(object_meteor, "luminosity"):
        h_beg  = float(np.max(object_meteor.height_lum))
        h_end  = float(np.min(object_meteor.height_lum))
        h_peak = float(object_meteor.height_lum[np.argmax(object_meteor.luminosity)])

    # Allow aliases
    if "n_lag0" in user_inputs and "noise_lag" not in user_inputs:
        user_inputs["noise_lag"] = user_inputs["n_lag0"]
    if "n_lum0" in user_inputs and "noise_lum" not in user_inputs:
        user_inputs["noise_lum"] = user_inputs["n_lum0"]

    eval_ctx = {
        "h_beg": user_inputs.get("h_beg", h_beg),
        "h_end": user_inputs.get("h_end", h_end),
        "h_peak": user_inputs.get("h_peak", h_peak),

        "v_0": user_inputs.get("v_0", user_inputs.get("v_init", np.nan)),
        "m_0": user_inputs.get("m_0", user_inputs.get("m_init", np.nan)),
        "z_0": user_inputs.get("z_0", user_inputs.get("zenith_angle", np.nan)),

        "n_lag0": user_inputs.get("n_lag0", user_inputs.get("noise_lag", np.nan)),
        "n_lum0": user_inputs.get("n_lum0", user_inputs.get("noise_lum", np.nan)),
    }

    def safe_eval(value):
        """Evaluate numeric expressions safely; return np.nan if it can't be evaluated."""
        if not isinstance(value, str):
            return value
        v = value.strip()
        if v.lower() == "nan":
            return np.nan
        try:
            out = eval(v, {"__builtins__": {}, "np": np, **eval_ctx}, {})
            # ensure scalar numeric; otherwise treat as invalid here
            if isinstance(out, (int, float, np.number)):
                return float(out)
            return np.nan
        except Exception:
            return np.nan

    # Read .prior file, ignoring comment lines
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            # Split the line into its parts, without the spaces around them
            parts = splitPriorLine(line)
            name = parts[0].strip()

            if name not in ["noise_lag", "noise_lum", "fps", "P_0m"]:
                continue

            # Handle fixed values
            if "fix" in parts:
                val = parts[1].strip() if len(parts) > 1 else "nan"
                val_fixed = safe_eval(val)
                if not np.isnan(val_fixed):
                    if name == "noise_lag":
                        noise_lag_prior = val_fixed
                    elif name == "noise_lum":
                        noise_lum_prior = val_fixed
                    elif name == "fps":
                        fps = val_fixed
                    elif name == "P_0m":
                        P_0m = val_fixed
                continue

            min_val = parts[1].strip() if len(parts) > 1 else "nan"
            max_val = parts[2].strip() if len(parts) > 2 else "nan"
            flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []

            min_val = safe_eval(min_val)
            max_val = safe_eval(max_val)

            if np.isnan(max_val):
                continue

            if ("norm" in flags or "invgamma" in flags):
                chosen = max_val
            else:
                chosen = np.mean([min_val, max_val]) if not np.isnan(min_val) else max_val

            if name == "noise_lag":
                noise_lag_prior = chosen
            elif name == "noise_lum":
                noise_lum_prior = chosen
            elif name == "fps":
                fps = chosen
            elif name == "P_0m":
                P_0m = chosen

    return noise_lag_prior, noise_lum_prior, fps, P_0m



def parseFitData(text):
    """ Read which data is fitted.

    Arguments:
        text: [str] Names of the data, lum (light curve), lag and wake, separated by commas.

    Return:
        [tuple of str] Names of the data, always in the same order.
    """

    names = [name.strip().lower() for name in text.split(',')]

    for name in names:
        if name not in FIT_DATA_NOISE:
            raise ValueError("Unknown data to fit '{:s}', use {:s} separated by commas".format(name, \
                ", ".join(FIT_DATA_NOISE)))

    return tuple([name for name in FIT_DATA_NOISE if name in names])



def removeUnusedNoise(bounds, flags_dict, fixed_values, fit_data):
    """ Remove the noise of the data which is not fitted from the parameters, as it does not change the
        likelihood. The error of the magnitudes is removed with the noise of the light curve.

    Arguments:
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters, in the order of the bounds.
        fixed_values: [dict] Values of the fixed parameters.
        fit_data: [tuple of str] Fitted data, some of lum, lag and wake.

    Return:
        bounds, flags_dict, fixed_values: [tuple] The parameters without the unused noise.
    """

    unused = [noise_name for name, noise_name in FIT_DATA_NOISE.items() if name not in fit_data]
    if 'lum' not in fit_data:
        unused += ['noise_lum_rel', 'mag_offset']

    bounds = [bound for bound, var_name in zip(bounds, flags_dict) if var_name not in unused]
    flags_dict = {var_name: flags for var_name, flags in flags_dict.items() if var_name not in unused}
    fixed_values = {var_name: value for var_name, value in fixed_values.items() if var_name not in unused}

    return bounds, flags_dict, fixed_values



def addWakeNoise(bounds, flags_dict, fixed_values, fit_data):
    """ Sample the relative error of the wake if the wake is fitted and the error is not in the prior file.

    Arguments:
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters, in the order of the bounds.
        fixed_values: [dict] Values of the fixed parameters.
        fit_data: [tuple of str] Fitted data.

    Return:
        bounds, flags_dict: [tuple] Sampled parameters with the error of the wake.
    """

    if ('wake' not in fit_data) or ('noise_wake' in flags_dict) or ('noise_wake' in fixed_values):
        return bounds, flags_dict

    return list(bounds) + [tuple(np.log10(WAKE_NOISE_RANGE))], dict(flags_dict, noise_wake=['log'])



def priorDynesty(cube, bounds, flags_dict):
    """ Transform the unit cube samples to the prior distribution.

    Arguments:
        cube: [list/ndarray] Unit hypercube samples (values between 0 and 1).
        bounds: [list] List of tuples defining bounds or parameters (min/max or sigma/mean) for each variable.
        flags_dict: [dict] Dictionary of flags specifying the distribution type (e.g., 'norm', 'invgamma') for each variable.

    Return:
        x: [ndarray] Transformed parameter values in the prior space.

    """
    # Keep the samples inside the unit cube, as the ends of the normal and inverse gamma priors are infinite
    eps = np.finfo(float).eps
    cube = np.clip(np.array(cube, dtype=float), eps, 1.0 - eps)

    x = np.array(cube)
    param_names = list(flags_dict.keys())
    i_prior=0
    for (min_or_sigma, MAX_or_mean), param_name in zip(bounds, param_names):
        # check if the flags_dict at index i is empty
        if 'norm' in flags_dict[param_name]:
            # Same as norm.ppf in scipy.stats, which is much slower for single values
            x[i_prior] = ndtri(cube[i_prior])*min_or_sigma + MAX_or_mean
        elif 'invgamma' in flags_dict[param_name]:
            # Same as invgamma.ppf in scipy.stats
            x[i_prior] = 1.0/gammainccinv(min_or_sigma, cube[i_prior])*(MAX_or_mean*(min_or_sigma + 1))
        else:
            x[i_prior] = cube[i_prior]*(MAX_or_mean - min_or_sigma) + min_or_sigma  # Scale and shift
        i_prior += 1

    return x
