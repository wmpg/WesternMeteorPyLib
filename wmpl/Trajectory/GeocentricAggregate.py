""" Summaries, the tally of the candidates, plots and a private index page of the geocentric solutions
    (objects bound to the Earth), in the style of the summaries of AggregateAndPlot.

The geocentric pipeline writes each object to trajectories/YYYY/YYYYMM/YYYYMMDD/<id>/ under its root folder,
with the report, the pickle and the plots of GeocentricTrajectory.saveReport(). This module scans that tree
and writes to summary/ under the root:
    - the summaries of the objects of each day, month and year, of all of them, and of the two newest days
      (latest and yesterday), one line per object with ';' between the columns,
    - the tally of the classes and the flags, and the list of the best candidates (geocentric_candidates.txt),
    - the plots, in the coordinates of the orbits around the Earth,
    - a static index.html which links all of them and the report of each object.

The root folder is not served by the web server, so the page is private. It can be read on the server through
an SSH tunnel or over NFS (see Docs/GeocentricTrajectory.md).

Rebuild the summaries with:
    python -m wmpl.Trajectory.GeocentricAggregate /srv/meteor/rms/gmn/extracted_data/geocentric
"""

from __future__ import print_function, division, absolute_import

import argparse
import collections
import datetime
import html
import json
import os
import re
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

from wmpl.Rebound.GeocentricRebound import thirdBodyPositionsFast
from wmpl.Trajectory.GeocentricForces import GM_EARTH, R_MEAN_EARTH
from wmpl.Trajectory.GeocentricTrajectory import ENCOUNTER_N_HILL, ENTRY_INTERFACE_HT, FLAG_TITLES, \
    GTO_APOGEE_HT, HILL_RADIUS_EARTH, LEO_APOGEE_HT, LUNAR_HILL_RADIUS, MEO_APOGEE_HT, MOON_DISTANCE, \
    MOON_RADIUS, MOON_REACH, SURVIVAL_MIN_HT, entryBoundState
from wmpl.Utils.Misc import valueText
from wmpl.Utils.OSTools import importBasemap, jsonValues, mkdirP, reportVersion, temporaryPath, urlPath, \
    writeFileAtomic
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import eci2Synodic, eciDateToJ2000, eciJ2000ToDate, jd2Date


# Endings of the names of the pickles and the reports of the geocentric solutions
PICKLE_SUFFIX = "_geocentric_trajectory.pickle"
REPORT_SUFFIX = "_geocentric_report.txt"

# Folders of the solutions and of the summaries under the root of the geocentric pipeline
TRAJECTORIES_DIR = "trajectories"
SUMMARY_DIR = "summary"

# Folders of the daily, monthly and yearly summaries and of the plots, under the summary folder
DAILY_DIR = "daily"
MONTHLY_DIR = "monthly"
YEARLY_DIR = "yearly"
PLOTS_DIR = "plots"

# Names of the files in the summary folder
SUMMARY_PREFIX = "geocentric_summary"
CANDIDATES_FILE = "geocentric_candidates.txt"
ROWS_CACHE_FILE = "geocentric_rows.json"

# Version of the rows in the cache, changed when the rows change so the cached ones are made again
ROWS_VERSION = 5
INDEX_FILE = "index.html"

# Minutes between two rebuilds in the auto mode
AUTO_FREQUENCY = 60

# Most backward paths of the candidates drawn in the Earth-Moon frame, the days drawn before the last close
#   encounter with the Moon, and the days drawn without one
MAX_SYNODIC_PATHS = 9
SYNODIC_MARGIN_DAYS = 3.0
SYNODIC_DAYS = 30.0

# Classes of the interpretation, in the order of the tally, with their labels and colours (Okabe-Ito)
CLASS_STYLES = collections.OrderedDict([
    ('natural_capture', ("possible natural capture", '#D55E00')),
    ('lunar_ejecta', ("possible lunar ejecta", '#CC79A7')),
    ('undetermined', ("undetermined", '#E69F00')),
    ('inconsistent', ("physically inconsistent", '#999999')),
    ('artificial_reentry', ("artificial re-entry", '#0072B2')),
    ('artificial_deorbit', ("artificial, possible controlled deorbit", '#56B4E9')),
    ('artificial_meo', ("artificial, MEO/GTO-like orbit", '#009E73')),
    ('heliocentric', ("heliocentric meteor", '#000000')),
    ])

# The flags of the best candidates, by the strength of their evidence
CANDIDATE_FLAGS = [('viable_candidate', "viable natural candidate"), \
    ('lunar_ejecta', "possible lunar ejecta"), ('close_lunar_encounter', "close lunar encounter"), \
    ('natural_capture', "possible capture")]

# Codes of the states of the flags in the summaries
STATE_CODES = {'applies': 'A', 'undetermined': 'U', 'does not apply': 'N'}

# Osculating elements of the summaries: key, title, unit and format
ELEMENT_COLUMNS = [
    ('a', "a", "km", "{:.1f}"),
    ('e', "e", "", "{:.6f}"),
    ('i', "i", "deg", "{:.4f}"),
    ('node', "node", "deg", "{:.4f}"),
    ('peri', "peri", "deg", "{:.4f}"),
    ('perigee_ht', "Hp", "km", "{:.1f}"),
    ('apogee_ht', "Ha", "km", "{:.1f}"),
    ('period', "P", "min", "{:.3f}"),
    ('mean_motion', "n", "rev/day", "{:.5f}"),
    ]

# Inclinations of common orbits of artificial objects, marked on the plots (deg)
ARTIFICIAL_INCLINATIONS = [(51.6, "ISS"), (63.4, "Molniya"), (97.8, "sun-synchronous")]

# Range of the inclination of the orbit of the Moon to the equator (deg)
MOON_INCLINATION_RANGE = (18.3, 28.6)



def findSolutions(dir_path):
    """ Find the pickles of the geocentric solutions under a folder.

    Arguments:
        dir_path: [str] Folder to search, with all its subfolders.

    Return:
        [list] Paths of the pickles, sorted.

    Raises:
        OSError: The folder or one of its subfolders cannot be read, so the list would be incomplete.
    """

    if not os.path.isdir(dir_path):
        raise OSError("The folder of the solutions {:s} does not exist".format(dir_path))

    # A folder which cannot be read stops the scan, instead of leaving out its solutions
    def _error(error):
        raise error

    paths = []
    for root, _, file_names in os.walk(dir_path, onerror=_error):
        for file_name in file_names:
            if file_name.endswith(PICKLE_SUFFIX) and (not file_name.startswith('.')):
                paths.append(os.path.join(root, file_name))

    return sorted(paths)



def objectRow(geo_traj, pickle_path, root_dir):
    """ The values of one solution which the summaries, the tally and the plots use.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solution.
        pickle_path: [str] Path of its pickle.
        root_dir: [str] Root folder of the geocentric pipeline, to which the paths are relative.

    Return:
        [dict] The values, which can be written as JSON.
    """

    nominal = geo_traj.nominal
    first = nominal['first']
    mc_sigma = geo_traj.mc_sigma
    density_mc = getattr(geo_traj, 'density_mc', None)
    density_sigma = density_mc['sigma'] if density_mc is not None else {}

    dir_path, pickle_name = os.path.split(pickle_path)
    report_path = os.path.join(dir_path, pickle_name.replace(PICKLE_SUFFIX, REPORT_SUFFIX))

    # The unique trajectory identifier, or the folder name for the solutions of older trajectories, which
    #   have none or 'None'
    traj_id = getattr(geo_traj.traj, 'traj_id', None)
    if (traj_id is None) or (str(traj_id) in ["", "None"]):
        traj_id = os.path.basename(dir_path)
    row = {'id': str(traj_id), \
        'dir': os.path.relpath(dir_path, root_dir), 'report': os.path.relpath(report_path, root_dir), \
        'pickle': os.path.relpath(pickle_path, root_dir), 'version': reportVersion(report_path), \
        'jd': float(first['jd']), \
        'utc': jd2Date(first['jd'], dt_obj=True).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], \
        'lat': first['lat'], 'lon': first['lon'], 'ht': first['ht'], \
        'stations': [str(stat['station_id']) for stat in geo_traj.measurements.stations], \
        'drag_model': geo_traj.model, 'coeffs': [float(k) for k in nominal['coeffs']]}

    # The state at the first observed point, and its margin to the escape speed there
    row['speed_first'] = first['speed']
    row['speed_first_sigma'] = mc_sigma.get('first', {}).get('speed')
    row['energy_first'] = first['energy']
    row['energy_first_sigma'] = mc_sigma.get('first', {}).get('energy')
    row['escape_margin'] = float(np.sqrt(2*GM_EARTH/np.linalg.norm(first['pos'])) - first['speed'])

    # The orbits at the entry interface and at the previous apogee
    for epoch in ['entry', 'apogee']:
        state = nominal.get(epoch)
        row[epoch] = None
        if state is None:
            continue

        row[epoch] = {'jd': state['jd'], 'speed': state['speed'], 'energy': state['energy'], \
            'apogee_dist': state['apogee_dist'], 'bound': state['bound'], \
            'escape_margin': float(np.sqrt(2*GM_EARTH/np.linalg.norm(state['pos'])) - state['speed'])}
        for key in [key for key, _, _, _ in ELEMENT_COLUMNS] + ['speed', 'energy']:
            row[epoch][key] = state[key]
            row[epoch][key + '_sigma'] = mc_sigma.get(epoch, {}).get(key)
            row[epoch][key + '_sigma_density'] = density_sigma.get(epoch, {}).get(key)

    # The bounds of the speed at the entry interface, and the one of the reported state there
    lower, upper = nominal.get('entry_lower'), entryBoundState(nominal, 'upper')
    row['entry_bound'] = getattr(geo_traj, 'entry_bound', 'upper')
    row['speed_entry_lower'] = lower['speed'] if lower is not None else None
    row['speed_entry_upper'] = upper['speed'] if upper is not None else None

    # The margin below the escape speed of each bound, at its own distance from the centre of the Earth
    for name, state in [('lower', lower), ('upper', upper)]:
        row['escape_margin_entry_' + name] = None if state is None \
            else float(np.sqrt(2*GM_EARTH/np.linalg.norm(state['pos'])) - state['speed'])

    # The interpretation and the flags, with the fractions of the runs of the measurements and of the density
    #   model
    interp = geo_traj.interpretation
    row['class'] = geo_traj.interpretation_class

    # The fraction of the runs of the class given, which for an undetermined object is not the one of its
    #   nominal class
    class_fractions = interp.get('class_fractions')
    row['class_fraction'] = class_fractions.get(row['class']) if class_fractions else None
    row['label'] = interp['label']
    row['flags'] = {}
    for name, _ in FLAG_TITLES:

        # A flag which a solution of an older version does not have does not apply
        flag = geo_traj.flags.get(name, {'state': 'does not apply', 'mc_fraction': None})
        density = flag.get('density')
        row['flags'][name] = {'state': flag['state'], 'mc_fraction': flag['mc_fraction'], \
            'density_fraction': density['mc_fraction'] if density is not None else None, \
            'density_state': density['state'] if density is not None else None}

    row['geocentric'] = geo_traj.routing['geocentric']
    row['bound_fraction'] = geo_traj.routing['bound_fraction_entry']
    row['bound_fraction_upper'] = geo_traj.routing.get('bound_fraction_entry_upper')
    row['bound_fraction_density'] = None
    if (density_mc is not None) and (density_mc['unbound_fraction'] is not None):
        row['bound_fraction_density'] = 1.0 - density_mc['unbound_fraction']

    # The previous perigee passage
    survival = geo_traj.survival
    row['previous_perigee_ht'] = survival['min_ht'] if survival is not None else None

    # The apogee of the bound of the speed the survival test is from
    row['survival_apogee_dist'] = None
    if survival is not None:
        survival_entry = entryBoundState(nominal, survival.get('bound', 'upper'))
        if survival_entry is not None:
            row['survival_apogee_dist'] = survival_entry['apogee_dist']
    row['survived'] = survival['survived'] if survival is not None else None

    # The last close encounter with the Moon, or the closest approach, from the path back or the survival test
    row['moon_distance'], row['moon_lunar_hill'], row['moon_days'] = None, None, None
    if geo_traj.encounter is not None:
        row['moon_distance'] = geo_traj.encounter['min_distance']
        row['moon_lunar_hill'] = geo_traj.encounter['min_lunar_hill']
        row['moon_days'] = geo_traj.encounter['days_before_entry']
    elif survival is not None:
        row['moon_distance'] = survival['moon_distance']
        row['moon_lunar_hill'] = survival['moon_lunar_hill']
        row['moon_days'] = survival['moon_days']

    return jsonValues(row)



def loadRows(root_dir, cache_path=None, verbose=True):
    """ The rows of all solutions under the trajectories folder. The rows are kept in a cache by the path, the
        modification time and the size of the pickle and of its report, so only new and changed solutions are
        loaded.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        cache_path: [str] Path of the cache of the rows. None by default, in which case there is no cache.
        verbose: [bool] Print the progress. True by default.

    Return:
        [list] The rows, sorted by time.
    """

    cache = {}
    if (cache_path is not None) and os.path.isfile(cache_path):
        try:
            with open(cache_path) as f:
                cache = json.load(f)
        except (ValueError, OSError):
            cache = {}

    rows = []
    new_cache = {}
    for pickle_path in findSolutions(os.path.join(root_dir, TRAJECTORIES_DIR)):

        # A pickle removed since the listing, or a dangling link, is skipped
        try:
            stat = os.stat(pickle_path)
        except OSError as e:
            if verbose:
                print("Skipping {:s}: {:s}".format(pickle_path, repr(e)))
            continue

        # The report too, whose footer gives the version
        report_path = pickle_path.replace(PICKLE_SUFFIX, REPORT_SUFFIX)
        try:
            report_stat = os.stat(report_path)
            report_key = [report_stat.st_mtime_ns, report_stat.st_size]
        except OSError:
            report_key = None

        key = os.path.relpath(pickle_path, root_dir)
        entry = cache.get(key)
        if (entry is not None) and (entry['mtime_ns'] == stat.st_mtime_ns) \
            and (entry['size'] == stat.st_size) and (entry.get('version') == ROWS_VERSION) \
            and (entry.get('report') == report_key):
            row = entry['row']

        else:
            try:
                geo_traj = loadPickle(*os.path.split(pickle_path))
                row = objectRow(geo_traj, pickle_path, root_dir)
            except Exception as e:
                if verbose:
                    print("Skipping {:s}: {:s}".format(pickle_path, repr(e)))
                continue

        new_cache[key] = {'mtime_ns': stat.st_mtime_ns, 'size': stat.st_size, 'version': ROWS_VERSION, \
            'report': report_key, 'row': row}
        rows.append(row)

    if cache_path is not None:
        writeFileAtomic(cache_path, json.dumps(new_cache))

    if verbose:
        print("{:d} geocentric solutions".format(len(rows)))

    return sorted(rows, key=lambda row: row['jd'])



def flagText(flag):
    """ The state of a flag in a summary: its code, the percentage of the runs of the measurements and of the
        density model, e.g. "A 100/62".
    """

    text = STATE_CODES[flag['state']]
    if flag['mc_fraction'] is not None:
        text += " {:.0f}".format(100*flag['mc_fraction'])
    if flag['density_fraction'] is not None:
        text += "/{:.0f}".format(100*flag['density_fraction'])

    return text



def summaryColumns():
    """ The columns of the summaries.

    Return:
        [list] For each column the title, the unit and the function which gives the text of a row.
    """

    def _epoch(epoch, key, fmt, sigma=''):
        def _text(row):
            state = row[epoch]
            if state is None:
                return "None"
            return valueText(state.get(key + sigma), fmt)
        return _text

    columns = [
        ("Unique trajectory", "identifier", lambda row: row['id']),
        ("Beginning", "Julian date", lambda row: "{:.8f}".format(row['jd'])),
        ("Beginning", "UTC time", lambda row: row['utc']),
        ("LatBeg", "+N deg", lambda row: "{:.5f}".format(row['lat'])),
        ("LonBeg", "+E deg", lambda row: "{:.5f}".format(row['lon'])),
        ("HtBeg", "km", lambda row: "{:.3f}".format(row['ht'])),
        ("Vfirst", "km/s", lambda row: "{:.4f}".format(row['speed_first'])),
        ("+/-", "sigma", lambda row: valueText(row['speed_first_sigma'], "{:.4f}")),
        ("Efirst", "km^2/s^2", lambda row: "{:.4f}".format(row['energy_first'])),
        ("+/-", "sigma", lambda row: valueText(row['energy_first_sigma'], "{:.4f}")),
        ("Vesc-V first", "km/s", lambda row: "{:.4f}".format(row['escape_margin'])),
        ("Margin", "sigma", lambda row: "None" if not row['speed_first_sigma'] \
            else "{:.1f}".format(row['escape_margin']/row['speed_first_sigma'])),
        ("Drag model", "", lambda row: row['drag_model']),
        ("K first", "m^2/kg", lambda row: "{:.3e}".format(row['coeffs'][0])),
        ("V{:.0f}".format(ENTRY_INTERFACE_HT), "km/s", _epoch('entry', 'speed', "{:.4f}")),
        ("+/-", "sigma", _epoch('entry', 'speed', "{:.4f}", '_sigma')),
        ("+/- density", "sigma", _epoch('entry', 'speed', "{:.4f}", '_sigma_density')),
        ("V{:.0f}".format(ENTRY_INTERFACE_HT), "bound", lambda row: row['entry_bound']),
        ("V{:.0f} low".format(ENTRY_INTERFACE_HT), "km/s", lambda row: valueText(row['speed_entry_lower'], \
            "{:.4f}")),
        ("V{:.0f} up".format(ENTRY_INTERFACE_HT), "km/s", lambda row: valueText(row['speed_entry_upper'], \
            "{:.4f}")),
        ("E{:.0f}".format(ENTRY_INTERFACE_HT), "km^2/s^2", _epoch('entry', 'energy', "{:.4f}")),
        ("+/-", "sigma", _epoch('entry', 'energy', "{:.4f}", '_sigma')),
        ]

    # The elements at the entry interface and at the previous apogee
    for epoch, suffix in [('entry', "{:.0f}".format(ENTRY_INTERFACE_HT)), ('apogee', " prev apo")]:
        for key, title, unit, fmt in ELEMENT_COLUMNS:
            columns.append((title + suffix, unit, _epoch(epoch, key, fmt)))
            columns.append(("+/-", "sigma", _epoch(epoch, key, fmt, '_sigma')))
        if epoch == 'entry':
            columns.append(("Uncertain", "{:.0f} km".format(ENTRY_INTERFACE_HT), lambda row: \
                STATE_CODES[row['flags']['extrapolation_uncertain']['state']]))

    columns += [
        ("Prev perigee", "ht km", lambda row: valueText(row['previous_perigee_ht'], "{:.1f}")),
        ("Class", "", lambda row: row['class']),
        ("Class", "MC %", lambda row: valueText(None if row['class_fraction'] is None \
            else 100*row['class_fraction'], "{:.0f}")),
        ]

    # The flags, with the percentages of the runs of the measurements and of the density model
    for name, _ in FLAG_TITLES:
        columns.append((name, "state MC%/dens%", lambda row, name=name: flagText(row['flags'][name])))

    columns += [
        ("Moon dist", "km", lambda row: valueText(row['moon_distance'], "{:.0f}")),
        ("Moon dist", "lunar R_H", lambda row: valueText(row['moon_lunar_hill'], "{:.3f}")),
        ("Moon", "days before", lambda row: valueText(row['moon_days'], "{:.2f}")),
        ("Num", "stat", lambda row: "{:d}".format(len(row['stations']))),
        ("Participating", "stations", lambda row: ",".join(row['stations'])),
        ("Solver", "version", lambda row: row['version']),
        ]

    return columns



def summaryText(rows, title):
    """ The text of a summary, in the style of the trajectory summaries of AggregateAndPlot: two lines of
        column titles, a line of dashes, and one line per object, with '; ' between the columns.

    Arguments:
        rows: [list] The rows of the objects.
        title: [str] What the summary covers.

    Return:
        [str] The text.
    """

    columns = summaryColumns()
    cells = [[text(row) for _, _, text in columns] for row in rows]

    # The width of each column fits its titles and its values
    widths = [max([len(title_1), len(unit)] + [len(line[k]) for line in cells]) for k, (title_1, unit, _) \
        in enumerate(columns)]

    delimiter = "; "
    lines = ["# Geocentric summary ({:s}), generated on {:s} UTC".format(title, \
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))]
    lines.append("# Speeds and orbits around the Earth (km, min, rev/day, equatorial frame of date), at " \
        "the first observed point, the entry interface ({:.0f} km) and the previous apogee.".format( \
        ENTRY_INTERFACE_HT))
    lines.append("# Flags: A applies, U undetermined, N does not apply, then the % of the MC runs of the " \
        "measurements / of the density model which meet the criterion (the density model does not decide).")
    lines.append("# " + delimiter.join([title_1.center(width) for (title_1, _, _), width \
        in zip(columns, widths)]))
    lines.append("# " + delimiter.join([unit.center(width) for (_, unit, _), width in zip(columns, widths)]))
    lines.append("# " + delimiter.join(["-"*width for width in widths]))
    for line in cells:
        lines.append("  " + delimiter.join([cell.rjust(width) for cell, width in zip(line, widths)]))

    return "\n".join(lines) + "\n"



def candidateEvidence(row):
    """ How strong the evidence of a candidate is: by the first flag of CANDIDATE_FLAGS which applies, then
        the first one which is undetermined, then the fraction of its runs and of the runs of the density
        model.

    Arguments:
        row: [dict] The row of the object.

    Return:
        [tuple] The key to sort by (smaller is stronger), or None if no candidate flag applies or is
            undetermined.
    """

    for rank_offset, state in [(0, 'applies'), (len(CANDIDATE_FLAGS), 'undetermined')]:
        for rank, (name, _) in enumerate(CANDIDATE_FLAGS):
            flag = row['flags'][name]
            if flag['state'] == state:
                fraction = flag['mc_fraction'] if flag['mc_fraction'] is not None else 0.0
                density = flag['density_fraction'] if flag['density_fraction'] is not None else 0.0
                return (rank_offset + rank, -fraction, -density, -len(row['stations']))

    return None



def bestCandidates(rows):
    """ The objects with a candidate flag which applies or is undetermined, the strongest first (see
        candidateEvidence()).

    Arguments:
        rows: [list] The rows of all objects.

    Return:
        [list] The rows of the candidates.
    """

    candidates = [(candidateEvidence(row), row) for row in rows]

    return [row for key, row in sorted([(key, row) for key, row in candidates if key is not None], \
        key=lambda x: x[0])]



def candidatesText(rows, root_link=".."):
    """ The tally of the classes and the flags, in total and by month, and the list of the best candidates.

    Arguments:
        rows: [list] The rows of all objects.

    Keyword arguments:
        root_link: [str] Path of the root folder relative to the folder of the file, to which the paths of
            the reports are joined. ".." by default, for the summary folder under the root.

    Return:
        [str] The text.
    """

    lines = ["Geocentric candidates, generated on {:s} UTC".format( \
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))]
    lines.append("=================================================================")
    lines.append("")

    if rows:
        lines.append("{:d} objects from {:s} to {:s} UTC".format(len(rows), rows[0]['utc'][:10], \
            rows[-1]['utc'][:10]))
    else:
        lines.append("No objects")
    lines.append("")

    ### Classes ###

    months = sorted(set([row['utc'][:7] for row in rows]))
    classes = list(CLASS_STYLES)
    lines.append("Classes")
    lines.append("-------")
    for cls in classes:
        lines.append("{:<42s} {:>6d}".format(CLASS_STYLES[cls][0], len([row for row in rows \
            if row['class'] == cls])))
    lines.append("")

    lines.append("Classes by month (" + ", ".join(["{:d}: {:s}".format(k + 1, CLASS_STYLES[cls][0]) \
        for k, cls in enumerate(classes)]) + ")")
    lines.append("{:<8s} {:>6s}".format("Month", "Total") + "".join([" {:>5d}".format(k + 1) for k \
        in range(len(classes))]))
    for month in months:
        selected = [row for row in rows if row['utc'][:7] == month]
        lines.append("{:<8s} {:>6d}".format(month, len(selected)) + "".join([" {:>5d}".format(len([row \
            for row in selected if row['class'] == cls])) for cls in classes]))
    lines.append("")

    ### Flags ###

    lines.append("Flags (applies / undetermined)")
    lines.append("------------------------------")
    for name, title in FLAG_TITLES:
        lines.append("{:<66s} {:>4d} / {:<4d}".format(title, len([row for row in rows \
            if row['flags'][name]['state'] == 'applies']), len([row for row in rows \
            if row['flags'][name]['state'] == 'undetermined'])))
    lines.append("")

    lines.append("Flags of the candidates by month, applies / undetermined (" + ", ".join([ \
        "{:d}: {:s}".format(k + 1, title) for k, (_, title) in enumerate(CANDIDATE_FLAGS)]) + ")")
    lines.append("{:<8s}".format("Month") + "".join([" {:>9d}".format(k + 1) \
        for k in range(len(CANDIDATE_FLAGS))]))
    for month in months:
        selected = [row for row in rows if row['utc'][:7] == month]
        lines.append("{:<8s}".format(month) + "".join([" {:>9s}".format("{:d}/{:d}".format(len([row \
            for row in selected if row['flags'][name]['state'] == 'applies']), len([row for row in selected \
            if row['flags'][name]['state'] == 'undetermined']))) for name, _ in CANDIDATE_FLAGS]))
    lines.append("")

    ### The best candidates ###

    candidates = bestCandidates(rows)

    lines.append("Best candidates ({:d}), by the strength of the evidence: {:s}; the flags which apply " \
        "first, then the undetermined ones".format(len(candidates), " > ".join([title for _, title \
        in CANDIDATE_FLAGS])))
    lines.append("-"*110)
    lines.append("Flags: state and % of the MC runs of the measurements (/ of the density model, which " \
        "does not decide)")
    for k, row in enumerate(candidates):

        evidence = []
        for name, title in CANDIDATE_FLAGS:
            flag = row['flags'][name]
            if flag['state'] != 'does not apply':
                evidence.append("{:s} {:s}".format(title, flagText(flag)))

        entry = row['entry']
        speed_text, apogee_text = "None", "None"
        if entry is not None:
            speed_text = "{:.3f} km/s".format(entry['speed'])
            if entry['speed_sigma'] is not None:
                speed_text += " +/- {:.0f} m/s".format(1000*entry['speed_sigma'])
            apogee_text = "unbound" if entry['apogee_ht'] is None else "{:,.0f} km".format(entry['apogee_ht'])

        moon_text = "no lunar data"
        if row['moon_lunar_hill'] is not None:
            moon_text = "Moon {:.2f} R_H {:.1f} d before".format(row['moon_lunar_hill'], row['moon_days'])

        lines.append("{:3d}. {:s} UTC  {:s}  class {:s} ({:s}%)".format(k + 1, row['utc'][:19], row['id'], \
            row['class'], valueText(None if row['class_fraction'] is None else 100*row['class_fraction'], \
            "{:.0f}")))
        lines.append("     {:s}".format("; ".join(evidence)))
        lines.append("     V{:.0f} {:s}, apogee {:s}, {:s}, {:d} stations ({:s})".format(ENTRY_INTERFACE_HT, \
            speed_text, apogee_text, moon_text, len(row['stations']), ",".join(row['stations'])))
        lines.append("     report: {:s}".format(os.path.join(root_link, row['report'])))
    lines.append("")

    return "\n".join(lines) + "\n"



def classColor(cls):
    """ The colour of a class in the plots. """

    return CLASS_STYLES.get(cls, (cls, '#000000'))[1]



def classLegend(ax, rows, **kwargs):
    """ A legend of the classes present in the rows, with their counts. """

    handles = []
    for cls, (label, color) in CLASS_STYLES.items():
        n = len([row for row in rows if row['class'] == cls])
        if n:
            handles.append(plt.Line2D([], [], marker='o', linestyle='', color=color, \
                label="{:s} ({:d})".format(label, n)))

    if handles:
        ax.legend(handles=handles, fontsize=7, **kwargs)



def apogeeBands(ax, axis='y'):
    """ Lines of the apogee distances which separate the classes of the orbits: LEO, MEO, HEO/GTO, the reach
        of a close encounter with the Moon, the orbit of the Moon and the Hill sphere of the Earth.
    """

    line = ax.axhline if axis == 'y' else ax.axvline
    for dist, label in [(R_MEAN_EARTH + LEO_APOGEE_HT, "LEO"), (R_MEAN_EARTH + MEO_APOGEE_HT, "MEO"), \
        (R_MEAN_EARTH + GTO_APOGEE_HT, "HEO/GTO"), (MOON_REACH, "Moon reach"), (MOON_DISTANCE, "Moon"), \
        (HILL_RADIUS_EARTH, "Hill sphere")]:

        line(dist, color='0.6', linewidth=0.6, linestyle='--', zorder=1)
        if axis == 'y':
            ax.annotate(label, (1.0, dist), xycoords=('axes fraction', 'data'), xytext=(2, 0), \
                textcoords='offset points', fontsize=7, color='0.4', va='center')
        else:
            ax.annotate(label, (dist, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, 2), \
                textcoords='offset points', fontsize=7, color='0.4', ha='center', rotation=90, va='bottom')



def otherBoundMargin(row):
    """ The margin below the escape speed at the entry interface of the bound of the speed which is not the
        reported one, at its own distance from the centre of the Earth.

    Arguments:
        row: [dict] The row of a solution, from objectRow().

    Return:
        [float] The margin (km/s), or None without the other bound.
    """

    other = 'upper' if row['entry_bound'] == 'lower' else 'lower'

    return row.get('escape_margin_entry_' + other)



def plotSpeedApogee(rows, file_path):
    """ The margin of the speed at the entry interface below the escape speed against the apogee distance, in
        m/s and in units of its Monte Carlo spread. The margin decides whether an object is bound and how far
        its apogee goes, and the apogee separates the families of the artificial orbits from the natural
        objects, which reach the Moon or the Hill sphere. The margin in sigma says how certain it is that an
        object is bound. The points are the reported bound of the speed (the lower one, without the drag above
        the first observed point, for a natural object), and the grey segments go to the other bound. Unbound
        objects are at the top.
    """

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

    # The unbound objects above the farthest bound apogee
    apogees = [row['entry']['apogee_dist'] for row in rows if (row['entry'] is not None) \
        and (row['entry']['apogee_dist'] is not None)]
    top = max([3*HILL_RADIUS_EARTH] + [2*apogee for apogee in apogees])
    for row in rows:
        entry = row['entry']
        if entry is None:
            continue

        margin = 1000*entry['escape_margin']
        sigma = 1000*entry['speed_sigma'] if entry['speed_sigma'] else None
        apogee = entry['apogee_dist'] if entry['apogee_dist'] is not None else top
        color = classColor(row['class'])
        marker = 'o' if entry['bound'] else '^'

        other = otherBoundMargin(row)
        if other is not None:
            axes[0].plot([margin, 1000*other], [apogee, apogee], color='0.75', linewidth=0.8, zorder=2)
        axes[0].errorbar(margin, apogee, xerr=sigma, fmt=marker, markersize=4, color=color, elinewidth=0.8, \
            zorder=3)
        if sigma:
            axes[1].scatter(margin/sigma, apogee, marker=marker, s=16, color=color, zorder=3)

    for ax, label in [(axes[0], "Escape speed minus the speed at {:.0f} km (m/s)"), \
        (axes[1], "Margin below the escape speed at {:.0f} km (MC sigma)")]:

        ax.axvline(0.0, color='k', linewidth=0.8)
        ax.set_xscale('symlog', linthresh=10.0 if ax is axes[0] else 1.0)
        ax.set_xlabel(label.format(ENTRY_INTERFACE_HT))
        apogeeBands(ax)

    axes[1].axvline(2.0, color='0.5', linewidth=0.6, linestyle=':')
    axes[0].set_yscale('log')
    axes[0].set_ylim(R_MEAN_EARTH, 1.2*top)
    axes[0].set_ylabel("Apogee distance at {:.0f} km from the centre of the Earth (km); unbound at the " \
        "top".format(ENTRY_INTERFACE_HT))
    fig.suptitle("GEOCENTRIC: margin below the escape speed at {:.0f} km and apogee".format( \
        ENTRY_INTERFACE_HT))
    classLegend(axes[0], rows, loc='lower left')

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def plotSurvival(rows, file_path):
    """ The lowest height of the previous perigee passage against the apogee distance of the bound of the
        speed the survival test is from: the survival test, which tells the objects which were on their orbit
        (above the survival height) from meteors whose speed is underestimated (thousands of km inside the
        Earth).
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    for row in rows:

        # The apogee of the bound of the speed the survival test is from
        apogee = row.get('survival_apogee_dist')
        if (apogee is None) or (row['previous_perigee_ht'] is None):
            continue

        ax.scatter(apogee, row['previous_perigee_ht'], s=16, color=classColor(row['class']), zorder=3)

    ax.axhline(SURVIVAL_MIN_HT, color='k', linewidth=0.8)
    ax.axhline(0.0, color='0.5', linewidth=0.6, linestyle=':')
    ax.annotate("survival height {:.0f} km".format(SURVIVAL_MIN_HT), (0.01, SURVIVAL_MIN_HT), \
        xycoords=('axes fraction', 'data'), xytext=(0, 3), textcoords='offset points', fontsize=7)
    apogeeBands(ax, axis='x')

    ax.set_xscale('log')
    ax.set_yscale('symlog', linthresh=100.0)
    ax.set_xlabel("Apogee distance at {:.0f} km (km)".format(ENTRY_INTERFACE_HT))
    ax.set_ylabel("Lowest height of the previous perigee passage (km)")
    ax.set_title("GEOCENTRIC: survival test of the previous perigee passage", pad=30)
    classLegend(ax, rows, loc='upper left', bbox_to_anchor=(1.01, 1.0))

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def plotInclinationApogee(rows, file_path):
    """ The inclination at the entry interface against the apogee distance. Artificial objects cluster at the
        inclinations of their launch sites and missions, natural objects do not, and the Moon keeps its orbit
        within 18-29 deg of the equator.
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    for row in rows:
        entry = row['entry']
        if (entry is None) or (entry['apogee_dist'] is None):
            continue

        ax.errorbar(entry['apogee_dist'], entry['i'], yerr=entry['i_sigma'], fmt='o', markersize=4, \
            color=classColor(row['class']), elinewidth=0.8, zorder=3)

    ax.axhspan(*MOON_INCLINATION_RANGE, color='0.9', zorder=0)
    ax.annotate("orbit of the Moon", (0.01, MOON_INCLINATION_RANGE[1]), xycoords=('axes fraction', 'data'), \
        xytext=(0, 2), textcoords='offset points', fontsize=7, color='0.4')
    for inclination, label in ARTIFICIAL_INCLINATIONS:
        ax.axhline(inclination, color='0.6', linewidth=0.6, linestyle=':')
        ax.annotate(label, (0.01, inclination), xycoords=('axes fraction', 'data'), xytext=(0, 2), \
            textcoords='offset points', fontsize=7, color='0.4')
    apogeeBands(ax, axis='x')

    ax.set_xscale('log')
    ax.set_ylim(0.0, 180.0)
    ax.set_xlabel("Apogee distance at {:.0f} km (km)".format(ENTRY_INTERFACE_HT))
    ax.set_ylabel("Inclination at {:.0f} km (deg, equator of date)".format(ENTRY_INTERFACE_HT))
    ax.set_title("GEOCENTRIC: inclination and apogee", pad=30)
    classLegend(ax, rows, loc='upper left', bbox_to_anchor=(1.01, 1.0))

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def plotLunarApproach(rows, file_path):
    """ The last close encounter with the Moon (or the closest approach without one) against the days before
        the entry, with the limits of a close encounter and of the precedence of an encounter over a capture.
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    for row in rows:
        if row['moon_lunar_hill'] is None:
            continue

        ax.scatter(max(row['moon_days'], 0.01), row['moon_lunar_hill'], s=16, \
            color=classColor(row['class']), zorder=3)

    ax.axhline(ENCOUNTER_N_HILL, color='k', linewidth=0.8)
    ax.axhline(1.0, color='0.5', linewidth=0.6, linestyle='--')
    ax.axhline(MOON_RADIUS/LUNAR_HILL_RADIUS, color='0.5', linewidth=0.6, linestyle=':')
    for value, label in [(ENCOUNTER_N_HILL, "close encounter"), (1.0, "1 lunar Hill radius"), \
        (MOON_RADIUS/LUNAR_HILL_RADIUS, "surface of the Moon")]:
        ax.annotate(label, (0.01, value), xycoords=('axes fraction', 'data'), xytext=(0, 2), \
            textcoords='offset points', fontsize=7, color='0.3')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel("Days before the entry")
    ax.set_ylabel("Last close encounter, or closest approach, to the Moon (lunar Hill radii)")
    ax.set_title("GEOCENTRIC: approaches to the Moon on the path back")
    classLegend(ax, rows, loc='lower right')

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def plotCounts(rows, file_path):
    """ The number of objects of each class by month, or by day for less than two months of data. """

    fig, ax = plt.subplots(figsize=(9, 4.5))

    if rows:
        by_day = (rows[-1]['jd'] - rows[0]['jd']) < 60
        key_len = 10 if by_day else 7
        bins = sorted(set([row['utc'][:key_len] for row in rows]))
        x = np.arange(len(bins))
        bottom = np.zeros(len(bins))
        for cls, (label, color) in CLASS_STYLES.items():
            counts = np.array([len([row for row in rows if (row['class'] == cls) \
                and (row['utc'][:key_len] == name)]) for name in bins])
            if np.any(counts):
                ax.bar(x, counts, bottom=bottom, color=color, label=label, width=0.8)
                bottom += counts

        step = max(1, len(bins)//20)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(bins[::step], rotation=60, fontsize=7, ha='right')
        ax.legend(fontsize=7)

    ax.set_ylabel("Objects")
    ax.set_title("GEOCENTRIC: objects by class")

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def plotMap(rows, file_path):
    """ The beginning points of the objects on a map of the world, coloured by class. """

    fig = plt.figure(figsize=(12, 6.5))
    ax = fig.add_subplot(1, 1, 1)

    lats = np.array([row['lat'] for row in rows])
    lons = np.array([row['lon'] for row in rows])
    colors = [classColor(row['class']) for row in rows]

    # The map of the coasts is optional
    try:
        basemap = importBasemap()
    except ImportError:
        basemap = None

    if basemap is not None:
        m = basemap(projection='cyl', resolution='c', ax=ax)
        m.drawmapboundary(fill_color='#E8F0F8')
        m.fillcontinents(color='#F2F2F2', lake_color='#E8F0F8', zorder=1)
        m.drawcoastlines(color='0.6', linewidth=0.4)
        x, y = m(lons, lats)
    else:
        x, y = lons, lats
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")

    ax.scatter(x, y, s=14, c=colors, zorder=5, edgecolors='k', linewidths=0.3)
    ax.set_title("GEOCENTRIC: beginning points")
    classLegend(ax, rows, loc='lower left')

    fig.savefig(file_path, dpi=120, bbox_inches='tight')
    plt.close(fig)



def synodicPath(days, positions, jd_entry):
    """ A path in the frame which rotates with the Moon around the Earth, scaled by the distance of the Moon,
        so the Moon is always at (1, 0).

    Arguments:
        days: [ndarray] Days before the entry of the points of the path.
        positions: [ndarray] Positions relative to the centre of the Earth (km, ECI of date), shape (N, 3).
        jd_entry: [float] Julian date of the entry.

    Return:
        (x, y): [ndarray] Coordinates toward the Moon and ahead of it in its orbit (distances of the Moon).
    """

    # The Moon at the times of the path, and one second later for the direction of its motion, in the fixed
    #   axes of the propagation of the path, the frame of date at the entry
    jd = jd_entry - np.asarray(days)
    moon, _ = thirdBodyPositionsFast(np.concatenate([jd, jd + 1.0/86400.0]), frame_jd=jd_entry)
    moon_pos, moon_next = moon[:len(jd)], moon[len(jd):]

    return eci2Synodic(positions, moon_pos, moon_next - moon_pos)



def plotSynodic(root_dir, rows, file_path):
    """ The paths back from the entry of the best candidates in the frame which rotates with the Moon (see
        synodicPath()), one panel each, from the entry back to a few days before the last close encounter with
        the Moon, or over SYNODIC_DAYS without one. The Moon stays at one point, so a close encounter or a
        launch from the Moon shows as a pass by that point, and its Hill sphere is a fixed circle.
    """

    # The best candidates with a path back, up to MAX_SYNODIC_PATHS of them
    candidates = []
    for row in bestCandidates(rows):
        if len(candidates) >= MAX_SYNODIC_PATHS:
            break
        try:
            geo_traj = loadPickle(*os.path.split(os.path.join(root_dir, row['pickle'])))
        except Exception:
            continue
        encounter = geo_traj.encounter
        if (encounter is not None) and ('track' in encounter) and (len(encounter['track'][0]) >= 2):
            candidates.append((row, geo_traj))

    n_cols = 3
    n_rows = max(int(np.ceil(len(candidates)/n_cols)), 1)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), squeeze=False)
    angle = np.linspace(0.0, 2*np.pi, 200)
    hill = ENCOUNTER_N_HILL*LUNAR_HILL_RADIUS/MOON_DISTANCE

    for ax, (row, geo_traj) in zip(axes.ravel(), candidates):

        encounter = geo_traj.encounter

        # The path is from the bound of the speed at the entry interface which the encounter is from
        entry = entryBoundState(geo_traj.nominal, encounter.get('bound', 'upper'))
        if entry is None:
            entry = geo_traj.nominal['entry']

        # Back to a few days before the last close encounter, through the position at the encounter, as the
        #   path is stored every few hours
        days, positions = encounter['track']
        span = SYNODIC_DAYS
        close = encounter['close'] or encounter['intersects']
        if close:
            span = encounter['days_before_entry'] + SYNODIC_MARGIN_DAYS
        keep = days <= span
        days, positions = days[keep], positions[keep]
        k_close = None
        if close and (encounter.get('position') is not None):

            # The position is in the frame of date of the encounter, the path in the one of the entry
            position = eciJ2000ToDate(entry['jd'], eciDateToJ2000(encounter['jd'], \
                np.array(encounter['position'])))
            k_close = int(np.searchsorted(days, encounter['days_before_entry']))
            days = np.insert(days, k_close, encounter['days_before_entry'])
            positions = np.insert(positions, k_close, position, axis=0)
        elif close:
            k_close = int(np.argmin(np.abs(days - encounter['days_before_entry'])))
        x, y = synodicPath(days, positions, entry['jd'])

        ax.plot(x, y, color='#0072B2', linewidth=0.8)
        ax.scatter([x[0]], [y[0]], s=12, color='k', zorder=4)
        ax.scatter([0.0], [0.0], s=40, color='#0072B2', zorder=5)
        ax.scatter([1.0], [0.0], s=20, color='0.4', zorder=5)
        ax.plot(1.0 + hill*np.cos(angle), hill*np.sin(angle), color='0.5', linewidth=0.6, linestyle='--')

        # The last close encounter
        if k_close is not None:
            ax.scatter([x[k_close]], [y[k_close]], marker='*', s=60, color='#D55E00', zorder=6)

        limit = max(1.3, 1.1*np.max(np.abs(np.concatenate([x, y]))))
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)
        ax.set_title("{:s} {:s}\n{:s} bound, Moon {:.2f} R_H {:.1f} d before".format(row['utc'][:16], \
            row['class'], encounter.get('bound', 'upper'), encounter['min_lunar_hill'], \
            encounter['days_before_entry']), fontsize=8)

    for ax in axes.ravel()[len(candidates):]:
        ax.axis('off')

    fig.suptitle("GEOCENTRIC: paths back of the best candidates in the Earth-Moon rotating frame\n" \
        "(distances of the Moon; the Moon at (1, 0) with {:.0f} lunar Hill radii dashed, the entry a black " \
        "dot, the last close encounter a star)".format(ENCOUNTER_N_HILL), fontsize=9)

    fig.savefig(file_path, dpi=110, bbox_inches='tight')
    plt.close(fig)



# The plots: file name, title and function
PLOTS = [
    ("geocentric_speed_apogee.png", "Speed at 122 km and apogee", 'speed_apogee'),
    ("geocentric_survival.png", "Survival test of the previous perigee passage", 'survival'),
    ("geocentric_inclination_apogee.png", "Inclination and apogee", 'inclination'),
    ("geocentric_synodic.png", "Paths back of the best candidates (Earth-Moon rotating frame)", 'synodic'),
    ("geocentric_lunar_approach.png", "Approaches to the Moon", 'lunar'),
    ("geocentric_counts.png", "Objects by class", 'counts'),
    ("geocentric_map.png", "Beginning points", 'map'),
    ]



def savePlots(root_dir, rows, plots_dir):
    """ Save all plots of the objects.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        rows: [list] The rows of the objects.
        plots_dir: [str] Folder of the plots.
    """

    mkdirP(plots_dir)

    functions = {'speed_apogee': plotSpeedApogee, 'survival': plotSurvival, \
        'inclination': plotInclinationApogee, 'lunar': plotLunarApproach, 'counts': plotCounts, \
        'map': plotMap}

    for file_name, _, kind in PLOTS:

        # Save through a temporary file, so the page never shows a half written plot
        file_path = os.path.join(plots_dir, file_name)
        tmp_path = temporaryPath(file_path)
        if kind == 'synodic':
            plotSynodic(root_dir, rows, tmp_path)
        else:
            functions[kind](rows, tmp_path)
        os.replace(tmp_path, file_path)



def indexHtml(rows, summary_files, root_link="..", plot_files=None):
    """ The static page which links the tally, the summaries, the plots and the reports of the candidates.

    Arguments:
        rows: [list] The rows of all objects.
        summary_files: [list] (title, path relative to the summary folder) of the summary files.

    Keyword arguments:
        root_link: [str] Path of the root folder relative to the folder of the page, to which the paths of the
            reports are joined. ".." by default, for the summary folder under the root.
        plot_files: [list] The names of the plots of this rebuild. None by default, in which case all are
            listed.

    Return:
        [str] The page.
    """

    link = urlPath(root_link)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    lines = ["<!DOCTYPE html>", "<html><head><meta charset=\"utf-8\">", \
        "<title>Geocentric solutions (private)</title>", \
        "<style>body{font-family:sans-serif;margin:2em;max-width:1200px} td,th{padding:2px 8px;" \
        "font-size:13px;text-align:left} tr:nth-child(even){background:#f3f3f3} img{max-width:100%;" \
        "border:1px solid #ddd} code{font-size:12px}</style>", "</head><body>"]
    lines.append("<h1>Geocentric solutions (objects bound to the Earth)</h1>")
    lines.append("<p>Private view, not served by the web server. Generated on {:s} UTC from {:d} " \
        "solutions.</p>".format(now, len(rows)))

    # The tally of the classes
    lines.append("<h2>Classes</h2><table><tr><th>Class</th><th>Objects</th></tr>")
    for cls, (label, color) in CLASS_STYLES.items():
        lines.append("<tr><td><span style=\"color:{:s}\">&#9679;</span> {:s}</td><td>{:d}</td></tr>".format( \
            color, html.escape(label), len([row for row in rows if row['class'] == cls])))
    lines.append("</table>")

    # The best candidates, with the links to their reports
    candidates = bestCandidates(rows)
    lines.append("<h2>Best candidates ({:d})</h2>".format(len(candidates)))
    lines.append("<p>Ranked by the strength of the evidence: {:s}. A: applies, U: undetermined, then the % " \
        "of the Monte Carlo runs of the measurements / of the density model.</p>".format(html.escape( \
        " > ".join([title for _, title in CANDIDATE_FLAGS]), quote=False)))
    lines.append("<table><tr><th>#</th><th>Time (UTC)</th><th>Class</th><th>Evidence</th><th>V122 (km/s)" \
        "</th><th>Apogee (km)</th><th>Moon (R_H, days)</th><th>Stations</th><th>Report</th></tr>")
    for k, row in enumerate(candidates):
        entry = row['entry']
        evidence = ", ".join(["{:s} {:s}".format(title, flagText(row['flags'][name])) for name, title \
            in CANDIDATE_FLAGS if row['flags'][name]['state'] != 'does not apply'])
        speed = "None" if entry is None else "{:.3f}".format(entry['speed'])
        if (entry is not None) and (entry['speed_sigma'] is not None):
            speed += " &plusmn; {:.0f} m/s".format(1000*entry['speed_sigma'])
        apogee = "None" if entry is None else ("unbound" if entry['apogee_ht'] is None \
            else "{:,.0f}".format(entry['apogee_ht']))
        moon = "" if row['moon_lunar_hill'] is None else "{:.2f}, {:.1f}".format(row['moon_lunar_hill'], \
            row['moon_days'])
        lines.append("<tr><td>{:d}</td><td>{:s}</td><td>{:s}</td><td>{:s}</td><td>{:s}</td><td>{:s}</td>" \
            "<td>{:s}</td><td>{:s}</td><td><a href=\"{:s}/{:s}\">report</a> " \
            "<a href=\"{:s}/{:s}/\">folder</a></td></tr>".format(k + 1, row['utc'][:19], row['class'], \
            html.escape(evidence), speed, apogee, moon, html.escape(",".join(row['stations'])), link, \
            urlPath(row['report']), link, urlPath(row['dir'])))
    lines.append("</table>")

    # The files
    lines.append("<h2>Files</h2><ul>")
    lines.append("<li><a href=\"{:s}\">Tally of the classes and the flags, and the best candidates</a></li>" \
        .format(CANDIDATES_FILE))
    for title, path in summary_files:
        lines.append("<li><a href=\"{:s}\">{:s}</a></li>".format(urlPath(path), html.escape(title)))
    lines.append("</ul>")

    # The plots
    lines.append("<h2>Plots</h2>")
    for file_name, title, _ in PLOTS:
        if (plot_files is not None) and (file_name not in plot_files):
            continue
        lines.append("<h3>{:s}</h3><a href=\"{:s}/{:s}\"><img src=\"{:s}/{:s}\" alt=\"{:s}\"></a>".format( \
            html.escape(title), PLOTS_DIR, file_name, PLOTS_DIR, file_name, html.escape(title)))

    # All objects, newest first
    lines.append("<h2>All objects ({:d}), newest first</h2>".format(len(rows)))
    lines.append("<table><tr><th>Time (UTC)</th><th>Class</th><th>Label</th><th>Report</th></tr>")
    for row in rows[::-1]:
        lines.append("<tr><td>{:s}</td><td>{:s}</td><td>{:s}</td><td><a href=\"{:s}/{:s}\">report</a></td>" \
            "</tr>".format(row['utc'][:19], row['class'], html.escape(row['label'][:160]), link, \
            urlPath(row['report'])))
    lines.append("</table></body></html>")

    return "\n".join(lines) + "\n"



def writeSummaries(rows, summary_dir):
    """ Write the daily, monthly, yearly and all-time summaries, and those of the two newest days.

    Arguments:
        rows: [list] The rows of all objects.
        summary_dir: [str] The summary folder.

    Return:
        [list] (title, path relative to the summary folder) of the summaries the index links.
    """

    for name in [DAILY_DIR, MONTHLY_DIR, YEARLY_DIR]:
        mkdirP(os.path.join(summary_dir, name))

    groups = collections.OrderedDict()
    for row in rows:
        day = row['utc'][:10].replace("-", "")
        for kind, key in [(DAILY_DIR, day), (MONTHLY_DIR, day[:6]), (YEARLY_DIR, day[:4])]:
            groups.setdefault((kind, key), []).append(row)

    written = []
    for (kind, key), group in groups.items():
        file_name = "{:s}_{:s}_{:s}.txt".format(SUMMARY_PREFIX, kind, key)
        writeFileAtomic(os.path.join(summary_dir, kind, file_name), summaryText(group, \
            "{:s} {:s}".format(kind, key)))
        written.append((kind, key, os.path.join(kind, file_name)))

    files = []
    writeFileAtomic(os.path.join(summary_dir, "{:s}_all.txt".format(SUMMARY_PREFIX)), summaryText(rows, \
        "all objects"))
    files.append(("All objects", "{:s}_all.txt".format(SUMMARY_PREFIX)))

    # The two newest days with objects, as the latest and yesterday's summaries of the main pipeline
    days = sorted([key for kind, key, _ in written if kind == DAILY_DIR])
    for name, day in [("latest_daily", days[-1] if days else None), ("yesterday", days[-2] \
        if len(days) > 1 else None)]:
        file_name = "{:s}_{:s}.txt".format(SUMMARY_PREFIX, name)

        # An alias without a day is removed, so it does not keep the objects of a removed day
        if day is None:
            if os.path.isfile(os.path.join(summary_dir, file_name)):
                os.remove(os.path.join(summary_dir, file_name))
            continue
        group = groups[(DAILY_DIR, day)]
        writeFileAtomic(os.path.join(summary_dir, file_name), summaryText(group, "{:s}, {:s}".format(name, \
            day)))
        files.append(("{:s} ({:s})".format(name.replace("_", " ").capitalize(), day), file_name))

    for kind, title in [(YEARLY_DIR, "Year"), (MONTHLY_DIR, "Month"), (DAILY_DIR, "Day")]:
        for kind_k, key, path in sorted(written, key=lambda x: x[1], reverse=True):
            if kind_k == kind:
                files.append(("{:s} {:s}".format(title, key), path))

    return files



def removeOldSummaries(summary_dir, files):
    """ Remove the summaries of the days, months and years which have no objects any more. Other files in the
        folders are kept.

    Arguments:
        summary_dir: [str] The summary folder.
        files: [list] (title, path relative to the summary folder) of the current summaries, from
            writeSummaries().
    """

    current = [path for _, path in files]

    for kind in [DAILY_DIR, MONTHLY_DIR, YEARLY_DIR]:

        pattern = "{:s}_{:s}_[0-9]+[.]txt$".format(SUMMARY_PREFIX, kind)
        for file_name in os.listdir(os.path.join(summary_dir, kind)):

            path = os.path.join(kind, file_name)
            if re.match(pattern, file_name) and (path not in current):
                os.remove(os.path.join(summary_dir, path))



def aggregate(root_dir, summary_dir=None, plots=True, verbose=True):
    """ Scan the geocentric solutions and write the summaries, the tally of the candidates, the plots and the
        index page.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline, with the solutions under trajectories/.

    Keyword arguments:
        summary_dir: [str] Output folder. None by default, in which case it is summary/ under the root.
        plots: [bool] Save the plots. True by default.
        verbose: [bool] Print the progress. True by default.

    Return:
        [list] The rows of the objects, or None if the solutions could not be scanned, in which case nothing
            is written and the files of the previous rebuild are kept.
    """

    if summary_dir is None:
        summary_dir = os.path.join(root_dir, SUMMARY_DIR)
    mkdirP(summary_dir)

    # A scan which fails would publish an empty or partial archive, so the previous files are kept
    try:
        rows = loadRows(root_dir, cache_path=os.path.join(summary_dir, ROWS_CACHE_FILE), verbose=verbose)

    except OSError as e:
        print("The geocentric solutions could not be scanned, the summaries are not updated: {:s}".format( \
            repr(e)))
        return None

    files = writeSummaries(rows, summary_dir)

    # The links to the reports from the summary folder
    root_link = os.path.relpath(root_dir, summary_dir).replace(os.sep, "/")

    writeFileAtomic(os.path.join(summary_dir, CANDIDATES_FILE), candidatesText(rows, root_link=root_link))

    # The index links only the plots of this rebuild, not those left by an earlier one
    plot_files = []
    if plots:
        savePlots(root_dir, rows, os.path.join(summary_dir, PLOTS_DIR))
        plot_files = [file_name for file_name, _, _ in PLOTS]

    writeFileAtomic(os.path.join(summary_dir, INDEX_FILE), indexHtml(rows, files, root_link=root_link, \
        plot_files=plot_files))

    # The periods whose objects are gone, after the index which linked them is replaced
    removeOldSummaries(summary_dir, files)

    if verbose:
        print("Wrote the summaries, the candidates and the index to {:s}".format(summary_dir))

    return rows



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Write the summaries, the tally of the candidates, the plots and the private index page of the geocentric solutions under ROOT_DIR/trajectories, to ROOT_DIR/summary.")

    arg_parser.add_argument('root_dir', metavar='ROOT_DIR', type=str, \
        help="Root folder of the geocentric pipeline, with the solutions in trajectories/YYYY/YYYYMM/YYYYMMDD/<id>/.")

    arg_parser.add_argument('-o', '--output', metavar='OUTPUT_DIR', type=str, \
        help="Output folder. ROOT_DIR/summary by default.")

    arg_parser.add_argument('--skipplots', action='store_true', \
        help="Do not save the plots.")

    arg_parser.add_argument('-a', '--auto', action='store_true', \
        help="Rebuild periodically, every --autofreq minutes.")

    arg_parser.add_argument('--autofreq', metavar='MINUTES', type=float, default=AUTO_FREQUENCY, \
        help="Minutes between two rebuilds in the auto mode. {:.0f} by default.".format(AUTO_FREQUENCY))

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ############################


    # The plots are saved without a display
    import matplotlib
    matplotlib.use('Agg')

    while True:

        t_start = time.time()
        rows = aggregate(cml_args.root_dir, summary_dir=cml_args.output, plots=(not cml_args.skipplots))

        # A single rebuild which could not scan the solutions fails, while the auto mode tries again later
        if not cml_args.auto:
            if rows is None:
                sys.exit(1)
            break

        # Wait for the next rebuild
        wait = max(60.0*cml_args.autofreq - (time.time() - t_start), 0.0)
        print("Next rebuild in {:.1f} minutes".format(wait/60.0))
        time.sleep(wait)
