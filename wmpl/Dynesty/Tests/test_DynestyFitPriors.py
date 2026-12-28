""" Tests the priors made from a manual MetSim fit.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitPriors.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
from unittest.mock import patch

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.FitPriors import FitPriorsError, fragmentationHeightRanges, priorsFromConstants, \
    writePriorsFromFit
from wmpl.Dynesty.Likelihood import addFragToConst, checkFixedValues, constructConstants, \
    logLikelihoodDynesty, runSimulationDynesty
from wmpl.Dynesty.Observations import NoLightCurveError
from wmpl.Dynesty.Priors import appendExtraPriorsToBounds, loadPriorsAndGenerateBounds, splitPriorLine
from wmpl.Dynesty.Tests.test_DynestyCameras import loadExample
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE
from wmpl.MetSim.GUI import FragmentationEntry, saveConstants
from wmpl.MetSim.MetSimErosion import Constants, constantsRelativeToGround
from wmpl.Utils.Pickling import loadPickle, savePickle


# Values of a fragmentation entry
ENTRY_VALUES = ('frag_type', 'height', 'number', 'mass_percent', 'sigma', 'gamma', 'erosion_coeff', \
    'grain_mass_min', 'grain_mass_max', 'mass_index', 'upward_only', 'name', 'parent')



def manualFit(**kwargs):
    """ Make the constants of a manual fit of the example event with all types of fragmentation entries.

    Keyword arguments:
        **kwargs: Values of the constants to replace.

    Return:
        const: [Constants object] Constants of the fit.
    """

    const = Constants()
    const.v_init, const.zenith_angle, const.m_init = 67800.0, 0.496, 2.6e-6
    const.rho, const.sigma = 225.0, 3.8e-8
    const.erosion_height_start, const.erosion_coeff = 115550.0, 2.95e-7
    const.erosion_height_change, const.erosion_coeff_change = 104000.0, 1e-7
    const.erosion_rho_change, const.erosion_sigma_change = 300.0, 2e-8
    const.erosion_mass_min, const.erosion_mass_max = 2.85e-11, 9.6e-8
    const.shape_change_coeff = 0.5
    const.disruption_on = False
    const.h_kill = 90000.0
    const.fragmentation_on = True

    const.fragmentation_entries = [ \
        FragmentationEntry('EF', 113000.0, 2, 30.0, 3e-8, None, 3e-7, 1e-11, 1e-9, 2.0, name='G'), \
        FragmentationEntry('M', 112000.0, None, None, 2e-8, 1.1, None, None, None, None), \
        FragmentationEntry('F', 110000.0, 1, 20.0, None, None, None, None, None, None, parent='G'), \
        FragmentationEntry('A', 109000.0, None, None, 1e-8, None, None, None, None, None), \
        FragmentationEntry('EF', 109000.0, 1, 100.0, 1e-8, None, 1e-7, 1e-11, 1e-10, 1.8), \
        FragmentationEntry('D', 105000.0, None, 10.0, None, None, None, 1e-11, 1e-10, 2.2), \
        FragmentationEntry('M', 106000.0, None, None, 2e-8, None, 1e-7, None, None, None, \
            upward_only=True)]

    for name, value in kwargs.items():
        setattr(const, name, value)

    return const



def loadManualFit(tmp_path, const, **kwargs):
    """ Save a manual fit, make the priors from it and read them for the example event.

    Arguments:
        tmp_path: [Path object] Folder for the files.
        const: [Constants object] Constants of the manual fit.
        **kwargs: Options of writePriorsFromFit.

    Return:
        obs, bounds, flags_dict, fixed_values, manual_fit: [tuple] Observations, the priors and the values of
            the sampled parameters in the manual fit.
    """

    saveConstants(const, str(tmp_path), 'fit.json')
    prior_file, extraprior_file, manual_fit = writePriorsFromFit(str(tmp_path/'fit.json'), str(tmp_path), \
        **kwargs)

    obs = loadExample()
    bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(obs, prior_file)
    bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(obs, bounds, flags_dict, fixed_values, \
        extraprior_file)

    return obs, bounds, flags_dict, fixed_values, manual_fit



def testLinesAreSplitOutsideOfTheBrackets():
    """ Check that the commas in expressions and names do not split a line of a prior file. """

    assert splitPriorLine("rho, 100, 4000, log # Density, (kg/m^3)") == ['rho', '100', '4000', 'log']
    assert splitPriorLine("noise_lum,1,np.maximum(n_lum0,[5, 6][0]),log") \
        == ['noise_lum', '1', 'np.maximum(n_lum0,[5, 6][0])', 'log']
    assert splitPriorLine("name,'A, #1',fix") == ['name', "'A, #1'", 'fix']



def testManualFitIsInsideAllRanges(tmp_path):
    """ Check that every sampled value of the manual fit is inside its range, and that the simulation with
        these values has the constants of the manual fit.
    """

    const = manualFit()
    obs, bounds, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, const)
    checkFixedValues(fixed_values)

    assert set(flags_dict) == set(manual_fit) | {'noise_lag', 'noise_lum'}
    assert {'rho', 'erosion_rho_change', 'height_EF0', 'gamma_M0', 'mass_index_D0'} <= set(flags_dict)

    for (bound_min, bound_max), name in zip(bounds, flags_dict):

        if name in manual_fit:
            value = manual_fit[name]
            if 'norm' in flags_dict[name]:
                assert np.isclose(bound_max, value)
            else:
                assert bound_min < (np.log10(value) if 'log' in flags_dict[name] else value) < bound_max

    # Simulate the inertial values as given
    obs.v_rotation = 0.0
    names = list(manual_fit)
    const_run = constructConstants([manual_fit[name] for name in names], obs, names, fixed_values)

    for name in ('v_init', 'zenith_angle', 'm_init', 'rho', 'sigma', 'gamma', 'rho_grain', 'dt', 'h_kill', \
        'lum_eff_type', 'shape_change_coeff', 'erosion_on', 'disruption_on', 'erosion_height_change', \
        'erosion_rho_change', 'erosion_sigma_change', 'erosion_coeff_change', 'erosion_mass_max'):

        assert np.isclose(getattr(const_run, name), getattr(const, name), rtol=1e-12), name

    assert len(const_run.fragmentation_entries) == len(const.fragmentation_entries)
    for entry_run, entry in zip(const_run.fragmentation_entries, const.fragmentation_entries):
        for name in ENTRY_VALUES:
            assert getattr(entry_run, name) == getattr(entry, name), (entry.frag_type, name)



def testPriorsAreReadFromLines(tmp_path):
    """ Check that the lines of the priors can be read without a file, also if there is no light curve. """

    const = manualFit()
    obs, bounds, flags_dict, fixed_values, _ = loadManualFit(tmp_path, const)
    assert len(bounds) > 10

    prior_lines, extraprior_lines, _ = priorsFromConstants(const)
    priors = loadPriorsAndGenerateBounds(obs, prior_lines)
    assert appendExtraPriorsToBounds(obs, *priors, extraprior_lines) == (bounds, flags_dict, fixed_values)

    # Leave out the light curve
    obs.height_lum, obs.luminosity, obs.absolute_magnitudes = np.array([]), np.array([]), np.array([])
    obs.available_data = ('lag', )
    priors = appendExtraPriorsToBounds(obs, *loadPriorsAndGenerateBounds(obs, prior_lines), extraprior_lines)
    assert list(priors[1]) == [name for name in flags_dict if name != 'noise_lum']
    assert priors[0] == [bound for name, bound in zip(flags_dict, bounds) if name != 'noise_lum']
    assert priors[2] == fixed_values



def testOnlyTheChosenParametersAreSampled(tmp_path):
    """ Check that the parameters are chosen by their name or by the fragmentation entry. """

    _, _, flags_dict, fixed_values, _ = loadManualFit(tmp_path, manualFit(), \
        fit_params=['zenith_angle', 'EF1', 'height_EF0'])

    assert set(flags_dict) == {'zenith_angle', 'height_EF0', 'sigma_EF1', 'erosion_coeff_EF1', \
        'grain_mass_min_EF1', 'grain_mass_max_EF1', 'mass_index_EF1', 'noise_lag', 'noise_lum'}

    # The other parameters are fixed to the manual fit
    assert fixed_values['rho'] == 225.0
    assert fixed_values['mass_percent_EF0'] == 30.0

    # The whole mass and the values which are not used cannot be fitted
    for name in ('mass_percent_EF1', 'gamma_EF0', 'EF2', 'density'):
        with pytest.raises(FitPriorsError, match=name):
            priorsFromConstants(manualFit(), fit_params=['rho', name])



def testRelativeNoise(tmp_path):
    """ Check that the relative noise is only sampled if it is chosen, that the constant noise can then be as
        low as that of the faintest point, and that the relative noise is used in the likelihood.
    """

    const = manualFit()
    _, _, flags_dict, _, _ = loadManualFit(tmp_path, const)
    assert 'noise_lum_rel' not in flags_dict

    obs, bounds, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, const, rel_noise=True)
    bounds = dict(zip(flags_dict, bounds))
    assert np.allclose(bounds['noise_lum_rel'], [-3, 0])
    assert 10**bounds['noise_lum'][0] <= np.min(obs.luminosity)/10*(1 + 1e-9)
    assert len([name for name in flags_dict if name == 'noise_lum']) == 1

    # Compute the likelihood of the manual fit with different relative noise
    fixed_values = dict(fixed_values, **manual_fit)
    fixed_values.update(noise_lum=obs.noise_lum, noise_lag=obs.noise_lag)
    obs.disruption_on, obs.fit_data = False, ('lum', )
    log_likelihood = [logLikelihoodDynesty([noise], obs, {'noise_lum_rel': []}, fixed_values) \
        for noise in (0.01, 0.1, 0.5)]
    assert np.all(np.isfinite(log_likelihood))
    assert len(set(log_likelihood)) == 3



def testEqualParametersStayEqual(tmp_path):
    """ Check that the parameters after the erosion change follow the main ones if they are equal in the
        manual fit, unless they are chosen.
    """

    const = manualFit(erosion_rho_change=225.0, erosion_sigma_change=3.8e-8)
    obs, _, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, const)

    assert not {'erosion_rho_change', 'erosion_sigma_change', 'height_EF1'} & set(flags_dict)
    assert 'erosion_coeff_change' in flags_dict

    # Simulate another density and another height of the first of the two entries at the same height
    values = dict(manual_fit, rho=400.0, height_A0=108500.0)
    const_run = constructConstants(list(values.values()), obs, list(values), fixed_values)

    assert const_run.erosion_rho_change == const_run.rho == 400.0
    assert const_run.erosion_sigma_change == const_run.sigma
    assert [entry.height for entry in const_run.fragmentation_entries[3:5]] == [108500.0, 108500.0]
    assert const_run.fragmentation_entries[0].name == 'G'

    _, _, flags_dict, _, _ = loadManualFit(tmp_path, const, fit_params=['rho', 'erosion_rho_change', \
        'height_EF1'])
    assert {'rho', 'erosion_rho_change', 'height_EF1'} <= set(flags_dict)



def testGrainDistributionOfTheManualFitIsSimulated(tmp_path):
    """ Check that a manual fit with the gamma distribution of the grains is simulated with it, and that its
        name is not taken for the drag coefficient gamma, which gives the power law.
    """

    luminosity = {}
    for distribution in ('powerlaw', 'gamma'):

        obs, _, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, \
            manualFit(erosion_grain_distribution=distribution, fragmentation_on=False))
        values = dict(manual_fit, noise_lag=10.0, noise_lum=5.0)
        sr = runSimulationDynesty([values[name] for name in flags_dict], obs, list(flags_dict), fixed_values)

        assert sr.const.erosion_grain_distribution == distribution
        luminosity[distribution] = np.max(sr.luminosity_arr)

    assert not np.isclose(luminosity['gamma'], luminosity['powerlaw'], rtol=0.01)



def testDecreasingDensityIsFittedAlone(tmp_path):
    """ Check that a density which decreases at the erosion change is only fitted if the first one is fixed,
        as the likelihood does not allow it otherwise.
    """

    const = manualFit(erosion_rho_change=200.0)

    _, _, flags_dict, fixed_values, _ = loadManualFit(tmp_path, const)
    assert 'rho' in flags_dict
    assert fixed_values['erosion_rho_change'] == 200.0

    _, _, flags_dict, _, _ = loadManualFit(tmp_path, const, fit_params=['erosion_rho_change'])
    assert 'erosion_rho_change' in flags_dict

    with pytest.raises(FitPriorsError, match="cannot be fitted together"):
        priorsFromConstants(const, fit_params=['rho', 'erosion_rho_change'])



def testHeightRangesKeepTheOrderOfTheEntries():
    """ Check that the height ranges end in the middle between two entries. """

    entries = [FragmentationEntry('M', height, None, None, 1e-8, None, None, None, None, None) \
        for height in (100000.0, 98000.0, 98000.0, 80000.0)]
    entries.append(FragmentationEntry('M', 99000.0, None, None, 1e-8, None, None, None, None, None, \
        upward_only=True))

    ranges = [(limit_min, limit_max) for _, _, limit_min, limit_max in fragmentationHeightRanges(entries)]

    assert ranges == [(99000.0, None), (89000.0, 99000.0), (89000.0, 99000.0), (None, 89000.0), (None, None)]



def testUnusedErosionChangeIsNotReached(tmp_path):
    """ Check that the density at the erosion change, which is fixed, does not replace the sampled density if
        the manual fit has no change.
    """

    no_change = dict(erosion_rho_change=225.0, erosion_sigma_change=3.8e-8, erosion_coeff_change=2.95e-7)

    for const in (manualFit(**no_change), manualFit(erosion_height_change=80000.0)):
        _, _, flags_dict, fixed_values, _ = loadManualFit(tmp_path, const)

        assert 'rho' in flags_dict
        assert 'erosion_rho_change' not in flags_dict
        assert fixed_values['erosion_height_change'] == 1



def testFitRelativeToTheGroundIsConverted(tmp_path):
    """ Check that the priors of a fit relative to the ground are inertial. """

    const = constantsRelativeToGround(manualFit(), 300.0)
    assert const.v_init == 67500.0

    _, bounds, flags_dict, fixed_values, _ = loadManualFit(tmp_path, const)

    assert np.isclose(dict(zip(flags_dict, bounds))['v_init'][1], 67800.0)
    assert np.isclose(fixed_values['zenith_angle'], 0.496)



def testFilesWhichAreNotAFitAreRefused(tmp_path):
    """ Check that a file without the values of a fit is not used with the default values. """

    for text in ('{"rho": 1000}', '[1, 2]', 'text'):
        (tmp_path/'wrong.json').write_text(text)
        with pytest.raises(FitPriorsError):
            writePriorsFromFit(str(tmp_path/'wrong.json'), str(tmp_path))

    with pytest.raises(FitPriorsError, match="not found"):
        writePriorsFromFit(str(tmp_path/'missing.json'), str(tmp_path))



def testMissingEntryValuesAreTakenFromTheMainFragment():
    """ Check that only the values which are not in the prior file are taken from the main fragment, and that
        the ones given as None are kept.
    """

    const = addFragToConst(manualFit(), {'height_M0': 100000.0, 'sigma_M0': None, 'erosion_coeff_M0': np.nan})
    entry = const.fragmentation_entries[0]

    assert entry.sigma is None
    assert entry.erosion_coeff == const.erosion_coeff
    assert entry.mass_index == const.erosion_mass_index



def testDynestyRunIsNotPlottedWithOtherPriors(tmp_path):
    """ Check that the priors of a dynesty run are saved, and that the run is skipped with other ones. """

    in_dir, out_dir = str(tmp_path/'in'), str(tmp_path/'out')
    os.makedirs(in_dir)
    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), in_dir)
    saveConstants(manualFit(), str(tmp_path), 'fit.json')

    # Stop the run after its priors were saved, and leave a file in place of the checkpoint
    with patch.object(DynestyMetSim.dynesty.pool, 'Pool', side_effect=RuntimeError("stopped")):
        DynestyMetSim.runFromManualFit(str(tmp_path/'fit.json'), in_dir, fit_params=['rho', 'sigma'], \
            output_dir=out_dir, only_plot=False, cores=1, sampler='dynesty')

    record_files = [os.path.join(folder, name) for folder, _, files in os.walk(str(tmp_path)) \
        for name in files if name.endswith('.dynesty.priors.json')]
    assert len(record_files) == 1
    open(record_files[0].replace('.priors.json', ''), 'w').close()

    for fit_params, n_plots in ((['m_init', 'rho'], 0), (['rho', 'sigma'], 1)):
        with patch.object(DynestyMetSim, 'restoreRunResults', return_value=None) as restore:
            DynestyMetSim.runFromManualFit(str(tmp_path/'fit.json'), in_dir, fit_params=fit_params, \
                output_dir=out_dir, only_plot=True, cores=1, sampler='dynesty')

        assert restore.call_count == n_plots



def testTrajectoryWithoutALightCurveIsSkipped(tmp_path):
    """ Check that an event without a light curve is skipped, and does not stop the script. """

    traj = loadPickle(EXAMPLE_DIR, EXAMPLE_PICKLE)
    for obs in traj.observations:
        obs.absolute_magnitudes = np.full(len(obs.model_ht), 9.0)
    savePickle(traj, str(tmp_path), EXAMPLE_PICKLE)

    with pytest.raises(NoLightCurveError):
        loadExample(folder=str(tmp_path))

    finder = DynestyMetSim.autoSetupDynestyFiles(str(tmp_path/EXAMPLE_PICKLE), use_all_cameras=True)
    assert not finder.base_names



def testRunFromManualFit(tmp_path):
    """ Check that the run gets the priors of the manual fit, that they are saved with it, and that the manual
        fit is only used for one event.
    """

    in_dir, out_dir = str(tmp_path/'in'), str(tmp_path/'out')
    os.makedirs(in_dir)
    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), in_dir)

    # Save a fit with a light curve that is much too bright
    saveConstants(manualFit(m_init=2.6e-3), str(tmp_path), 'fit.json')
    options = dict(output_dir=out_dir, only_plot=False, cores=1, sampler='dynesty')

    with patch.object(DynestyMetSim, 'dynestyMainRun') as main_run:
        DynestyMetSim.runFromManualFit(str(tmp_path/'fit.json'), in_dir, fit_params=['rho', 'EF0'], **options)

    flags_dict = main_run.call_args[0][3]
    assert {'rho', 'height_EF0', 'noise_lag'} <= set(flags_dict)
    assert 'm_init' not in flags_dict

    out_files = {name: os.path.join(folder, name) for folder, _, files in os.walk(out_dir) for name in files}
    assert {'fit.prior', 'fit.extraprior'} <= set(out_files)

    with open(out_files['log_20191023_091225.txt']) as f:
        assert "WARNING: The manual fit was not made to this light curve" in f.read()

    with patch.object(DynestyMetSim, 'dynestyMainRun', side_effect=AssertionError("started")):
        with pytest.raises(SystemExit):
            DynestyMetSim.runFromManualFit(str(tmp_path/'fit.json'), "{0:s},{0:s}".format(in_dir), **options)
