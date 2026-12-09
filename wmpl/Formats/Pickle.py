""" Reruns the trajectory solution from a trajectory pickle file. """

from __future__ import print_function, division, absolute_import

import os
import sys

import numpy as np

from wmpl.Formats.EvUWO import writeEvFile
from wmpl.Formats.GenericFunctions import addSolverOptions
from wmpl.Utils.Math import findClosestPoints_vect
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import jd2Date
from wmpl.Trajectory.Trajectory import Trajectory, meteorRefraction
from wmpl.Trajectory.GuralTrajectory import GuralTrajectory


def dumpAsEvFiles(dir_path, file_name):
    """ Dump the given pickle file as UWO-style ev_* file. """

        # Load the pickles trajectory
    traj = loadPickle(dir_path, file_name)

    
    # Dump the results as a UWO-style ev file

    year, month, day, hour, minute, second, _ = jd2Date(traj.jdt_ref)

    for i, obs in enumerate(traj.observations):

        # Construct file name
        date_str = "{:4d}{:02d}{:02d}_{:02d}{:02d}{:02d}A_{:s}".format(year, month, day, hour, minute, second, \
            obs.station_id)

        ev_file_name = 'ev_' + date_str + '.txt'

        # Write the elevations which the solver turns into the corrected ones when it corrects them for the
        #   refraction of the meteor again, with the scale of the station's height as for every ev file and
        #   the distances to the trajectory
        elev_data = obs.elev_data
        if getattr(obs, 'meteor_refraction_applied', False):
            los_cpa, _, _ = findClosestPoints_vect(obs.stat_eci_los, obs.meas_eci_los, traj.state_vect_mini, \
                traj.radiant_eci_mini)
            dist = np.linalg.norm(los_cpa - obs.stat_eci_los, axis=1)
            for _ in range(5):
                elev_data = obs.elev_data - meteorRefraction(elev_data, dist, obs.ele)

        # Convert azimuth and altitude to theta/tphi
        theta_data = np.pi/2.0 - elev_data
        phi_data = (np.pi/2.0 - obs.azim_data)%(2*np.pi)

        # Write the ev_* file
        writeEvFile(dir_path, ev_file_name, traj.jdt_ref, str(i), obs.lat, obs.lon, obs.ele, 
            obs.time_data, theta_data, phi_data)




def solveTrajectoryPickle(dir_path, file_name, only_plot=False, solver='original', **kwargs):
    """ Rerun the trajectory solver on the given trajectory pickle file. """


    # Load the pickles trajectory
    traj_p = loadPickle(dir_path, file_name)

    # Run the PyLIG trajectory solver
    if solver == 'original':

        # Given the max time offset from the pickle file and input, use the larger one of the two
        max_toffset = traj_p.max_toffset
        if "max_toffset" in kwargs:

            if (kwargs["max_toffset"] is not None) and (traj_p.max_toffset is not None):

                max_toffset = max(traj_p.max_toffset, kwargs["max_toffset"])

            # Remove the max time offset from the list of keyword arguments
            kwargs.pop("max_toffset", None)


        # Preserve the trajectory ID
        if hasattr(traj_p, "traj_id"):
            traj_id = traj_p.traj_id
        else:
            traj_id = None


        # Reinitialize the trajectory solver
        meastype = 2
        traj = Trajectory(traj_p.jdt_ref, output_dir=dir_path, max_toffset=max_toffset, \
            meastype=meastype, traj_id=traj_id, **kwargs)


        # Fill the observations
        for obs in traj_p.observations:
            traj.infillWithObs(obs, meastype=meastype)


    elif solver == 'gural':

        # Init the Gural solver
        traj = GuralTrajectory(len(traj_p.observations), traj_p.jdt_ref, velmodel=3, \
            max_toffset=traj_p.max_toffset, meastype=2, output_dir=dir_path, verbose=True)


        # Fill the observations
        for obs in traj_p.observations:

            traj.infillTrajectory(obs.azim_data, obs.elev_data, obs.time_data, obs.lat, obs.lon, obs.ele)


    else:
        print('Unrecognized solver:', solver)



    if only_plot:

        # Set saving results
        traj_p.save_results = True

        # Override plotting options with given options
        traj_p.plot_all_spatial_residuals = kwargs["plot_all_spatial_residuals"]
        traj_p.plot_file_type = kwargs["plot_file_type"]

        # Show the plots
        traj_p.savePlots(dir_path, traj_p.file_name, show_plots=kwargs["show_plots"])


    # Recompute the trajectory
    else:
        
        # Run the trajectory solver
        traj = traj.run()


    return traj




if __name__ == "__main__":


    import argparse


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description=""" Re-run the Monte Carlo trajectory solver on a trajectory pickle file.""",
        formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('input_file', type=str, help='Path to the .pickle file.')

    # Add other solver options
    arg_parser = addSolverOptions(arg_parser)

    arg_parser.add_argument('-a', '--onlyplot', \
        help='Do not recompute the trajectory, just show and save the plots.', action="store_true")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ############################
    

    ### Parse command line arguments ###

    max_toffset = None
    if cml_args.maxtoffset:
        max_toffset = cml_args.maxtoffset[0]

    velpart = None
    if cml_args.velpart is not None:
        velpart = cml_args.velpart

    vinitht = None
    if cml_args.vinitht:
        vinitht = cml_args.vinitht[0]

    ### ###

        
    # Split the input directory and the file
    if os.path.isfile(cml_args.input_file):

        dir_path, file_name = os.path.split(cml_args.input_file)

    else:
        print('Input file: {:s}'.format(cml_args.input_file))
        print('The given input file does not exits!')
        sys.exit()

    # Run the solver
    solveTrajectoryPickle(dir_path, file_name, only_plot=cml_args.onlyplot, solver=cml_args.solver, \
        max_toffset=max_toffset, monte_carlo=(not cml_args.disablemc), mc_runs=cml_args.mcruns, \
        geometric_uncert=cml_args.uncertgeom, gravity_correction=(not cml_args.disablegravity), \
        air_rotation=(not cml_args.disableairrot), \
        drag_fit_timing=(not cml_args.disabledragfit), \
        pre_atm_correction=(not cml_args.disablepreatm), \
        los_fit=cml_args.losfit, \
        plot_all_spatial_residuals=cml_args.plotallspatial, plot_file_type=cml_args.imgformat, \
        show_plots=(not cml_args.hideplots), v_init_part=velpart, v_init_ht=vinitht, \
        show_jacchia=cml_args.jacchia, \
        estimate_timing_vel=(False if cml_args.notimefit is None else cml_args.notimefit), \
        fixed_times=cml_args.fixedtimes, mc_noise_std=cml_args.mcstd)