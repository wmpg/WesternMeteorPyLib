# WesternMeteorPyLib manuals

Task-oriented manuals for the larger tools in the library. Function-level documentation lives in the
docstrings; these pages cover how to actually run a tool end to end, what it reads, what it writes,
and what the options are for.

- [Solving a trajectory](Trajectory.md) — turning observations into a trajectory pickle, which is the
  input to most of the other tools.
- [Drag fit of the motion along a trajectory](DragFit.md) — the drag model of the motion along a solved
  trajectory, sampling it by height or time for dark flight, and what the ballistic coefficient says
  about ablation and fragmentation.
- [Alpha-beta fit of a fireball](AlphaBeta.md) — alpha, beta and the entry velocity fitted to the lag, their
  uncertainties on the meteorite survival diagram, and when beta only has an upper limit.
- [Correlating RMS data](Correlator.md) — finding and solving the trajectories in a whole RMS archive and
  keeping it up to date, the operation modes, the databases, and how to run it on a server.
- [Distributed processing of RMS data](CorrelatorDistributed.md) — spreading the work of the correlator
  over a parent and several child computers, and how to set them up.
- [Trajectories and orbits of objects bound to the Earth](GeocentricTrajectory.md) — re-entering satellites,
  debris and captured natural objects: a path propagated with gravity and drag fitted to the observations,
  the orbit around the Earth before the atmosphere, and its uncertainties.
- [REBOUND orbital integration](REBOUND.md) — integrating a meteoroid orbit backwards or forwards,
  close encounters and impacts, Monte Carlo clones, radiation forces, and chaos indicators.
- [The MetSim ablation model](MetSim.md) — what the erosion simulation computes, which drag coefficient to
  use for fireballs and faint meteors, gravity, stepping through time, erosion into grains, the fragmentation
  entries, checks against an exact solution, old fits run again, how to choose the time step, and simulating a
  fitted meteor on Mars or another planet and checking if a camera would detect it there.
- [Fitting a meteor by hand with the MetSim GUI](MetSimGUI.md) — the options, the formats of the light curve
  and USG/CNEOS input files, the saved files, and how to go on from a manual fit to the uncertainties.
- [DynestyMetSim](../Dynesty/README.md) — nested-sampling fits of the erosion ablation model to a
  meteor light curve and dynamics.
- [Orbit dissimilarity criteria](OrbitSimilarity.md) — measuring how similar two orbits are, which
  criterion to pick, and why their thresholds are not interchangeable.
- [Classifying a single orbit](OrbitClassification.md) — Tisserand, the cometary tests, the
  meteoroid orbital classes of Borovička et al. (2005), the Atira/Aten/Apollo/Amor/Arjuna classes,
  and the Tancredi scheme for asteroids in cometary orbits.
- [Associating meteors with showers](ShowerAssociation.md) — the GMN shower table, how a meteor gets its
  shower, and how to update the showers in existing summary files after a change of the table.
- [Entry speed at another planet](PlanetEncounter.md) — how fast a meteoroid on a known orbit would enter the
  atmosphere of Venus, the Earth or Mars. The meteor there is simulated with
  [PlanetMeteor](MetSim.md#simulating-a-meteor-on-another-planet).
- [Choosing a D-criterion threshold](DThresholds.md) — the other half of a stream search, and why
  the traditional threshold is too permissive to use.

Something missing? The tools are all runnable as modules, so `python -m wmpl.<Package>.<Module> --help`
is usually the fastest answer.
