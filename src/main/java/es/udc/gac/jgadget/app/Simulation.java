// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (init.c: init, check_omega; begrun.c; read_ic.c: read_file; run.c: run; accel.c: compute_accelerations; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.pm.LongRange;
import es.udc.gac.jgadget.integrate.OutputSchedule;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.integrate.TimeStepper;
import es.udc.gac.jgadget.io.IcInfo;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.StopControl;
import es.udc.gac.jgadget.sph.Density;
import es.udc.gac.jgadget.sph.GasDrift;
import es.udc.gac.jgadget.sph.GasInitializer;
import es.udc.gac.jgadget.sph.HydroFactors;
import es.udc.gac.jgadget.sph.HydroForce;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.timing.CpuTimers.Category;
import es.udc.gac.jgadget.units.PhysicalConstants;
import es.udc.gac.jgadget.units.Units;
import java.io.DataOutput;
import java.io.IOException;
import java.io.PrintStream;
import java.util.List;
import java.util.function.Consumer;

/**
 * A simulation started from initial conditions or from a snapshot ({@code init()} of {@code init.c}, the rest of
 * {@code begrun.c}) or from the state of an earlier run, and its main loop ({@code run()} of {@code run.c}).
 *
 * <p>Start from a snapshot ({@code RestartFlag 2}): if {@link LoadedIcs#fromSnapshot()}, {@link #create} begins a new
 * run at the time of the snapshot, with a new timeline. Its {@code TimeBegin} must already be that time: the caller
 * passes the parameters given by {@link #startingAt}, and any other time is refused.
 *
 * <p>Restarts: {@link #writeState} writes the state of this rank, {@link SimulationState#read} reads it back, and
 * {@link #resume} continues the run, as C does with {@code restart.c} and {@code begrun.c}. What C does not save is
 * initialized anew ({@code dt_displacement}, the next output time), so a resumed run may differ from an uninterrupted
 * one where C's does. The main loop asks for the restart files through {@link SimulationListener#restartDue}, when the
 * {@link StopControl} of {@link #run(SimulationListener, StopControl)} says so and at the end.
 *
 * <p>Periodic boundaries: {@code PERIODIC} is accepted with {@code PMGRID} and a domain decomposition (which
 * wraps the particles into the box). A full {@link #run} also needs gas; {@link #computeStep0Forces} does not.
 *
 * <p>TreePM: with {@code PMGRID} {@link #create} sets up the long-range
 * force ({@link LongRange}: {@code long_range_init} and, after the start-up, {@code long_range_init_regionsize})
 * and the gravity uses it ({@link GravitySolver#setLongRange}), and builds the long-range time step
 * ({@link PmSteps}, {@link #pmSteps()}) that it wires into the synchronization point, the gravity solver (the PM
 * force and the forced decomposition only at the PM steps), the time stepper (the long-range kick and the PM terms
 * of the step criterion), the statistics and the snapshot output. {@link #run} then integrates a TreePM run as C
 * does. With gas, the long-range force also enters the predicted velocities ({@link GasDrift#enablePm} and the time
 * stepper); a full {@link #run} with gas and {@code PMGRID} is accepted only with {@code PERIODIC}, while
 * {@link #computeStep0Forces} (for {@code --dump-step0}) accepts any combination.
 *
 * <p>Gas: the gas particles go through the start-up initialization, the domain
 * decomposition and the gravity like any other particle; after the start-up decomposition {@link #create} runs the
 * gas start-up of {@code init()} ({@link GasInitializer}: gas-only tree, first guess of the smoothing lengths
 * except from a snapshot, density, u to A). In the main loop, every drift also drifts the gas
 * ({@link GasDrift} in the {@link SyncPoint}), and every force computation adds the density on the gravity tree,
 * {@code force_update_hmax} and the hydro force (accel.c:60-88) to the gravity.
 *
 * <p>This class only orchestrates: the forces are computed by {@link GravitySolver}, the kicks and
 * time steps by {@link TimeStepper}, the drift and the output times by {@link SyncPoint} and
 * {@link OutputSchedule}, the statistics by {@link Statistics}. Everything that is written (logs,
 * snapshots, dumps) is done by the {@link SimulationListener}.
 *
 * <p>As in C, {@link #create} does not compute any force: the first force computation and the
 * first time steps (the opening half kick) are those of the first loop iteration, at
 * {@code Ti_Current = 0}.
 *
 * <p>Parallel runs: {@link #create(Communicator, Parameters, BuildOptions, LoadedIcs, CpuTimers)}
 * and {@link #run} are collective over the communicator. Each rank holds its own particles; the
 * domain is decomposed at start-up (the decomposition of {@code init()}, init.c:135-137) and
 * whenever {@code domain_Decomposition} decides to, so the particles move between ranks and are
 * reordered. The single-process {@link #create(Parameters, BuildOptions, LoadedIcs, CpuTimers)}
 * keeps the particles in place and never decomposes (see {@link GravitySolver}).
 *
 * <p>The potential of {@code COMPUTE_POTENTIAL_ENERGY} is computed and consumed in the same step
 * (the statistics right after the forces); it belongs to the particle order of that step and is
 * invalid after the next decomposition.
 */
public final class Simulation {

    private final Communicator comm;
    /** The domain decomposition of a parallel run, {@code null} with the single-process {@code create}. */
    private final DomainDecomposition domain;
    private final Particles particles;
    private final Timeline timeline;
    private final DriftKickTables tables;
    private final GravitySolver gravity;
    private final TimeStepper timeStepper;
    private final OutputSchedule schedule;
    private final SyncPoint syncPoint;
    private final double timeMax;
    private final double timeBetStatistics;
    private final CpuTimers timers;
    /** Whether the loop times the decomposition check as DOMAIN (the decomposition times itself). */
    private final boolean timeDomainCheck;
    /** {@code P[i].Potential}, only with {@code COMPUTE_POTENTIAL_ENERGY}; otherwise {@code null}. */
    private final double[] potential;
    /** Whether there are gas particles on any rank ({@code All.TotN_gas > 0}): the same on every rank. */
    private final boolean hasGas;
    /** The density of the gas part of {@code compute_accelerations}; {@code null} without gas. */
    private final Density density;
    /** The hydro force of the gas part of {@code compute_accelerations}; {@code null} without gas. */
    private final HydroForce hydroForce;
    /** The background cosmology of a comoving run ({@code HydroFactors.at}), {@code null} if not comoving. */
    private final Cosmology cosmology;
    /** {@code All.ComovingIntegrationOn}. */
    private final boolean comoving;
    /** The long-range time step of a TreePM run ({@code PMGRID}); {@code null} without PM. */
    private final PmSteps pmSteps;
    /** What the outputs need of the initial conditions. */
    private final IcInfo icInfo;
    /** The parameters of the run, saved in the restart files. */
    private final Parameters params;

    /** {@code All.TimeLastStatistics}. */
    private double timeLastStatistics;
    /** {@code All.NumCurrentTiStep}. */
    private int step;
    /** {@code All.SnapshotFileCount}. */
    private int snapshotFileCount;
    private boolean started;
    /** Development aid, see {@link #setMaxSteps}: the last step to run, or -1 for no limit. */
    private int maxStep = -1;
    /** Seconds spent in snapshot hooks during the current drift, excluded from PREDICT. */
    private double snapshotSecondsInDrift;

    /** The listener of the current {@link #run}, read by {@link #outputHook}. */
    private SimulationListener listener = SimulationListener.NONE;
    /** Created once, so that the loop does not allocate a lambda per step. */
    private final SyncPoint.OutputHook outputHook = this::output;

    private Simulation(Communicator comm, DomainDecomposition domain, Particles particles, Timeline timeline, DriftKickTables tables,
            GravitySolver gravity, TimeStepper timeStepper, OutputSchedule schedule, double timeMax,
            double timeBetStatistics, CpuTimers timers, boolean timeDomainCheck, boolean computePotentialEnergy,
            Density density, HydroForce hydroForce, GasDrift gasDrift, Cosmology cosmology, boolean comoving,
            PmSteps pmSteps, IcInfo icInfo, Parameters params) {
        this.comm = comm;
        this.domain = domain;
        this.particles = particles;
        this.timeline = timeline;
        this.tables = tables;
        this.gravity = gravity;
        this.timeStepper = timeStepper;
        this.schedule = schedule;
        this.timeMax = timeMax;
        this.timeBetStatistics = timeBetStatistics;
        this.timers = timers;
        this.timeDomainCheck = timeDomainCheck;
        this.potential = computePotentialEnergy ? new double[particles.capacity()] : null;
        this.density = density;
        this.hydroForce = hydroForce;
        this.cosmology = cosmology;
        this.comoving = comoving;
        this.pmSteps = pmSteps;
        this.icInfo = icInfo;
        this.params = params;
        this.hasGas = density != null;
        this.syncPoint = new SyncPoint(comm, timeline, tables, particles, schedule);
        syncPoint.setDriftListener(gravity::prepareForDrift);
        if (pmSteps != null) {
            // run.c:176-180: the long-range step ends a synchronization point
            syncPoint.setPmSteps(pmSteps);
        }
        if (gasDrift != null) {
            // the gas part of move_particles, only with gas: a gas-free run drifts without this hook
            syncPoint.setGasDrift(gasDrift);
        }
        timeStepper.setNodeKicker(gravity::kickNodes);
        this.timeLastStatistics = timeline.timeBegin() - timeBetStatistics;
    }

    /**
     * Initializes the simulation from the loaded initial conditions or snapshot ({@code init()}, with
     * {@code RestartFlag} 0 or 2). The particles of {@code ics} are modified in place: in comoving integrations the
     * velocities become {@code vel * sqrt(a) * a}, the internal velocity variable; the
     * accelerations, {@code oldAcc} and the step limits are set to 0 and {@code gravCost} to 1;
     * the gas fields are initialized as in init.c:112-127 ({@link #initParticles}) and then by the gas start-up
     * of init.c:139-154 ({@link #initGas}: density and smoothing lengths, {@code entropy} converted to A).
     *
     * <p>From a snapshot ({@link LoadedIcs#fromSnapshot()}) the smoothing lengths read are the first guess of the
     * density iteration, the snapshots are numbered from {@link #firstSnapshotNumber} of {@code InitCondFile} on, and an
     * output time at tick 0 is skipped ({@link SyncPoint#skipOutputAtStart}). {@code params} must come from
     * {@link #startingAt}: this method does not take the time of the snapshot itself.
     *
     * @throws IllegalArgumentException if {@code ics} come from a snapshot whose time is not the {@code TimeBegin} of
     *     {@code params}, or if there are no particles; on every rank alike
     * @throws ParameterException if {@code PERIODIC} and {@code PeriodicBoundariesOn} disagree
     *     ({@link BuildOptions#checkConsistency}), if the build options ask for something that is not ported
     *     ({@code PERIODIC} with this single-process {@code create}, which never wraps the particles into the box, or
     *     without {@code PMGRID}; {@code COMPUTE_POTENTIAL_ENERGY} with {@code PMGRID}; {@code PERIODIC} without gas
     *     and a non-periodic {@code PMGRID} with gas are accepted here, for {@link #computeStep0Forces}, and refused
     *     by {@link #run}), if the mass in the box does not match {@code Omega0} (comoving and periodic only; C:
     *     {@code check_omega}, {@code endrun(1)}), or if the output list can't be read or
     *     {@code TimeBetSnapshot} is invalid
     * @throws IOException if the output list can't be read
     */
    public static Simulation create(Parameters params, BuildOptions options, LoadedIcs ics)
            throws ParameterException, IOException {
        return create(params, options, ics, new CpuTimers());
    }

    /**
     * Same as {@link #create(Parameters, BuildOptions, LoadedIcs)}, accumulating the run times
     * in {@code timers}. The start-up time (reading the initial conditions and this method) is
     * not measured here: as in {@code main.c}, the caller adds it to {@link Category#TOTAL}.
     */
    public static Simulation create(Parameters params, BuildOptions options, LoadedIcs ics, CpuTimers timers)
            throws ParameterException, IOException {
        return create(new SerialCommunicator(), null, params, options, ics, timers);
    }

    /**
     * Initializes a parallel simulation ({@code init()}, with {@code RestartFlag} 0 or 2) over the ranks of
     * {@code c}. Collective. As {@link #create(Parameters, BuildOptions, LoadedIcs, CpuTimers)},
     * plus the domain decomposition: it is created here and the start-up decomposition of
     * {@code init()} is done (init.c:135-137), so on return the particles of {@code ics} have been
     * exchanged between the ranks and put in Peano-Hilbert order. The decomposition and the
     * reordering are timed in {@code timers} (DOMAIN, PEANO).
     *
     * @param ics this rank's part of the initial conditions, with the global totals
     * @throws ParameterException as the single-process version, on every rank alike (the checks use
     *     global quantities)
     */
    public static Simulation create(Communicator c, Parameters params, BuildOptions options, LoadedIcs ics,
            CpuTimers timers) throws ParameterException, IOException {
        return create(c, params, options, ics, timers, null);
    }

    /**
     * Same as {@link #create(Communicator, Parameters, BuildOptions, LoadedIcs, CpuTimers)}, printing to
     * {@code log} on rank 0 what C prints to stdout, in C's order: the statistics of the start-up decomposition,
     * then the {@code ngb iteration} lines of the start-up density, then, with {@code PMGRID}, the region of the PM
     * mesh ({@code pm_init_regionsize}, called by {@code long_range_init_regionsize} after {@code init()}). The
     * density of every later step (with gas) prints its {@code ngb iteration} lines to the same {@code log}.
     *
     * @param log may be null; only rank 0's is used
     */
    public static Simulation create(Communicator c, Parameters params, BuildOptions options, LoadedIcs ics,
            CpuTimers timers, PrintStream log) throws ParameterException, IOException {
        return create(c, new DomainDecomposition(c, params, ics.totNumPart(), ics.totNumGas(), timers), params,
                options, ics, timers, log);
    }

    private static Simulation create(Communicator c, DomainDecomposition domain, Parameters params,
            BuildOptions options, LoadedIcs ics, CpuTimers timers) throws ParameterException, IOException {
        return create(c, domain, params, options, ics, timers, null);
    }

    private static Simulation create(Communicator c, DomainDecomposition domain, Parameters params,
            BuildOptions options, LoadedIcs ics, CpuTimers timers, PrintStream log)
            throws ParameterException, IOException {
        double timeBeginGiven = params.getDouble(Param.TimeBegin);
        if (ics.fromSnapshot() && ics.header().time != timeBeginGiven) {
            throw new IllegalArgumentException("the snapshot is of time " + ics.header().time + " and TimeBegin is "
                    + timeBeginGiven + ": the parameters must come from Simulation.startingAt");
        }
        // without a domain decomposition nothing wraps the particles into the box: refused whether the option or the
        // parameter asks for it
        if (domain == null && (options.periodic() || params.getInt(Param.PeriodicBoundariesOn) == 1)) {
            throw new ParameterException(PERIODIC_NOT_SUPPORTED);
        }
        checkOptions(params, options);
        Particles p = ics.particles();
        // the counts of the particle stores summed over the ranks, so that every rank takes the same branch
        long[] counts = new long[2];
        c.allreduce(new long[] {p.count(), p.gasCount()}, counts, 2, ReduceOp.SUM);
        if (counts[0] == 0) {
            throw new IllegalArgumentException("the initial conditions contain no particles");
        }
        Units units = Units.from(params);
        Timeline timeline = timeline(params);
        boolean comoving = timeline.comoving();
        double timeBegin = timeline.timeBegin();

        Softening softening = Softening.create(params);
        softening.update(timeBegin, comoving);

        if (comoving && params.getInt(Param.PeriodicBoundariesOn) == 1) {
            checkOmega(c, params, units, p);
        }

        initParticles(ics, params);

        GravitySolver gravity = gravitySolver(c, domain, params, options, units, softening, p, comoving,
                domain == null ? p.count() : ics.totNumPart(), timers);
        if (domain != null) {
            gravity.initialDecomposition();
            // C's order: the statistics of the start-up decomposition before the ngb iteration lines of initGas
            if (log != null && c.rank() == 0) {
                log.print(domain.statsMessage());
                log.flush();
            }
        }
        initGas(c, domain, params, units, softening, ics, timers, log);
        // long_range_init_regionsize (begrun.c, after init(): the start-up decomposition and the gas start-up)
        Consumer<LongRange> placeRegion = lr -> {
            String region = lr.initRegion().describe();
            if (log != null && c.rank() == 0) {
                log.print(region);
                log.flush();
            }
        };
        Simulation sim = wire(c, domain, params, options, units, softening, timeline, p, IcInfo.of(ics),
                counts[1] > 0, gravity, placeRegion, timers, log);
        if (ics.fromSnapshot()) {
            sim.snapshotFileCount = firstSnapshotNumber(params.getString(Param.InitCondFile));
            sim.syncPoint.skipOutputAtStart();
        }
        return sim;
    }

    /**
     * The parameters of a run that starts from {@code ics}: from a snapshot, {@code params} with {@code TimeBegin}
     * replaced by the time of its header (read_ic.c:349-350: {@code All.TimeBegin = header.time}); from initial
     * conditions, {@code params} itself, and the header time is not looked at.
     *
     * <p>C checks nothing and has no usable timeline with some times, which are refused here. At {@code TimeMax}
     * {@code Timebase_interval} is 0 and C stops with {@code endrun(818)} at the first time step; after it the interval
     * is negative; in a comoving run a time {@code <= 0} has no logarithm.
     *
     * @throws ParameterException if the time of the snapshot is not finite, is not before {@code TimeMax} or, in a
     *     comoving run, is not positive; on every rank alike, since all have the same header
     */
    static Parameters startingAt(Parameters params, LoadedIcs ics) throws ParameterException {
        if (!ics.fromSnapshot()) {
            return params;
        }
        double time = ics.header().time;
        double timeMax = params.getDouble(Param.TimeMax);
        boolean comoving = params.getInt(Param.ComovingIntegrationOn) != 0;
        if (!Double.isFinite(time) || time >= timeMax || (comoving && time <= 0)) {
            throw new ParameterException("can't start from a snapshot at time " + time + " with TimeMax = " + timeMax
                    + ": the time must be finite" + (comoving ? ", positive" : "") + " and smaller than TimeMax");
        }
        return params.withOverride(Param.TimeBegin, Double.toString(time));
    }

    /**
     * The number of the first snapshot written by a run that starts from the snapshot {@code initCondFile}
     * (init.c:64-65): {@code atoi} of the last three characters, plus 1. As in C, {@code snapshot_1000} gives 1 and a
     * name that does not end in a number gives 1 too. C reads before the start of a name shorter than three
     * characters; here the whole name is used.
     */
    static int firstSnapshotNumber(String initCondFile) {
        String tail = initCondFile.substring(Math.max(0, initCondFile.length() - 3));
        return Parameters.atoi(tail.stripLeading()) + 1;
    }

    /**
     * The checks of the build options shared by {@link #create} and {@link #resume}. The option selects the PM, the
     * parameter the wrapping, the walk and the SPH: they must agree.
     */
    private static void checkOptions(Parameters params, BuildOptions options) throws ParameterException {
        options.checkConsistency(params);
        if (options.periodic() && options.pmGrid() == 0) {
            throw new ParameterException(PERIODIC_WITHOUT_PMGRID);
        }
        if (options.pmGrid() > 0 && options.computePotentialEnergy()) {
            throw new ParameterException(PM_POTENTIAL_NOT_SUPPORTED);
        }
    }

    /**
     * Writes the state of this rank, enough for {@link #resume} to continue as C does after {@code restart(0)}. Local:
     * it may be called while other ranks wait for their turn to write. It changes nothing in the run.
     *
     * <p>To be called from {@link SimulationListener#restartDue}: after the kick of a step and the increment of
     * {@link #step()}, or after the loop but before the final snapshot. The number saved is then that of the final
     * snapshot, which the resumed run writes again if {@code TimeMax} has been increased, as in C; after a complete
     * {@link #run} it would be the next number. A run stopped by {@link #setMaxSteps} can also be saved afterwards.
     *
     * <p>As in C, the {@link Category#TOTAL} time saved inside the loop does not include the step just done.
     *
     * @throws IllegalStateException if no step has been done, or with the single-process {@code create}, which has no
     *     domain decomposition
     */
    public void writeState(DataOutput out) throws IOException {
        if (domain == null || step == 0) {
            throw new IllegalStateException("only a run with a domain decomposition can be saved, after a step");
        }
        params.writeState(out);
        icInfo.writeState(out);
        timeline.writeState(out);
        syncPoint.writeState(out);
        out.writeInt(step);
        out.writeInt(snapshotFileCount);
        out.writeDouble(timeLastStatistics);
        timers.writeState(out);
        if (pmSteps != null) {
            pmSteps.writeState(out);
            if (!gravity.longRange().periodic()) {
                gravity.longRange().region().writeState(out);
            }
        }
        particles.writeState(out);
        domain.writeState(out);
        gravity.writeState(out);
    }

    /**
     * Continues a saved run ({@code begrun()} with {@code RestartFlag == 1}): {@link #run} then goes on with the step
     * after the last one done. No initial conditions are read, nothing is decomposed and the tree is not rebuilt. As in
     * C, the PM region is the saved one, the next output is the first one from {@code Ti_Current} on, and
     * {@code dt_displacement} is computed again. If the {@code TimeMax} of the parameters is larger than the saved one,
     * the integer timeline is readjusted first ({@code readjust_timebase}). Collective, so it can't be called while the
     * ranks read their files.
     *
     * @param s       this rank's state, read in this run with {@code options}; it can't be used again
     * @param timers  set to the saved times
     * @param log     as in {@link #create(Communicator, Parameters, BuildOptions, LoadedIcs, CpuTimers, PrintStream)};
     *     this method prints only C's message that {@code TimeMax} has changed
     * @throws ParameterException if {@code TimeMax} is smaller than the saved one, or as {@code create} for the options
     *     and the output times; on every rank alike
     * @throws IOException on every rank, if the files of the ranks are not of the same moment of the same run, or if
     *     the output list can't be read
     * @throws IllegalArgumentException on every rank, if {@code PartAllocFactor} is too small for any decomposition
     *     ({@link DomainDecomposition#DomainDecomposition(Communicator, Parameters, long, long, CpuTimers)})
     */
    public static Simulation resume(Communicator c, SimulationState s, BuildOptions options, CpuTimers timers,
            PrintStream log) throws ParameterException, IOException {
        s.checkSameTimes(c);
        Parameters params = s.params;
        checkOptions(params, options);
        if (params.getDouble(Param.TimeMax) != s.timeline.timeMax()) {
            if (log != null && c.rank() == 0) {
                log.print("\nAll.TimeMax has been changed in the parameterfile\nNeed to adjust integer timeline\n\n\n");
                log.flush();
            }
            s.readjustTimebase();
        }
        timers.restore(s.cpuSeconds);
        IcInfo icInfo = s.icInfo;
        Units units = Units.from(params);
        DomainDecomposition domain = new DomainDecomposition(c, params, icInfo.totNumPart(), icInfo.totNumGas(),
                timers);
        domain.restore(s.domain);
        GravitySolver gravity = gravitySolver(c, domain, params, options, units, s.softening, s.particles,
                s.timeline.comoving(), icInfo.totNumPart(), timers);
        // long_range_init_regionsize: with RestartFlag 1 the region is not placed on the particles
        Simulation sim = wire(c, domain, params, options, units, s.softening, s.timeline, s.particles, icInfo,
                icInfo.totNumGas() > 0, gravity, lr -> lr.restoreRegion(s.pmRegion), timers, log);
        gravity.restore(s.gravity);
        if (sim.pmSteps != null) {
            sim.pmSteps.restore(s.pmSteps);
        }
        sim.syncPoint.restore(s.syncPoint);
        sim.step = s.step;
        sim.snapshotFileCount = s.snapshotFileCount;
        sim.timeLastStatistics = s.timeLastStatistics;
        return sim;
    }

    /** The gravity solver of a run, as {@link #wire} expects it: without the long-range force and without a tree. */
    private static GravitySolver gravitySolver(Communicator c, DomainDecomposition domain, Parameters params,
            BuildOptions options, Units units, Softening softening, Particles p, boolean comoving, long totNumPart,
            CpuTimers timers) {
        GravitySolver gravity = new GravitySolver(c, domain, params, units, softening, p, comoving, totNumPart,
                timers);
        gravity.setUnequalSoftenings(options.unequalSoftenings());
        return gravity;
    }

    /**
     * Builds everything of a run that does not depend on where its particles come from, and connects it: the
     * drift/kick tables, the long-range force and its time step, the density and the hydro force, the time stepper,
     * the output times and the synchronization point. It reads no initial conditions and changes no particle. The
     * integration state is that of {@code Ti_Current = 0}: a caller that resumes a run sets the saved one afterwards,
     * the tree of {@code gravity} included.
     *
     * <p>Collective (the long-range force sets up its mesh over all the ranks), so it can't be called while the ranks
     * read their restart files in turns.
     *
     * <p>It does not check the build options: {@link #create} and {@link #resume} do it first ({@link #checkOptions}).
     * Whether the run is comoving is taken from {@code timeline} alone.
     *
     * @param domain      the domain decomposition, {@code null} with the single-process {@code create}
     * @param softening   the softening table, already updated to the current time
     * @param timeline    the timeline of the run; never derived here from {@code params}
     * @param p           this rank's particles
     * @param hasGas      whether there are gas particles on any rank: the same on every rank
     * @param gravity     from {@link #gravitySolver}, over the same objects; it must not have built its tree yet
     * @param placeRegion gives the mesh of a non-periodic {@code PMGRID} run its region; not called in other runs
     * @param log         receives on rank 0 what C prints to stdout from now on; may be null
     */
    private static Simulation wire(Communicator c, DomainDecomposition domain, Parameters params,
            BuildOptions options, Units units, Softening softening, Timeline timeline, Particles p, IcInfo icInfo,
            boolean hasGas, GravitySolver gravity, Consumer<LongRange> placeRegion, CpuTimers timers,
            PrintStream log) throws ParameterException, IOException {
        boolean comoving = timeline.comoving();
        Cosmology cosmology = cosmology(comoving, params, units);
        DriftKickTables tables = driftKickTables(cosmology, timeline);
        LongRange longRange = null;
        PmSteps pmSteps = null;
        if (options.pmGrid() > 0) {
            // long_range_init (begrun.c, before init(): only the solver setup, so its place does not matter)
            if (options.periodic()) {
                // the mesh is the box: no region to place or to print
                longRange = LongRange.periodic(c, p, options.pmGrid(), params.periodicBox(), units.g());
            } else {
                longRange = new LongRange(c, p, options.pmGrid(), options.enlargeRegion(), units.g(), units.hubble(),
                        params.getDouble(Param.Omega0), params.getDouble(Param.OmegaLambda), comoving);
                placeRegion.accept(longRange);
                if (log != null && c.rank() == 0) {
                    // long_range_force calls pm_init_regionsize again when a particle lies outside the mesh
                    longRange.setRegionListener(text -> {
                        log.print(text);
                        log.flush();
                    });
                }
            }
            gravity.setLongRange(longRange);
            // init.c:100: PM_Ti_begstep = PM_Ti_endstep = 0; one object shared by every user of the PM step
            pmSteps = new PmSteps(timeline, tables);
            gravity.setPmSteps(pmSteps);
        }
        // the density and the hydro force of compute_accelerations (accel.c:60-88), only with gas: a gas-free run
        // allocates nothing new. MinGasHsml is read at every use: gravity_tree refreshes the comoving softenings, so
        // the density sees the value of this step and the drift the one of the last gravity_tree
        Density density = hasGas
                ? new Density(c, params, p, () -> softening.minGasHsml(params), timers, c.rank() == 0 ? log : null)
                : null;
        HydroForce hydroForce = hasGas ? new HydroForce(c, params, p, timers) : null;
        GasDrift gasDrift = hasGas ? new GasDrift(p, timeline, tables, () -> softening.minGasHsml(params)) : null;
        if (gasDrift != null && pmSteps != null) {
            gasDrift.enablePm();
        }
        TimeStepper timeStepper = new TimeStepper(c, params, timeline, softening, cosmology, tables, p);
        if (pmSteps != null) {
            // the split scale is read at every use: it may change at a mesh refresh
            final LongRange lr = longRange;
            timeStepper.setPm(pmSteps, lr::asmth, gravity::forceDomainDecomposition);
        }
        OutputSchedule schedule = OutputSchedule.create(params, timeline);
        return new Simulation(c, domain, p, timeline, tables, gravity, timeStepper, schedule, timeline.timeMax(),
                params.getDouble(Param.TimeBetStatistics), timers, domain == null,
                options.computePotentialEnergy(), density, hydroForce, gasDrift, cosmology, comoving, pmSteps,
                icInfo, params);
    }

    /** The long-range time step of a TreePM run ({@code PMGRID}), or {@code null} without PM. */
    public PmSteps pmSteps() {
        return pmSteps;
    }

    /**
     * Development aid: the main loop of {@link #run} ends after step {@code n} (steps are numbered from 0, as
     * {@link SimulationListener#stepBegin}; the stop is checked after that step's kick, so its dump and statistics are
     * done) and {@link #run} then writes no final snapshot. A limit beyond the natural end of the run changes
     * nothing. It exists so that a comparison with Gadget-2 does not need the whole run.
     *
     * @throws IllegalArgumentException if {@code n} is negative
     * @throws IllegalStateException if the run has started
     */
    public void setMaxSteps(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("the last step must not be negative: " + n);
        }
        if (started) {
            throw new IllegalStateException("the simulation has already been run");
        }
        this.maxStep = n;
    }

    /** Whether there are gas particles on any rank ({@code All.TotN_gas > 0}): the same on every rank. */
    public boolean hasGas() {
        return hasGas;
    }

    /** The integer timeline from {@code TimeBegin} to {@code TimeMax}. */
    static Timeline timeline(Parameters params) {
        return Timeline.create(params.getInt(Param.ComovingIntegrationOn) != 0, params.getDouble(Param.TimeBegin),
                params.getDouble(Param.TimeMax));
    }

    /** The background cosmology of a comoving run, or {@code null} if not comoving. */
    static Cosmology cosmology(boolean comoving, Parameters params, Units units) {
        if (!comoving) {
            return null;
        }
        return new Cosmology(params.getDouble(Param.Omega0), params.getDouble(Param.OmegaLambda), units.hubble());
    }

    /** The drift/kick factor tables of a comoving run, or {@code null} if {@code cosmology} is null. */
    static DriftKickTables driftKickTables(Cosmology cosmology, Timeline timeline) {
        return cosmology == null ? null : DriftKickTables.create(cosmology, timeline, PhysicalConstants.GAMMA);
    }

    /**
     * The start-up initialization loops of {@code init()}, plus the comoving velocity variable: in comoving
     * runs the velocities become {@code vel * sqrt(a) * a} with {@code a = TimeBegin}. Then, for the gas
     * (init.c:112-127): {@code VelPred = Vel} (the converted velocity, as in C), {@code HydroAccel = 0},
     * {@code DtEntropy = 0}, and, from initial conditions only ({@code RestartFlag == 0}), {@code Hsml = 0}
     * and {@code Density = -1}; from a snapshot both keep the values read. The entropy field still holds the
     * internal energy read from the file (unless the file holds the entropy): {@link #initGas},
     * after the start-up decomposition, converts it to the entropic function A, so after {@link #create}
     * {@code entropy} holds A. Shared by the run and by {@code --write-initial-snapshot}.
     */
    static void initParticles(LoadedIcs ics, Parameters params) {
        Particles p = ics.particles();
        boolean comoving = params.getInt(Param.ComovingIntegrationOn) != 0;
        double timeBegin = params.getDouble(Param.TimeBegin);
        double velocityFactor = comoving ? Math.sqrt(timeBegin) * timeBegin : 1;
        final int n = p.count();
        final double[] vel = p.vel();
        final double[] acc = p.gravAccel();
        if (comoving) {
            for (int k = 0; k < 3 * n; k++) {
                vel[k] *= velocityFactor;
            }
        }
        for (int k = 0; k < 3 * n; k++) {
            acc[k] = 0;
        }
        for (int i = 0; i < n; i++) {
            p.tiEndStep()[i] = 0;
            p.tiBegStep()[i] = 0;
            p.oldAcc()[i] = 0;
            p.gravCost()[i] = 1;
        }
        final int nGas = p.gasCount();
        final double[] velPred = p.velPred();
        final double[] hydroAccel = p.hydroAccel();
        for (int k = 0; k < 3 * nGas; k++) {
            velPred[k] = vel[k];
            hydroAccel[k] = 0;
        }
        for (int i = 0; i < nGas; i++) {
            p.dtEntropy()[i] = 0;
            if (!ics.fromSnapshot()) {
                p.hsml()[i] = 0;
                p.density()[i] = -1;
            }
        }
    }

    /**
     * The gas start-up of {@code init()} after the start-up decomposition (init.c:139-154, {@link GasInitializer}):
     * gas-only tree, first guess of the smoothing lengths (not from a snapshot, which has them), density, and u to A
     * unless the file header says the file holds the entropy. Collective; only one global count if there is no gas.
     * Shared by {@link #create} and by {@code --write-initial-snapshot}, so that both produce the same initial state.
     *
     * @param domain    the decomposition, already done; {@code null} with the single-process {@code create}
     * @param softening the softening table, updated to {@code TimeBegin}
     * @param log       receives the {@code ngb iteration} lines on rank 0; may be null
     */
    static void initGas(Communicator c, DomainDecomposition domain, Parameters params, Units units,
            Softening softening, LoadedIcs ics, CpuTimers timers, PrintStream log) {
        GasInitializer.run(c, domain, params, units, softening, ics.particles(),
                params.getInt(Param.ComovingIntegrationOn) != 0, params.getDouble(Param.TimeBegin),
                ics.header().flagEntropyInsteadU != 0, ics.fromSnapshot(), timers, log);
    }

    /**
     * {@code check_omega}: the mass in the box must account for {@code Omega0} within 1e-3. The mass
     * is summed over the ranks ({@code MPI_Allreduce}), so every rank decides alike. Only for comoving periodic runs
     * (init.c:70-72). Shared by {@link #create} and by {@code --write-initial-snapshot}.
     */
    static void checkOmega(Communicator c, Parameters params, Units units, Particles p)
            throws ParameterException {
        double[] local = {0};
        for (int i = 0; i < p.count(); i++) {
            local[0] += p.mass()[i];
        }
        double[] global = new double[1];
        c.allreduce(local, global, 1, ReduceOp.SUM);
        double mass = global[0];
        double box = params.getDouble(Param.BoxSize);
        double hubble = units.hubble();
        double omega = mass / (box * box * box) / (3 * hubble * hubble / (8 * Math.PI * units.g()));
        double omega0 = params.getDouble(Param.Omega0);
        if (Math.abs(omega - omega0) > 1.0e-3) {
            throw new ParameterException("I've found something odd!\nThe mass content accounts only for Omega="
                    + Parameters.formatG(omega) + ",\nbut you specified Omega=" + Parameters.formatG(omega0)
                    + " in the parameterfile.\nI better stop.");
        }
    }

    /** The message of {@link #create} without a domain decomposition for a periodic run. */
    static final String PERIODIC_NOT_SUPPORTED = "PERIODIC is not supported yet";
    /** The message of {@code PERIODIC} without {@code PMGRID}, shared by {@link #create} and {@code Main}. */
    static final String PERIODIC_WITHOUT_PMGRID = "PERIODIC without PMGRID is not supported";
    /** The message of {@link #create} for {@code COMPUTE_POTENTIAL_ENERGY} with {@code PMGRID}. */
    static final String PM_POTENTIAL_NOT_SUPPORTED = "COMPUTE_POTENTIAL_ENERGY with PMGRID is not supported yet";
    /**
     * The message of {@code PERIODIC} without gas, shared by {@link #run} and {@code Main} (the full run and
     * {@code --write-initial-snapshot}).
     */
    static final String PERIODIC_WITHOUT_GAS = "PERIODIC without gas is not supported yet";
    /** The message of a full non-periodic run with gas and {@code PMGRID}, shared by {@link #run} and {@code Main}. */
    static final String PM_GAS_NOT_SUPPORTED = "PMGRID with gas is not supported yet";

    /**
     * As {@link #run(SimulationListener, StopControl)}, never stopping before the end nor writing restart files on the
     * way. {@link SimulationListener#restartDue} is still called at the end.
     */
    public void run(SimulationListener l) throws IOException {
        run(l, null);
    }

    /**
     * The main loop of {@code run.c}, until {@code Ti_Current == TIMEBASE} or {@code Time > TimeMax}, followed by the
     * restart files and the final snapshot, or until {@code control} stops it.
     * Each step, in the order of run.c and accel.c:
     * <ol>
     *   <li>find the next synchronization point and count its active particles
     *       ({@link GravitySolver#addForces} is fed before the drift, as in C);</li>
     *   <li>drift to it ({@code move_particles}, the gas included: {@link GasDrift}), stopping at each output time
     *       for {@link SimulationListener#snapshotDue};</li>
     *   <li>{@link SimulationListener#stepBegin} ({@code every_timestep_stuff});</li>
     *   <li>{@code domain_Decomposition} (tree reuse check), followed by
     *       {@link SimulationListener#domainDecomposition} if the domain was decomposed, and
     *       {@code compute_accelerations}; then {@link SimulationListener#gravityPass} for each
     *       gravity pass, with gas the density, {@code force_update_hmax} and the hydro force, and
     *       {@link SimulationListener#afterForces};</li>
     *   <li>{@link SimulationListener#energyStatistics} when
     *       {@code Time - TimeLastStatistics >= TimeBetStatistics}, after computing the potential
     *       of all particles ({@code compute_potential}) if the build options include
     *       {@code COMPUTE_POTENTIAL_ENERGY};</li>
     *   <li>kick the active particles and assign their new time steps (with gas: the Courant step, the hydro
     *       kick and the entropy update);</li>
     *   <li>count the step and ask {@code control}: to go on, to write the restart files
     *       ({@link SimulationListener#restartDue}) and go on, or to write them and stop, without a final
     *       snapshot.</li>
     * </ol>
     * The {@link #cpuTimers()} accumulate the time of each part as C's {@code All.CPU_*}: the
     * whole iteration (TOTAL), the drift without the snapshots (PREDICT), the snapshot hooks
     * (SNAPSHOT), the tree reuse check (DOMAIN), the force computation (GRAVITY, with its tree
     * builds in TREE_CONSTRUCTION), the potential (POTENTIAL), and the kick (TIME_LINE); with gas, the density and
     * the hydro force charge HYDRO (and the HYD_* columns) themselves, and {@code force_update_hmax} PREDICT. The tree
     * walk, communication and imbalance times (TREE_WALK, COMM_SUM, IMBALANCE) are not added here: C
     * adds their averages over the ranks on task 0 alone, after gathering them, which
     * {@link RunLogs#gravityPass} does. Can be called only once, and not after
     * {@link #computeStep0Forces}.
     *
     * <p>With {@code PMGRID} the TreePM integration of C: the synchronization point is clamped to the end of the PM
     * step, the decomposition is forced at a PM step ({@link GravitySolver#domainDecompositionCheck(int)}), the
     * long-range force is computed only there and kicked by the time stepper, and the statistics and the snapshots
     * include the long-range kick of the velocities ({@link #pmSteps()}).
     *
     * <p>A run resumed after its end does one more step, of length zero, as C's {@code do ... while}.
     *
     * @param control when to stop or to write restart files; its clock, to which the caller has added the start-up,
     *     gets the time of every step. {@code null}: never
     * @return {@link StopControl.Action#STOP_FILE} or {@link StopControl.Action#TIME_LIMIT} if {@code control} stopped
     *     the run, else {@link StopControl.Action#NONE}
     * @throws IOException thrown by the listener
     * @throws IllegalStateException with {@code PERIODIC} and no gas, or with gas and a non-periodic {@code PMGRID}:
     *     not supported yet (the same on every rank)
     */
    public StopControl.Action run(SimulationListener l, StopControl control) throws IOException {
        if (gravity.longRange() != null) {
            // a periodic run always has a PM (create)
            boolean periodic = gravity.longRange().periodic();
            if (periodic && !hasGas) {
                throw new IllegalStateException(PERIODIC_WITHOUT_GAS);
            }
            if (!periodic && hasGas) {
                throw new IllegalStateException(PM_GAS_NOT_SUPPORTED);
            }
        }
        start(l);
        if (control != null) {
            control.begin();
        }
        boolean more;
        do {
            long tStep = CpuTimers.start();
            driftAndComputeForces();

            if (syncPoint.time() - timeLastStatistics >= timeBetStatistics) {
                if (potential != null) {
                    long t0 = CpuTimers.start();
                    timers.add(Category.TREE_CONSTRUCTION, gravity.computePotential(syncPoint.time(), potential));
                    timers.stop(Category.POTENTIAL, t0);
                }
                listener.energyStatistics(syncPoint.time(),
                        Statistics.compute(comm, particles, timeline, tables, syncPoint.tiCurrent(), pmSteps,
                                potential));
                timeLastStatistics += timeBetStatistics;
            }

            long t0 = CpuTimers.start();
            timeStepper.advanceAndFindTimesteps(syncPoint.tiCurrent(), syncPoint.fullStep());
            timers.stop(Category.TIME_LINE, t0);
            step++;

            StopControl.Action action = control == null ? StopControl.Action.NONE : control.decide(step);
            if (action != StopControl.Action.NONE) {
                listener.restartDue();
            }
            if (action == StopControl.Action.STOP_FILE || action == StopControl.Action.TIME_LIMIT) {
                return action;
            }

            // after the restart files, as C: their time belongs to the step, and they do not hold that of this step
            double stepSeconds = CpuTimers.since(tStep);
            timers.add(Category.TOTAL, stepSeconds);
            if (control != null) {
                control.addCpu(stepSeconds);
            }
            more = syncPoint.tiCurrent() < TIMEBASE && syncPoint.time() <= timeMax;
        } while (more && !stopRequested());

        if (more) {
            // the development stop of setMaxSteps before the natural end: no final snapshot
            return StopControl.Action.NONE;
        }
        // before the final snapshot and its number: a continued run overwrites that snapshot
        listener.restartDue();
        long t0 = CpuTimers.start();
        listener.snapshotDue(snapshotFileCount++, syncPoint.tiCurrent(), syncPoint.time());
        timers.stop(Category.SNAPSHOT, t0);
        return StopControl.Action.NONE;
    }

    /** Whether the step limit of {@link #setMaxSteps} has been reached ({@code step} counts the finished steps). */
    private boolean stopRequested() {
        return maxStep >= 0 && step > maxStep;
    }

    /**
     * Step 0 of {@link #run} up to its first force computation, and nothing more: the synchronization
     * point at {@code Ti_Current = 0} (all particles active), the zero-length drift, the decomposition
     * check (which decomposes, as C's step 0) and {@code compute_accelerations}: the gravity (two passes with
     * {@code TypeOfOpeningCriterion == 1}) and, with gas, the density on the gravity tree, {@code force_update_hmax}
     * and the hydro force (accel.c:60-88). No listener is called and no output is written; the accelerations are
     * then those of C's {@code gdump_0} and the gas state, hydro fields included, that of its {@code gdump2_0}, for
     * {@code --dump-step0}. Collective. Can be called only once, and not after {@link #run}.
     */
    public void computeStep0Forces() {
        try {
            computeStep0Forces(SimulationListener.NONE);
        } catch (IOException e) {
            // the no-op listener does no I/O
            throw new IllegalStateException(e);
        }
    }

    /**
     * As {@link #computeStep0Forces()}, calling the hooks of {@code l} that step 0 reaches, in the order of
     * {@link #run}: {@link SimulationListener#snapshotDue} if an output time is at {@code TimeBegin}
     * (not from a snapshot, which skips it), {@link SimulationListener#stepBegin},
     * {@link SimulationListener#domainDecomposition}, {@link SimulationListener#gravityPass} and
     * {@link SimulationListener#afterForces} (after the hydro force). So rank 0 can print the
     * statistics of the step-0 decomposition before the step-0 density lines, as C does. Collective.
     *
     * @throws IOException thrown by the listener
     */
    public void computeStep0Forces(SimulationListener l) throws IOException {
        start(l);
        driftAndComputeForces();
    }

    private void start(SimulationListener l) {
        if (started) {
            throw new IllegalStateException("the simulation has already been run");
        }
        started = true;
        listener = l == null ? SimulationListener.NONE : l;
    }

    /**
     * The first part of a step of {@link #run}: find the next synchronization point, drift to it
     * (stopping at the output times), {@code every_timestep_stuff}, the decomposition check and the
     * forces, with their listener calls and timers.
     */
    private void driftAndComputeForces() throws IOException {
        long t0 = CpuTimers.start();
        snapshotSecondsInDrift = 0;
        int minGlob = syncPoint.findNext(particles, particles.count());
        gravity.addForces(syncPoint.activeCount());
        syncPoint.advanceTo(minGlob, outputHook);
        timers.add(Category.PREDICT, Math.max(0, CpuTimers.since(t0) - snapshotSecondsInDrift));

        listener.stepBegin(step, syncPoint.time(), syncPoint.timeStep());

        t0 = CpuTimers.start();
        boolean decomposed = gravity.domainDecompositionCheck(syncPoint.tiCurrent());
        if (timeDomainCheck) {
            timers.stop(Category.DOMAIN, t0);
        }
        if (decomposed && domain != null) {
            listener.domainDecomposition(step);
        }
        t0 = CpuTimers.start();
        gravity.computeAccelerations(syncPoint.tiCurrent(), syncPoint.time());
        // CPU_Gravity starts after long_range_force (accel.c:43): the PM seconds are in CpuTimers.Category.PM only
        timers.add(Category.GRAVITY, Math.max(0, CpuTimers.since(t0) - gravity.lastPmSeconds()));
        for (int k = 0; k < gravity.lastPassCount(); k++) {
            GravitySolver.PassStats pass = gravity.lastPass(k);
            timers.add(Category.TREE_CONSTRUCTION, pass.buildSeconds());
            listener.gravityPass(step, syncPoint.time(), syncPoint.timeStep(), pass);
        }
        if (hasGas) {
            // accel.c:60-88: density() on the gravity tree (Density charges HYDRO), force_update_hmax
            // (GravitySolver charges PREDICT), then hydro_force (HydroForce charges HYDRO and HYD_*)
            density.compute(gravity.tree(), syncPoint.tiCurrent(), timeline.timebaseInterval());
            gravity.updateHmax();
            hydroForce.compute(gravity.tree(), syncPoint.tiCurrent(), timeline.timebaseInterval(),
                    HydroFactors.at(syncPoint.time(), comoving, cosmology));
        }
        listener.afterForces(step, syncPoint.tiCurrent(), syncPoint.time());
    }

    /** An output time reached inside {@link SyncPoint#advanceTo}. */
    private void output(int tiOutput, double time) throws IOException {
        long t0 = CpuTimers.start();
        listener.snapshotDue(snapshotFileCount++, tiOutput, time);
        double s = CpuTimers.since(t0);
        timers.add(Category.SNAPSHOT, s);
        snapshotSecondsInDrift += s;
    }

    /**
     * {@code Flag_FullStep} of the current synchronization point: whether every particle ends its step there (a PM end
     * is always flagged as a full step). Valid inside the hooks of the current step.
     */
    boolean fullStep() {
        return syncPoint.fullStep();
    }

    /** The synchronization point (tests: its wiring). */
    SyncPoint syncPoint() {
        return syncPoint;
    }

    /** The gravity solver (tests: its tree after a force computation). */
    GravitySolver gravity() {
        return gravity;
    }

    /** The time counters of the run ({@code cpu.txt}). */
    public CpuTimers cpuTimers() {
        return timers;
    }

    /** What the outputs need of the initial conditions (the mass table, the header flag and the totals). */
    public IcInfo icInfo() {
        return icInfo;
    }

    /** The particles, modified in place by the run. */
    public Particles particles() {
        return particles;
    }

    public Timeline timeline() {
        return timeline;
    }

    /** The drift/kick tables, or {@code null} if the integration is not comoving. */
    public DriftKickTables driftKickTables() {
        return tables;
    }

    /**
     * Number of domain decompositions so far, the start-up one included (with the single-process
     * {@code create}: tree reconstructions decided by the decomposition check).
     */
    public int decompositionCount() {
        return gravity.decompositionCount();
    }

    /** Number of drift segments in which the tree was kept and updated dynamically. */
    public int dynamicTreeUpdateCount() {
        return gravity.dynamicUpdateCount();
    }

    /**
     * The statistics of the last domain decomposition as C's task 0 prints them
     * ({@link DomainDecomposition#statsMessage()}), or the empty string with the single-process
     * {@code create}, which never decomposes. Valid on every rank.
     */
    public String domainStatsMessage() {
        return domain == null ? "" : domain.statsMessage();
    }

    /** {@code All.NumCurrentTiStep}: the number of completed steps (the current one inside a hook). */
    public int step() {
        return step;
    }

    /** {@code All.Ti_Current}. */
    public int tiCurrent() {
        return syncPoint.tiCurrent();
    }

    /** {@code All.Time}: the time, or the scale factor if comoving. */
    public double time() {
        return syncPoint.time();
    }

    /** {@code All.TimeStep}: the time advanced by the last drift. */
    public double timeStep() {
        return syncPoint.timeStep();
    }

    /** Messages about discarded output-list entries, for the caller to print. */
    public List<String> outputScheduleWarnings() {
        return schedule.warnings();
    }
}
