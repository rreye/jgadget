// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (main.c, begrun.c, run.c, restart.c, io.c: savepositions), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.MpiCommunicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.OutputList;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.io.GDump;
import es.udc.gac.jgadget.io.GDump2;
import es.udc.gac.jgadget.io.IcInfo;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.io.SnapshotOutput;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.RestartFiles;
import es.udc.gac.jgadget.restart.RestartHeader;
import es.udc.gac.jgadget.restart.ResumeParameters;
import es.udc.gac.jgadget.restart.StopControl;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.Units;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;

/**
 * Entry point ({@code main.c}): reads the parameters and the initial conditions, or with {@code RestartFlag 2} a
 * snapshot and with {@code RestartFlag 1} the restart files, and runs the simulation, writing the log files, the
 * snapshots, the restart files and, for the steps listed in the environment variable {@value #DUMP_STEPS_VARIABLE}, the
 * {@code GDUMP1} dumps (with gas also the {@code GDUMP2} ones). With {@code --write-initial-snapshot} it only writes
 * the initial conditions as snapshot 000 and stops (to check that the files are read and written correctly).
 * With {@code --dump-step0 <file-prefix>} (a development aid) it only runs step 0 up to its first force computation,
 * writes every rank's {@code GDUMP1} dump to {@code <file-prefix>.<rank>} (with gas also the {@code GDUMP2} dumps of
 * the start-up and of step 0 next to it) and stops. With {@code PMGRID} the step-0 forces are the TreePM ones:
 * {@code acc} the short-range tree force and {@code pm} the long-range one.
 *
 * <p>Every rank runs {@link #run(String[], PrintStream, PrintStream, Map, Communicator)}. Rank 0 alone reads the
 * parameter file (and the {@code --config} file) and broadcasts their text ({@link RootIo}), writes
 * {@code parameters-usedvalues}, creates the output directory, writes the log files ({@link RunLogs}) and prints (the
 * step lines and the statistics of every domain decomposition, the two at start-up included); the other ranks print
 * nothing and never touch the log files. The run takes the parallel path at every number of ranks, one included
 * ({@link Simulation#create(Communicator, Parameters, BuildOptions, LoadedIcs, CpuTimers)}: the domain is decomposed
 * and the particles are kept in Peano-Hilbert order). The snapshots are written collectively ({@link SnapshotOutput})
 * and every rank writes its own {@code GDUMP1} dump, {@code gdump_<step>.<rank>}, and with gas its {@code GDUMP2} dump,
 * {@code gdump2_<step>.<rank>}. With {@code PMGRID} the run is the TreePM integration
 * ({@link Simulation#pmSteps()}), in a periodic box with {@code PERIODIC}. What is not ported yet is rejected on every
 * rank alike, at start-up: {@code PERIODIC} without {@code PMGRID}, the full run and
 * {@code --write-initial-snapshot} with {@code PERIODIC} and no gas, {@code COMPUTE_POTENTIAL_ENERGY} with
 * {@code PMGRID} and a full non-periodic run with gas and {@code PMGRID}. The step-0 forces of {@code --dump-step0} are
 * computed with {@code PMGRID} periodic or not, with gas or without; {@code --write-initial-snapshot} computes no
 * force.
 *
 * <p>Development aid: the environment variable {@value #STOP_AFTER_STEP_VARIABLE} (a non-negative integer; unset or
 * empty is no limit) ends the run after that step without a final snapshot ({@link Simulation#setMaxSteps}), so that
 * a comparison with Gadget-2 does not need the whole run.
 *
 * <p>Stopping and resuming, as C: a file {@code stop} in the output directory, or 85 % of {@code TimeLimitCPU}, ends
 * the run after the current step with its restart files and no final snapshot ({@link StopControl}); they are also
 * written every {@code CpuTimeBetRestartFile} seconds and at the end. {@code RestartFlag 1} goes on from them,
 * appending to the logs. The environment variable {@value #STOP_FILE_AT_STEP_VARIABLE} acts as the {@code stop} file
 * after the step it names.
 *
 * <p>Starting from a snapshot, as C: {@code RestartFlag 2} reads the snapshot {@code InitCondFile} (with any number of
 * ranks) and begins a new run at the time of its header ({@link Simulation#startingAt}): the steps and the forces are
 * counted from 0 and the snapshots are numbered after it, but the logs are appended to.
 * {@code parameters-usedvalues} keeps the {@code TimeBegin} given. A snapshot whose time leaves nothing to run is
 * refused, on every rank alike. {@code --dump-step0} can be used with it, {@code --write-initial-snapshot} can't.
 *
 * <p>Failures are of two kinds.
 * <ul>
 *   <li><b>Collective</b>: {@link ParameterException}, {@link IOException}, {@link IllegalStateException} and
 *   {@link IllegalArgumentException}. Inside the parallel section these are raised alike on every rank: either
 *   every rank evaluates the same condition on the same data (the parameters, the broadcast file header, the
 *   gathered domain data), or the rank that detects the failure tells the others first (rank-0-only steps
 *   broadcast a status; {@link IcLoader} reduces a read status before allocating the particles; {@code TopTree}
 *   sends a negative leaf count; the snapshot writer reduces a write status). Each rank catches it, rank 0 alone
 *   prints its message (one line) to {@code err}, and every rank returns 1 after an {@code allreduce(MAX)} of the
 *   exit codes. Code that throws these types on one rank alone inside the parallel section breaks this rule (it
 *   would leave the others waiting); such checks throw {@link RankLocalException} instead: the tree builds
 *   (MaxNodes overflow, a particle outside its top leaf), the time steps ({@code endrun} 818 and 888), the
 *   exchanges of unexpected sizes, and the writes that only one rank does during the run (a record of the log files
 *   on rank 0, a rank's {@code GDUMP1} dump). Known remaining sites that can still throw a collective type on one
 *   rank alone, all argument checks on the local inputs that the start-up checks make unreachable from here:
 *   {@code ParticleExchange.run} (its {@link IllegalArgumentException}s on the local store and keys),
 *   {@code TopTree.localLeaves} (its {@link IllegalArgumentException}s, before the leaf counts are exchanged) and
 *   {@code DomainDecomposition} (the {@link IllegalStateException} of a getter called before
 *   {@code decompose}).</li>
 *   <li><b>Rank-local</b>: {@link CommException} (a broken world), {@link RankLocalException} (a broken
 *   invariant one rank alone detects) and, with more than one rank, any other unchecked exception or error (a
 *   bug). They cannot be reported collectively: the failing rank prints {@code rank N: <message>} to its own
 *   {@code err} (the stream given to it, also when it is not rank 0; a bug also prints its stack trace) and calls
 *   {@link Communicator#abort(int) abort(1)}, as C's {@code endrun} with a non-zero code calls
 *   {@code MPI_Abort}. Under MPI that ends the job; {@link ThreadCommunicator} aborts its world (the other ranks
 *   may print a line each about the aborted world) and its launcher reports the abort. With one rank there is
 *   nothing to abort: the rank prints the line and returns 1, and a bug propagates.</li>
 * </ul>
 */
public final class Main {

    /** Comma-separated step numbers to dump ({@code docs/formats/gdump1.md} and {@code gdump2.md}). */
    public static final String DUMP_STEPS_VARIABLE = "JGADGET_DUMP_STEPS";

    /**
     * Development aid: the last step to run (steps are numbered from 0); the run ends after it and writes no final
     * snapshot. Unset or empty: no limit.
     */
    public static final String STOP_AFTER_STEP_VARIABLE = "JGADGET_STOP_AFTER_STEP";

    /**
     * Development aid: the run is interrupted after this step (steps are numbered from 0) exactly as if the
     * {@code stop} file were present then: it writes the restart files. Unset or empty: no effect.
     */
    public static final String STOP_FILE_AT_STEP_VARIABLE = "JGADGET_STOP_FILE_AT_STEP";

    /** Printed to stderr whenever {@code --threads} is used. */
    static final String THREADS_WARNING = "thread backend: not for benchmarks";

    /** Printed to stderr by {@link #main} when {@code --threads} is used with the mpiJava classes on the class path. */
    static final String THREADS_UNDER_MPI_WARNING = "--threads: MPI.Init skipped although the MPI classes are on the"
            + " class path; if an MPI launcher started this process, every process runs its own thread world";

    private Main() {
    }

    /**
     * Chooses the backend: {@code --threads N} runs {@code N} thread ranks; otherwise, if the mpiJava classes are on
     * the class path and {@code MPI.Init} succeeds (the process was started by an MPI launcher such as
     * {@code fmpjrun}), every MPI process is a rank and gets the arguments {@code MPI.Init} returns; otherwise the
     * run is serial. Under MPI the runtime is finalized before exiting, and {@code System.exit} is called only with a
     * non-zero code (FastMPJ's {@code smdev} runs all ranks in one JVM). With the mpiJava classes on the class path,
     * a failed {@code MPI.Init} and {@code --threads} (which skips {@code MPI.Init}) print a warning to stderr: if
     * an MPI launcher started the process, every process then runs on its own.
     */
    public static void main(String[] args) {
        if (MpiCommunicator.available()) {
            if (CommandLine.hasThreadsOption(args)) {
                System.err.println(THREADS_UNDER_MPI_WARNING);
            } else {
                MpiCommunicator mpi = initMpi(args);
                if (mpi != null) {
                    runMpi(mpi);
                    return;
                }
            }
        }
        System.exit(run(args, System.out, System.err));
    }

    /** Runs as one MPI process: finalizes after a normal end, exits with a non-zero code. */
    private static void runMpi(MpiCommunicator mpi) {
        int code;
        try {
            code = run(mpi.args(), System.out, System.err, System.getenv(), mpi);
        } catch (RuntimeException | Error e) {
            // run() has already printed the failure and called MPI_Abort, which did not end the job
            e.printStackTrace();
            try {
                mpi.abort(1);
            } finally {
                System.exit(1);
            }
            return;
        }
        mpi.finish();
        if (code != 0) {
            System.exit(code);
        }
    }

    /** {@code MPI.Init}, or {@code null} (with a line on stderr) if it fails. */
    private static MpiCommunicator initMpi(String[] args) {
        try {
            return MpiCommunicator.init(args);
        } catch (Throwable e) { // CommException, or an Error such as NoClassDefFoundError outside fmpjrun
            Throwable why = e.getCause() != null ? e.getCause() : e;
            System.err.println("MPI.Init failed (" + why + "): running serially");
            return null;
        }
    }

    /** Runs the program with the process environment and returns the exit code. */
    public static int run(String[] args, PrintStream out, PrintStream err) {
        return run(args, out, err, System.getenv());
    }

    /**
     * Runs the program with the given environment variables and returns the process exit code: serially, or with
     * {@code --threads N} on {@code N} thread ranks (rank 0 prints to {@code out} and {@code err}; returns rank 0's
     * exit code, or 1 if any rank failed).
     */
    public static int run(String[] args, PrintStream out, PrintStream err, Map<String, String> env) {
        OptionalInt threads;
        try {
            threads = CommandLine.parse(args).threads();
        } catch (IllegalArgumentException e) {
            err.println(e.getMessage());
            return 1;
        }
        if (threads.isEmpty()) {
            return run(args, out, err, env, new SerialCommunicator());
        }
        err.println(THREADS_WARNING);
        List<Integer> codes;
        try {
            codes = ThreadCommunicator.map(threads.getAsInt(), c -> run(args, out, err, env, c));
        } catch (CommException e) {
            err.println(e.getMessage());
            return 1;
        }
        int code = codes.get(0);
        for (int c : codes) {
            if (code == 0 && c != 0) {
                code = 1;
            }
        }
        return code;
    }

    /**
     * Runs the program as rank {@code c.rank()} of {@code c} and returns the exit code (the same on every rank
     * when they all finish). Only rank 0 writes to {@code out} and {@code err}, except that a rank-local failure is
     * printed by the failing rank to its {@code err} before it aborts the world (see the class comment).
     * {@code --threads} is ignored here (it selects the communicator in
     * {@link #run(String[], PrintStream, PrintStream, Map)}).
     *
     * @throws CommException from {@link Communicator#abort(int)} after a rank-local failure with more than one rank
     */
    public static int run(String[] args, PrintStream out, PrintStream err, Map<String, String> env, Communicator c) {
        // main.c: the start-up (begrun) counts in CPU_Total
        long tStart = CpuTimers.start();
        PrintStream rankErr = err;
        if (c.rank() != 0) {
            out = new PrintStream(OutputStream.nullOutputStream());
            err = out;
        }
        int code;
        String message = null;
        try {
            code = execute(CommandLine.parse(args), out, err, env, c, tStart);
        } catch (ParameterException e) {
            message = e.getMessage();
            code = 1;
        } catch (IOException e) {
            message = "I/O error: " + e;
            code = 1;
        } catch (IllegalStateException | IllegalArgumentException e) {
            // the run stops with a message, as C's endrun() (and the usage text of CommandLine)
            message = e.getMessage() != null ? e.getMessage() : e.toString();
            code = 1;
        } catch (CommException | RankLocalException e) {
            return abort(c, rankErr, e.getMessage() != null ? e.getMessage() : e.toString(), null);
        } catch (RuntimeException | Error e) {
            if (c.size() == 1) {
                throw e;
            }
            return abort(c, rankErr, e.toString(), e); // a bug
        }
        if (message != null) {
            err.println(message);
        }
        if (c.size() > 1) {
            int[] all = new int[1];
            try {
                c.allreduce(new int[] {code}, all, 1, ReduceOp.MAX);
            } catch (CommException e) {
                return abort(c, rankErr, e.getMessage(), null);
            }
            if (all[0] != 0 && code == 0) {
                err.println("the run failed on another task");
                code = all[0];
            }
        }
        return code;
    }

    /**
     * A rank-local failure: prints {@code rank N: message} (and the stack trace of a {@code bug}) to the rank's own
     * stream, then, as C's {@code endrun} with a non-zero code, aborts the world ({@code MPI_Abort}), which does not
     * return normally with more than one rank. With one rank it returns the exit code 1.
     */
    private static int abort(Communicator c, PrintStream rankErr, String message, Throwable bug) {
        String prefix = "rank " + c.rank() + ":";
        // ThreadCommunicator's messages about an aborted world already name the rank
        rankErr.println(message.startsWith(prefix) ? message : prefix + " " + message);
        if (bug != null) {
            bug.printStackTrace(rankErr);
        }
        if (c.size() > 1) {
            c.abort(1);
        }
        return 1;
    }

    private static int execute(CommandLine cl, PrintStream out, PrintStream err, Map<String, String> env,
            Communicator c, long tStart) throws ParameterException, IOException {
        String[] texts = RootIo.readOnRoot(c, cl.parameterFile(), cl.configFile().orElse(null));
        Parameters given = ParameterFile.parse(texts[0], cl.parameterFile().toString());
        BuildOptions options = cl.configFile().isPresent()
                ? BuildOptions.parse(texts[1], cl.configFile().get().toString()) : BuildOptions.none();
        given.validate(c.size());
        options.checkConsistency(given);
        if (options.periodic() && options.pmGrid() == 0) {
            throw new ParameterException(Simulation.PERIODIC_WITHOUT_PMGRID);
        }
        if (options.pmGrid() > 0 && options.computePotentialEnergy()) {
            throw new ParameterException(Simulation.PM_POTENTIAL_NOT_SUPPORTED);
        }
        if (given.getInt(Param.OutputListOn) != 0) {
            // read_parameter_file: a missing output list stops the run at start-up
            RootIo.onRoot(c, () -> {
                double[] times = OutputList.read(Path.of(given.getString(Param.OutputListFilename)));
                out.println("found " + times.length + " times in output-list.");
            });
        }

        if (cl.restartFlag() < 0 || cl.restartFlag() > 2) {
            err.println("RestartFlag " + cl.restartFlag()
                    + ": must be 0 (initial conditions), 1 (restart files) or 2 (snapshot)");
            return 1;
        }
        boolean fromSnapshot = cl.restartFlag() == 2;
        if (fromSnapshot && cl.writeInitialSnapshot()) {
            err.println("RestartFlag 2 starts from a snapshot: it can't be used with --write-initial-snapshot");
            return 1;
        }
        if (cl.restartFlag() == 1) {
            if (cl.writeInitialSnapshot() || cl.dumpStep0().isPresent()) {
                err.println("RestartFlag 1 reads no initial conditions: it can't be used with"
                        + " --write-initial-snapshot or --dump-step0");
                return 1;
            }
            DevelopmentAids aids = DevelopmentAids.parse(env);
            writeUsedValues(c, given);
            resume(c, given, options, aids, out, err, tStart);
            return 0;
        }
        // before TimeBegin changes, as C: read_parameter_file writes it and read_file replaces All.TimeBegin
        writeUsedValues(c, given);

        Units units = Units.from(given);
        LoadedIcs ics = IcLoader.load(c, given, fromSnapshot);
        // from here on only these parameters count
        Parameters params = Simulation.startingAt(given, ics);
        StringBuilder types = new StringBuilder();
        for (int t = 0; t < 6; t++) {
            types.append(t == 0 ? "" : ", ").append(ics.header().npartTotal[t]);
        }
        out.println("Particles: " + ics.totNumPart() + " total (" + ics.totNumGas() + " gas); per type: " + types);
        out.println("G = " + units.g() + ", Hubble = " + units.hubble());
        if (fromSnapshot) {
            String file = params.getString(Param.InitCondFile);
            out.println("Starting from snapshot " + file + " at Time = " + params.getDouble(Param.TimeBegin)
                    + "; the next snapshot is number " + Simulation.firstSnapshotNumber(file));
        }

        if (options.periodic() && ics.totNumGas() == 0 && cl.dumpStep0().isEmpty()) {
            // known from the header on every rank; the step-0 forces are computed without gas too
            throw new ParameterException(Simulation.PERIODIC_WITHOUT_GAS);
        }
        if (cl.writeInitialSnapshot()) {
            writeInitialSnapshot(c, params, options, units, ics, out);
            out.println("Wrote snapshot 000 to " + params.outputDir());
            return 0;
        }
        if (cl.dumpStep0().isPresent()) {
            dumpStep0(c, params, options, ics, cl.dumpStep0().get(), out);
            return 0;
        }

        // only the run reads the environment: --write-initial-snapshot must not depend on it
        DevelopmentAids aids = DevelopmentAids.parse(env);
        if (options.pmGrid() > 0 && !options.periodic() && ics.totNumGas() > 0) {
            // not supported yet (it has not been compared with Gadget-2); known from the header on every rank, so
            // before Simulation.create. Only the full run: --dump-step0 and --write-initial-snapshot returned above
            throw new ParameterException(Simulation.PM_GAS_NOT_SUPPORTED);
        }

        CpuTimers timers = new CpuTimers();
        // the parallel path at every np, also 1: the start-up decomposition puts the particles in Peano order
        // rank 0 prints the start-up decomposition statistics and ngb iteration lines inside create, in C's order
        Simulation sim = Simulation.create(c, params, options, ics, timers, c.rank() == 0 ? out : null);
        run(c, params, options, sim, fromSnapshot, 0, aids, out, err, tStart);
        return 0;
    }

    /** What the environment variables ask of a run. */
    private record DevelopmentAids(Set<Integer> dumpSteps, OptionalInt stopAfterStep, OptionalInt stopFileAtStep) {

        /** @throws IllegalArgumentException if some variable is not valid; the message starts with its name */
        static DevelopmentAids parse(Map<String, String> env) {
            Set<Integer> dumpSteps;
            try {
                dumpSteps = GDump.parseSteps(env.get(DUMP_STEPS_VARIABLE));
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException(DUMP_STEPS_VARIABLE + ": " + e.getMessage(), e);
            }
            return new DevelopmentAids(dumpSteps, parseLastStep(env, STOP_AFTER_STEP_VARIABLE),
                    parseLastStep(env, STOP_FILE_AT_STEP_VARIABLE));
        }

        /** The value of a variable that names the last step to run: empty if unset or blank. */
        private static OptionalInt parseLastStep(Map<String, String> env, String variable) {
            String value = env.get(variable);
            if (value == null || value.isBlank()) {
                return OptionalInt.empty();
            }
            String v = value.strip();
            int n;
            try {
                n = Integer.parseInt(v);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException(
                        variable + ": '" + v + "' is not an integer (the last step to run, from 0)", e);
            }
            if (n < 0) {
                throw new IllegalArgumentException(
                        variable + ": '" + v + "' is negative (the last step to run, from 0)");
            }
            return OptionalInt.of(n);
        }
    }

    /**
     * {@code parameters-usedvalues}: the parameters as given, also those that a resumed run ignores and the
     * {@code TimeBegin} that a start from a snapshot replaces (as C).
     */
    private static void writeUsedValues(Communicator c, Parameters given) throws IOException, ParameterException {
        RootIo.onRoot(c, () -> {
            Files.createDirectories(given.outputDir());
            given.writeUsedValues(given.outputFile("parameters-usedvalues"));
        });
    }

    /**
     * {@code RestartFlag 1} ({@code begrun()}): reads the restart files and goes on with the run.
     *
     * @param given the parameter file of this run, already validated. It says where the restart files are; from then on
     *     only the parameters combined with the saved ones count ({@link ResumeParameters})
     */
    private static void resume(Communicator c, Parameters given, BuildOptions options, DevelopmentAids aids,
            PrintStream out, PrintStream err, long tStart) throws IOException, ParameterException {
        SimulationState[] state = new SimulationState[1];
        long[] totNumOfForces = new long[1];
        List<String> ignored = new ArrayList<>();
        // the reader runs in turns: it must not communicate
        RestartFiles.read(c, given, options, (header, in) -> {
            state[0] = SimulationState.read(c.rank(), header, options,
                    saved -> ResumeParameters.merge(saved, given, ignored), in);
            totNumOfForces[0] = RunLogs.readState(in);
        });
        for (String w : ignored) {
            out.println(w);
        }
        Parameters params = state[0].params();
        Units units = Units.from(params);
        out.println("G = " + units.g() + ", Hubble = " + units.hubble());
        Simulation sim = Simulation.resume(c, state[0], options, new CpuTimers(), c.rank() == 0 ? out : null);
        state[0] = null; // the run may be long: keep nothing of it but what the simulation has taken over
        out.println("Resuming after " + sim.step() + " steps, at Time = " + sim.time());
        run(c, params, options, sim, true, totNumOfForces[0], aids, out, err, tStart);
    }

    /**
     * The main loop with its outputs, and what C does after it when the time limit has stopped it: the {@code cont}
     * file and, with {@code ResubmitOn}, the {@code ResubmitCommand}, with the logs already closed.
     *
     * @param params         the parameters of the run: for a resumed one the combined ones, and for one that starts
     *     from a snapshot those of {@link Simulation#startingAt}
     * @param appendToLogs   whether the logs go on after what they hold ({@code RestartFlag} 1 and 2) or begin empty
     * @param totNumOfForces the forces counted before: those saved for a resumed run, 0 for any other (init.c:67)
     */
    private static void run(Communicator c, Parameters params, BuildOptions options, Simulation sim,
            boolean appendToLogs, long totNumOfForces, DevelopmentAids aids, PrintStream out, PrintStream err,
            long tStart) throws IOException, ParameterException {
        for (String w : sim.outputScheduleWarnings()) {
            out.println(w);
        }
        if (aids.stopAfterStep().isPresent()) {
            sim.setMaxSteps(aids.stopAfterStep().getAsInt());
        }
        StopControl control = new StopControl(c, params, aids.stopFileAtStep(), c.rank() == 0 ? out : null);
        StopControl.Action end;
        try (RunLogs logs = RunLogs.open(c, params, sim.cpuTimers(), appendToLogs)) {
            logs.restore(totNumOfForces);
            double startUp = CpuTimers.since(tStart);
            sim.cpuTimers().add(CpuTimers.Category.TOTAL, startUp);
            control.addCpu(startUp);
            end = sim.run(new Outputs(c, params, options, sim, logs, aids.dumpSteps(), out), control);
            if (end == StopControl.Action.TIME_LIMIT) {
                control.writeContinueFile();
            }
        }
        if (end == StopControl.Action.TIME_LIMIT && params.getInt(Param.ResubmitOn) != 0 && c.rank() == 0) {
            resubmit(params.getString(Param.ResubmitCommand), err);
        }
    }

    /**
     * C's {@code system(All.ResubmitCommand)}: runs the command of the parameter file in a shell and waits for it. If it
     * can't be run or its exit code is not 0 (which C ignores), that is only reported, since the run itself has ended
     * well. Rank 0 alone, so it must not throw.
     */
    private static void resubmit(String command, PrintStream err) {
        try {
            int code = new ProcessBuilder("/bin/sh", "-c", command).inheritIO().start().waitFor();
            if (code != 0) {
                err.println("ResubmitCommand ended with exit code " + code);
            }
        } catch (IOException e) {
            err.println("could not run ResubmitCommand: " + e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /**
     * Writes the initial conditions as snapshot 000, collectively. As C's start-up followed by
     * {@code savepositions} at {@code TimeBegin}: the start-up initialization of the particles ({@code init()}:
     * zero accelerations and step limits, {@code GravCost} 1, the comoving velocity variable, the gas fields), the
     * domain decomposition with the gas (rank 0 prints its statistics), the gas start-up of {@code init()}
     * ({@link Simulation#initGas}: gas-only tree, smoothing lengths, density, u to A; rank 0 prints the
     * {@code ngb iteration} lines) and the collective snapshot output, whose conversion gives back the velocities of
     * the file. The snapshot holds the particles in Peano-Hilbert order, as C's, gas first. RHO and HSML hold the
     * start-up density and smoothing lengths. U is the internal energy recomputed from A and the density
     * (io.c:273-275). {@code PMGRID} only selects the PM path of the velocity conversion (no force is computed, the
     * long-range kick at {@code Ti_Current = 0} is 0). In a comoving periodic setup the mass in the box is checked
     * first, as {@code init()} does ({@link Simulation#checkOmega}).
     */
    private static void writeInitialSnapshot(Communicator c, Parameters params, BuildOptions options, Units units,
            LoadedIcs ics, PrintStream out) throws IOException, ParameterException {
        Particles p = ics.particles();
        boolean comoving = params.getInt(Param.ComovingIntegrationOn) != 0;
        if (comoving && options.periodic()) {
            Simulation.checkOmega(c, params, units, p);
        }
        Simulation.initParticles(ics, params);
        Timeline timeline = Simulation.timeline(params);
        DriftKickTables tables = Simulation.driftKickTables(Simulation.cosmology(timeline.comoving(), params, units),
                timeline);
        DomainDecomposition domain = new DomainDecomposition(c, params, ics.totNumPart(), ics.totNumGas(), null);
        domain.decompose(p);
        out.print(domain.statsMessage());
        Softening softening = Softening.create(params);
        softening.update(params.getDouble(Param.TimeBegin), comoving);
        Simulation.initGas(c, domain, params, units, softening, ics, null, c.rank() == 0 ? out : null);
        // C writes the snapshot through the PMGRID path of io.c; at Ti_Current = 0 the long-range kick is 0
        PmSteps pm = options.pmGrid() > 0 ? new PmSteps(timeline, tables) : null;
        SnapshotOutput.write(c, params, p, IcInfo.of(ics), 0, 0, pm, params.getDouble(Param.TimeBegin), tables,
                timeline);
    }

    /**
     * {@code --dump-step0}: the start-up ({@link Simulation#create}; rank 0 prints the statistics of its
     * decomposition, then the {@code ngb iteration} lines of the gas start-up and, with a non-periodic {@code PMGRID},
     * the region of the PM mesh), step 0 up to its first force
     * computation ({@link Simulation#computeStep0Forces}: the decomposition of step 0, whose statistics rank 0
     * prints, the gravity and, with gas, the density, {@code force_update_hmax} and the hydro force) and the
     * {@code GDUMP1} dump of every rank to {@code <prefix>.<rank>}, the accelerations to compare with C's
     * {@code gdump_0}. With gas, every rank also writes its {@code GDUMP2} dumps in the directory of
     * the prefix: {@code gdump2_init.<rank>} (step -1, after the gas start-up, as C at the end of {@code init()}) and
     * {@code gdump2_0.<rank>} (step 0, after the hydro force). Without gas no
     * {@code GDUMP2} file is written (C would write files with a zero count). A failed write is that rank's alone
     * (rank-local with more than one rank).
     */
    private static void dumpStep0(Communicator c, Parameters params, BuildOptions options, LoadedIcs ics, Path prefix,
            PrintStream out) throws IOException, ParameterException {
        Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers(), c.rank() == 0 ? out : null);
        boolean gas = sim.hasGas();
        Path dir = prefix.toAbsolutePath().getParent();
        if (gas) {
            writeDump(c, () -> GDump2.write(dir, "gdump2_init", c.rank(), -1, sim.time(), sim.particles()),
                    "the GDUMP2 dump of the start-up");
        }
        sim.computeStep0Forces(new SimulationListener() {
            /** As the run's listener: C's task 0 prints the statistics of every decomposition (domain.c). */
            @Override
            public void domainDecomposition(int step) {
                out.print(sim.domainStatsMessage());
            }
        });
        writeDump(c, () -> GDump.write(prefix, c.rank(), sim.step(), sim.time(), sim.particles(),
                sim.particles().count()), "the dump of step 0");
        if (gas) {
            writeDump(c, () -> GDump2.write(dir, "gdump2_0", c.rank(), sim.step(), sim.time(), sim.particles()),
                    "the GDUMP2 dump of step 0");
        }
        out.println("Wrote the step-0 dump to " + prefix + ".<task>");
    }

    /** A write of one rank's file. */
    private interface DumpWrite {
        void write() throws IOException;
    }

    /** Runs {@code w}; a failure is this rank's alone: rank-local with more than one rank. */
    private static void writeDump(Communicator c, DumpWrite w, String what) throws IOException {
        try {
            w.write();
        } catch (IOException e) {
            if (c.size() > 1) {
                throw new RankLocalException("could not write " + what + ": " + e);
            }
            throw e;
        }
    }

    /**
     * Everything the run writes: the log files (rank 0), the snapshots (collective), the restart files and the dumps
     * (one file per rank). Every rank calls every hook; only rank 0's {@code out} is printed.
     */
    private static final class Outputs implements SimulationListener {

        private final Communicator c;
        private final Parameters params;
        private final BuildOptions options;
        private final Simulation sim;
        private final RunLogs logs;
        private final Set<Integer> dumpSteps;
        private final PrintStream out;
        private final boolean comoving;

        Outputs(Communicator c, Parameters params, BuildOptions options, Simulation sim, RunLogs logs,
                Set<Integer> dumpSteps, PrintStream out) {
            this.c = c;
            this.params = params;
            this.options = options;
            this.sim = sim;
            this.logs = logs;
            this.dumpSteps = dumpSteps;
            this.out = out;
            this.comoving = params.getInt(Param.ComovingIntegrationOn) != 0;
        }

        @Override
        public void stepBegin(int step, double time, double timeStep) throws IOException {
            out.print(RunLogs.infoLine(step, time, timeStep, comoving));
            logs.stepBegin(step, time, timeStep);
        }

        /** C's task 0 prints the statistics of every decomposition (domain.c). */
        @Override
        public void domainDecomposition(int step) {
            if (c.rank() == 0) {
                out.print(sim.domainStatsMessage());
            }
        }

        @Override
        public void gravityPass(int step, double time, double timeStep, GravitySolver.PassStats pass)
                throws IOException {
            logs.gravityPass(step, time, timeStep, pass);
        }

        /**
         * The dumps, right after {@code compute_accelerations}: every rank writes its own
         * particles to {@code gdump_<step>.<rank>} (GDUMP1) and, if the run has gas ({@code All.TotN_gas > 0}, so
         * also a rank without gas particles writes its file with a zero count, as C), its gas particles to
         * {@code gdump2_<step>.<rank>} (GDUMP2) in the same directory. A gas-free run writes no GDUMP2 file. A
         * failure is that rank's alone (rank-local with more than one rank).
         */
        @Override
        public void afterForces(int step, int tiCurrent, double time) throws IOException {
            if (dumpSteps.contains(step)) {
                Path gdump = params.outputFile("gdump_" + step);
                writeDump(c, () -> GDump.write(gdump, c.rank(), step, time, sim.particles(), sim.particles().count()),
                        "the dump of step " + step);
                if (sim.hasGas()) {
                    writeDump(c, () -> GDump2.write(gdump.toAbsolutePath().getParent(), "gdump2_" + step, c.rank(),
                            step, time, sim.particles()), "the GDUMP2 dump of step " + step);
                }
            }
        }

        @Override
        public void energyStatistics(double time, Statistics.SystemState state) throws IOException {
            logs.energyStatistics(time, state);
        }

        /** {@code restart(0)}, collective: every rank writes its own file, in turns. */
        @Override
        public void restartDue() throws IOException {
            try {
                RestartFiles.write(c, params, RestartHeader.of(c.size(), options, sim.step()), file -> {
                    sim.writeState(file);
                    logs.writeState(file);
                });
            } catch (ParameterException e) {
                // NumFilesWrittenInParallel, on every rank before any communication: collective
                throw new IllegalStateException(e.getMessage(), e);
            }
        }

        /** {@code savepositions}, collective: every rank sends its particles (io.c). */
        @Override
        public void snapshotDue(int number, int tiCurrent, double time) throws IOException {
            try {
                SnapshotOutput.write(c, params, sim.particles(), sim.icInfo(), number, tiCurrent, sim.pmSteps(),
                        time, sim.driftKickTables(), sim.timeline());
            } catch (ParameterException e) {
                // raised alike on every rank before any communication (NumFilesPerSnapshot > NTask): collective
                throw new IllegalStateException(e.getMessage(), e);
            }
        }
    }
}
