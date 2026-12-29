// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c: run; begrun.c; main.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.restart;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.OptionalInt;

/**
 * When the main loop must stop or write restart files ({@code run()} of {@code run.c}). Rank 0 decides, with its own
 * clock, and tells the others; only it touches the files {@code stop} and {@code cont} of the output directory.
 *
 * <p>The clock is {@code CPUThisRun}: the start-up of this job and the steps that it has completed, as the caller adds
 * them with {@link #addCpu}. It starts at 0 in every job, also in a resumed run. As in C, a step is not in it yet when
 * it is decided what to do after that step.
 */
public final class StopControl {

    /** What to do after a step. */
    public enum Action {
        /** Go on. */
        NONE,
        /** Write the restart files and stop: there was a {@code stop} file, now removed ({@code stopflag} 1). */
        STOP_FILE,
        /** Write the restart files and stop: beyond 85 % of {@code TimeLimitCPU} ({@code stopflag} 2). */
        TIME_LIMIT,
        /** Write the restart files and go on: {@code CpuTimeBetRestartFile} has passed ({@code stopflag} 3). */
        PERIODIC
    }

    private static final Action[] ACTIONS = Action.values();

    private final Communicator c;
    private final Path stopFile;
    private final Path continueFile;
    private final double timeLimitCpu;
    private final double cpuTimeBetRestartFile;
    private final OptionalInt stopFileAtStep;
    private final PrintStream log;
    /** {@code CPUThisRun}. */
    private double cpuThisRun;
    /** {@code All.TimeLastRestartFile}: begrun() sets it before the start-up is added to the clock, so 0 at first. */
    private double timeLastRestartFile;

    /**
     * @param params         the parameters of the run: {@code OutputDir}, {@code TimeLimitCPU},
     *                       {@code CpuTimeBetRestartFile}
     * @param stopFileAtStep a step (from 0) after which the run stops as if the {@code stop} file were there: a
     *                       development aid
     * @param log            receives the messages of rank 0; may be null
     */
    public StopControl(Communicator c, Parameters params, OptionalInt stopFileAtStep, PrintStream log) {
        this.c = c;
        this.stopFile = params.outputFile("stop");
        this.continueFile = params.outputFile("cont");
        this.timeLimitCpu = params.getDouble(Param.TimeLimitCPU);
        this.cpuTimeBetRestartFile = params.getDouble(Param.CpuTimeBetRestartFile);
        this.stopFileAtStep = stopFileAtStep;
        this.log = log;
    }

    /**
     * To be called before the first step: removes the {@code cont} file of an earlier job. A {@code stop} file is left,
     * so it stops the run after its first step.
     */
    public void begin() {
        if (c.rank() == 0) {
            delete(continueFile);
        }
    }

    /** Adds to the clock of this job. */
    public void addCpu(double seconds) {
        cpuThisRun += seconds;
    }

    /**
     * Decides what to do after a step. Collective; the same result on every rank. The time limit goes before the stop
     * file, which is removed in any case. After {@link Action#PERIODIC} the interval starts again.
     *
     * @param stepsDone {@code All.NumCurrentTiStep}, already incremented
     */
    public Action decide(int stepsDone) {
        int[] action = new int[1];
        if (c.rank() == 0) {
            action[0] = decideOnRoot(stepsDone).ordinal();
        }
        c.bcast(action, 0, 1, 0);
        return ACTIONS[action[0]];
    }

    /** Must not throw: the other ranks are waiting for the result. */
    private Action decideOnRoot(int stepsDone) {
        Action action = Action.NONE;
        boolean stopFileFound = Files.isReadable(stopFile);
        if (stopFileFound) {
            action = Action.STOP_FILE;
            delete(stopFile);
        }
        // not ">=": a resumed run goes on with the variable still set
        if (stopFileAtStep.isPresent() && stepsDone == stopFileAtStep.getAsInt() + 1L) {
            action = Action.STOP_FILE;
        }
        if (cpuThisRun > 0.85 * timeLimitCpu) {
            print("reaching time-limit. stopping.");
            action = Action.TIME_LIMIT;
        } else if (stopFileFound) {
            print("stop file found. stopping."); // C stops without a word
        }
        if (action == Action.NONE && cpuThisRun - timeLastRestartFile >= cpuTimeBetRestartFile) {
            timeLastRestartFile = cpuThisRun;
            action = Action.PERIODIC;
        }
        return action;
    }

    /** Leaves the empty file {@code cont}, which tells a job script that the run must be continued. */
    public void writeContinueFile() {
        if (c.rank() == 0) {
            try {
                Files.write(continueFile, new byte[0]);
            } catch (IOException e) {
                print("could not create " + continueFile + ": " + e);
            }
        }
    }

    /** As C, goes on if the file can't be removed. */
    private void delete(Path file) {
        try {
            Files.deleteIfExists(file);
        } catch (IOException e) {
            print("could not remove " + file + ": " + e);
        }
    }

    private void print(String line) {
        if (log != null) {
            log.println(line);
            log.flush();
        }
    }
}
