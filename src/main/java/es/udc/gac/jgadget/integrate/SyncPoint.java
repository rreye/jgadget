// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c, find_next_sync_point_and_drift; predict.c, move_particles; restart.c; begrun.c),
// (c) 2005 Volker Springel.
package es.udc.gac.jgadget.integrate;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.particles.Particles;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * The current time of the system and the drift to the next synchronization point
 * ({@code find_next_sync_point_and_drift} of {@code run.c} and {@code move_particles} of
 * {@code predict.c}; the gas part is a {@link GasHook}).
 *
 * <p>Order of one step, as in C:
 * <ol>
 *   <li>{@link #findNext} gives {@code minGlob}, {@link #fullStep()} and {@link #activeCount()};</li>
 *   <li>the caller adds {@link #activeCount()} to the force counter
 *       ({@code GravitySolver.addForces}). C does this <em>before</em> the drifts, and the
 *       counter decides whether {@code move_particles} updates the tree nodes;</li>
 *   <li>{@link #advanceTo} drifts to every output time up to {@code minGlob}, calling the
 *       {@link OutputHook} at each one, and then to {@code minGlob}.</li>
 * </ol>
 *
 * <p>Every drift segment, including the ones to an output time and zero-length ones (C calls
 * {@code move_particles} anyway, and its node update still runs), is reported to the
 * {@link DriftListener}, normally {@code GravitySolver::prepareForDrift}.
 *
 * <p>{@link #findNext} is collective over the communicator: every rank calls it, also one without
 * particles, and every rank gets the same global minimum, {@link #fullStep()} and
 * {@link #activeCount()}. {@link #advanceTo} drifts the local particles only, but every rank makes
 * the same drift segments, so the {@link DriftListener} may be collective.
 *
 * <p>The initial state is that of {@code init.c}/{@code begrun.c} with
 * {@code RestartFlag 0}: {@code Ti_Current = 0}, {@code Time = TimeBegin}, {@code TimeStep = 0} and
 * {@code Ti_nextoutput = find_next_outputtime(0)}. {@link #skipOutputAtStart} changes it to that of a start from a
 * snapshot ({@code RestartFlag 2}), {@link #restore} to that of a restart ({@code RestartFlag 1}).
 */
public final class SyncPoint {

    /** Receives each output time reached while drifting (C: {@code savepositions}). */
    @FunctionalInterface
    public interface OutputHook {

        /** The particles have been drifted to {@code tiOutput}, the time is {@code time}. */
        void output(int tiOutput, double time) throws IOException;
    }

    /** Is told about each drift segment, after the particles have moved. */
    @FunctionalInterface
    public interface DriftListener {

        /** No-op listener. */
        DriftListener NONE = dtDrift -> { };

        /** The particles were drifted by {@code vel * dtDrift}. */
        void afterDrift(double dtDrift);
    }

    /**
     * The gas part of {@code move_particles}: called by {@link #drift} after the positions have moved and before
     * the {@link DriftListener} (C updates the tree nodes after the particle loop). It drifts the local gas
     * particles, which are the indices {@code [0, gasCount)} of the particle store (the gas-first invariant of
     * {@link Particles}, kept by the domain exchange and the Peano-Hilbert reordering).
     */
    @FunctionalInterface
    public interface GasHook {

        /** Drift of the gas particles from {@code ti0} to {@code ti1}; {@code dtDrift} is the drift factor. */
        void drift(int ti0, int ti1, double dtDrift);
    }

    /**
     * The saved time, read before a {@code SyncPoint} can exist.
     *
     * @param tiCurrent {@code All.Ti_Current}
     * @param time      {@code All.Time}: not always {@code timeline.time(tiCurrent)}, since extending {@code TimeMax}
     *                  halves {@code Ti_Current} (truncating) and leaves {@code Time}
     * @param timeStep  {@code All.TimeStep}
     */
    public record State(int tiCurrent, double time, double timeStep) {

        /** Reads what {@link SyncPoint#writeState} wrote. */
        public static State read(DataInput in) throws IOException {
            return new State(in.readInt(), in.readDouble(), in.readDouble());
        }
    }

    private final Communicator c;
    private final Timeline timeline;
    private final DriftKickTables tables;
    private final Particles particles;
    private final OutputSchedule schedule;
    private final boolean comoving;

    private DriftListener driftListener = DriftListener.NONE;
    private GasHook gasHook;
    private PmSteps pmSteps;

    private int tiCurrent;
    private double time;
    private double timeStep;
    private int tiNextOutput;
    private boolean fullStep;
    private long activeCount;
    private final int[] intIn = new int[2];
    private final int[] intOut = new int[2];
    private final int[] counts;

    /**
     * A single-process sync point: {@link #SyncPoint(Communicator, Timeline, DriftKickTables,
     * Particles, OutputSchedule)} with a {@link SerialCommunicator}.
     */
    public SyncPoint(Timeline timeline, DriftKickTables tables, Particles particles, OutputSchedule schedule) {
        this(new SerialCommunicator(), timeline, tables, particles, schedule);
    }

    /**
     * @param c communicator of the run, used by {@link #findNext}
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     * @param particles the particles drifted by {@link #drift} and {@link #advanceTo}
     */
    public SyncPoint(Communicator c, Timeline timeline, DriftKickTables tables, Particles particles,
            OutputSchedule schedule) {
        this.c = c;
        this.counts = new int[c.size()];
        this.timeline = timeline;
        this.tables = tables;
        this.particles = particles;
        this.schedule = schedule;
        this.comoving = timeline.comoving();
        if (comoving && tables == null) {
            throw new IllegalArgumentException("comoving integration needs drift/kick tables");
        }
        this.tiCurrent = 0;
        this.time = timeline.time(0);
        this.timeStep = 0;
        this.tiNextOutput = schedule.next(0);
    }

    /** Writes the {@link State}. {@code Ti_nextoutput} is not in it: C finds it again (begrun.c:137). */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(tiCurrent);
        out.writeDouble(time);
        out.writeDouble(timeStep);
    }

    /**
     * Continues from the saved time. As C, the next output is the first one at or after {@code Ti_Current}
     * ({@code find_next_outputtime(All.Ti_Current)}), so an output written at exactly that time is repeated.
     */
    public void restore(State s) {
        tiCurrent = s.tiCurrent();
        time = s.time();
        timeStep = s.timeStep();
        tiNextOutput = schedule.next(tiCurrent);
    }

    /**
     * For a start from a snapshot ({@code RestartFlag 2}), before the first step: the next output is the first one after
     * tick 0 ({@code find_next_outputtime(All.Ti_Current + 1)}, begrun.c:134-135), so that the snapshot started from is
     * not written again. As in C this fails when the time of that output falls on tick 1 or later: the time in the
     * header was truncated to the timeline of the run that wrote it, and the new timeline is finer.
     */
    public void skipOutputAtStart() {
        tiNextOutput = schedule.next(1);
    }

    /** Sets the receiver of the drift segments. The default is a no-op. */
    public void setDriftListener(DriftListener listener) {
        this.driftListener = listener == null ? DriftListener.NONE : listener;
    }

    /** Sets the gas drift ({@code GasDrift}). The default is none, as in a gas-free run; {@code null} clears it. */
    public void setGasDrift(GasHook hook) {
        this.gasHook = hook;
    }

    /**
     * Sets the PM steps of a TreePM run ({@code #ifdef PMGRID}): {@link #findNext} then clamps the global
     * minimum to the end of the PM step. The default is none (a run without PM); {@code null} clears it.
     */
    public void setPmSteps(PmSteps pm) {
        this.pmSteps = pm;
    }

    /** The PM steps set by {@link #setPmSteps}, or {@code null} for a run without PM. */
    public PmSteps pmSteps() {
        return pmSteps;
    }

    /**
     * The first half of {@code find_next_sync_point_and_drift} (run.c:161-197): returns the global
     * minimum {@code tiEndStep} of the first {@code numPart} local particles of every rank
     * ({@code MPI_Allreduce(MIN)}), and records whether every particle of every rank ends there
     * ({@link #fullStep()}, {@code Flag_FullStep}: {@code Allreduce(MIN)} of the local flags) and how
     * many do in total ({@link #activeCount()}: {@code Allgather} of {@code NumForceUpdate} and the
     * sum). A rank without particles contributes {@link Integer#MAX_VALUE} to the minimum, a true
     * flag and no active particle, and never reads {@code tiEndStep}. Collective. Does not drift.
     *
     * <p>With {@link #setPmSteps}, a {@code minGlob} at or beyond the end of the PM step becomes that end and
     * the step is a full step (run.c:176-180), before the active particles are counted. The rule is applied
     * to the global values, so it is the same on every rank.
     */
    public int findNext(Particles p, int numPart) {
        final int[] tiEnd = p.tiEndStep();
        int min = Integer.MAX_VALUE;
        for (int i = 0; i < numPart; i++) {
            if (min > tiEnd[i]) {
                min = tiEnd[i];
            }
        }
        intIn[0] = min;
        c.allreduce(intIn, intOut, 1, ReduceOp.MIN);
        int minGlob = intOut[0];

        int flag = 1;
        for (int i = 0; i < numPart; i++) {
            if (tiEnd[i] > minGlob) {
                flag = 0;
            }
        }
        intIn[0] = flag;
        c.allreduce(intIn, intOut, 1, ReduceOp.MIN);
        fullStep = intOut[0] != 0;

        if (pmSteps != null) {
            // C (#ifdef PMGRID): the long-range step ends here, so all the particles are synchronized
            if (minGlob >= pmSteps.endStep()) {
                fullStep = true;
            }
            minGlob = pmSteps.clamp(minGlob);
        }

        // NumForceUpdate, with the clamped minGlob
        int active = 0;
        for (int i = 0; i < numPart; i++) {
            if (tiEnd[i] == minGlob) {
                active++;
            }
        }

        // C: NumForcesSinceLastDomainDecomp (long long) += the NumForceUpdate of every task
        intIn[0] = active;
        c.allgather(intIn, 1, counts);
        long total = 0;
        for (int r = 0; r < counts.length; r++) {
            total += counts[r];
        }
        activeCount = total;
        return minGlob;
    }

    /**
     * The second half of {@code find_next_sync_point_and_drift}: drifts to each output time
     * {@code <= minGlob}, calling {@code hook} there, then to {@code minGlob}; updates
     * {@link #tiCurrent()}, {@link #time()}, {@link #timeStep()} and {@link #tiNextOutput()}.
     */
    public void advanceTo(int minGlob, OutputHook hook) throws IOException {
        double timeOld = time;

        while (minGlob >= tiNextOutput && tiNextOutput >= 0) {
            drift(tiCurrent, tiNextOutput);
            tiCurrent = tiNextOutput;
            time = timeline.time(tiCurrent);
            hook.output(tiCurrent, time);
            tiNextOutput = schedule.next(tiNextOutput + 1);
        }

        drift(tiCurrent, minGlob);
        tiCurrent = minGlob;
        time = timeline.time(tiCurrent);
        timeStep = time - timeOld;
    }

    /**
     * {@code move_particles(ti0, ti1)}: {@code pos += vel * dt_drift}, then the {@link GasHook} (if any) for the
     * gas particles, then tells the {@link DriftListener}. Does not change {@link #tiCurrent()}.
     */
    public void drift(int ti0, int ti1) {
        double dtDrift = comoving
                ? tables.driftFactor(ti0, ti1)
                : (ti1 - ti0) * timeline.timebaseInterval();
        final int n3 = 3 * particles.count();
        final double[] pos = particles.pos();
        final double[] vel = particles.vel();
        for (int k = 0; k < n3; k++) {
            pos[k] += vel[k] * dtDrift;
        }
        if (gasHook != null) {
            gasHook.drift(ti0, ti1, dtDrift);
        }
        driftListener.afterDrift(dtDrift);
    }

    /** {@code All.Ti_Current}. */
    public int tiCurrent() {
        return tiCurrent;
    }

    /** {@code All.Time}: the time, or the scale factor if comoving. */
    public double time() {
        return time;
    }

    /** {@code All.TimeStep}: the time advanced by the last {@link #advanceTo}. */
    public double timeStep() {
        return timeStep;
    }

    /** {@code All.Ti_nextoutput}, or {@code -1} if no output is left. */
    public int tiNextOutput() {
        return tiNextOutput;
    }

    /** {@code Flag_FullStep} of the last {@link #findNext}. */
    public boolean fullStep() {
        return fullStep;
    }

    /** {@code NumForceUpdate} of the last {@link #findNext}, summed over the ranks. */
    public long activeCount() {
        return activeCount;
    }
}
