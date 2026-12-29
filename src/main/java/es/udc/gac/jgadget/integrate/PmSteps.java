// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c, timestep.c, io.c, restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;

import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * The long-range (PM) timestep of a TreePM run: {@code All.PM_Ti_begstep} and {@code All.PM_Ti_endstep}.
 *
 * <p>The state is identical on every rank: it only depends on {@code Ti_Current} and on the displacement
 * constraint of the time step, which is global.
 *
 * <ul>
 *   <li>{@link #clamp} is the PM clamp of {@code find_next_sync_point_and_drift} (run.c:176-180);</li>
 *   <li>{@link #advance} is the PM branch of {@code advance_and_find_timesteps} (timestep.c:346-378),
 *       without the velocity kick, which the caller does with the returned factor;</li>
 *   <li>{@link #gravKickPm} is {@code dt_gravkick_pm} of {@code io.c} (also {@code dt_gravkickB} of
 *       {@code advance_and_find_timesteps}, timestep.c:69-72).</li>
 * </ul>
 */
public final class PmSteps {

    /**
     * The saved PM step, read before a {@code PmSteps} can exist.
     *
     * @param begStep {@code All.PM_Ti_begstep}
     * @param endStep {@code All.PM_Ti_endstep}
     */
    public record State(int begStep, int endStep) {

        /** Reads what {@link PmSteps#writeState} wrote. */
        public static State read(DataInput in) throws IOException {
            return new State(in.readInt(), in.readInt());
        }
    }

    private final Timeline timeline;
    private final DriftKickTables tables;
    private final boolean comoving;

    private int begStep;
    private int endStep;
    private boolean clampedLast;

    /**
     * @param tables drift/kick tables; {@code null} if the run is not comoving
     * @throws IllegalArgumentException if the timeline is comoving and {@code tables} is {@code null}
     */
    public PmSteps(Timeline timeline, DriftKickTables tables) {
        this.timeline = timeline;
        this.tables = tables;
        this.comoving = timeline.comoving();
        if (comoving && tables == null) {
            throw new IllegalArgumentException("comoving integration needs drift/kick tables");
        }
        // C: init.c:100, All.PM_Ti_begstep = All.PM_Ti_endstep = 0
        this.begStep = 0;
        this.endStep = 0;
    }

    /** Writes the {@link State}. */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(begStep);
        out.writeInt(endStep);
    }

    /** Continues from the saved PM step. */
    public void restore(State s) {
        begStep = s.begStep();
        endStep = s.endStep();
    }

    /** {@code All.PM_Ti_begstep}. */
    public int begStep() {
        return begStep;
    }

    /** {@code All.PM_Ti_endstep}. */
    public int endStep() {
        return endStep;
    }

    /** Whether {@code tiCurrent} is the end of the PM step: the long-range kick is due. */
    public boolean isPmStep(int tiCurrent) {
        return endStep == tiCurrent;
    }

    /**
     * run.c:176: {@code if (min_glob >= PM_Ti_endstep) min_glob = PM_Ti_endstep}. Records whether it really
     * clipped ({@code minGlob > endStep}), see {@link #clampedLast()}.
     */
    public int clamp(int minGlob) {
        clampedLast = minGlob > endStep;
        if (minGlob >= endStep) {
            return endStep;
        }
        return minGlob;
    }

    /** Whether the last {@link #clamp} lowered its argument ({@code minGlob > endStep}). */
    public boolean clampedLast() {
        return clampedLast;
    }

    /**
     * {@code dt_gravkick_pm}: the kick factor of the long-range force from the middle of the PM step to
     * {@code tiCurrent} (io.c:155-161).
     */
    public double gravKickPm(int tiCurrent) {
        if (comoving) {
            return tables.gravKickFactor(begStep, tiCurrent)
                    - tables.gravKickFactor(begStep, (begStep + endStep) / 2);
        }
        return (tiCurrent - (begStep + endStep) / 2) * timeline.timebaseInterval();
    }

    /**
     * The PM branch of {@code advance_and_find_timesteps} (timestep.c:346-378), called when
     * {@link #isPmStep} holds. Chooses the next PM step, the largest power of two not above
     * {@code dtDisplacement / Timebase_interval}, which may only grow if an integer number of such steps
     * reaches {@code TIMEBASE}, and which is 0 at {@code TIMEBASE}. Then moves to it
     * ({@code beg = end}, {@code end = beg + step}).
     *
     * @param dtDisplacement the displacement constraint of the time step ({@code dt_displacement})
     * @return {@code dt_gravkick}: the kick factor from the middle of the finished PM step to the middle of
     *         the new one, to apply to {@code GravPM}
     */
    public double advance(int tiCurrent, double dtDisplacement) {
        int tiStep = TIMEBASE;
        while (tiStep > (dtDisplacement / timeline.timebaseInterval())) {
            tiStep >>= 1;
        }

        if (tiStep > (endStep - begStep)) {
            // the PM step wants to increase: only if an integer number of steps brings us to the end
            if (((TIMEBASE - endStep) % tiStep) > 0) {
                tiStep = endStep - begStep;
            }
        }

        if (tiCurrent == TIMEBASE) {
            // the last timestep is finished here
            tiStep = 0;
        }

        int tstart = (begStep + endStep) / 2;
        int tend = endStep + tiStep / 2;

        double dtGravKick;
        if (comoving) {
            dtGravKick = tables.gravKickFactor(tstart, tend);
        } else {
            dtGravKick = (tend - tstart) * timeline.timebaseInterval();
        }

        begStep = endStep;
        endStep = begStep + tiStep;
        return dtGravKick;
    }
}
