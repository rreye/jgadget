// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: All.CPU_*; system.c: second, timediff; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.timing;

import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Cumulative time counters of Gadget-2 ({@code All.CPU_*}), in seconds, as written to
 * {@code cpu.txt}. The clock is the wall clock ({@link System#nanoTime}), as C with
 * {@code WALLCLOCK}, which jgadget always assumes.
 *
 * <p>The categories of the communication and of the physics that is not ported (potential
 * of a PM run, Peano-Hilbert order) stay 0; {@code PM} is charged by the long-range force. Not thread-safe.
 */
public final class CpuTimers {

    /** The counters, in the column order of {@code cpu.txt} ({@code every_timestep_stuff}). */
    public enum Category {
        /** {@code CPU_Total}: start-up plus every step of the main loop. */
        TOTAL,
        /** {@code CPU_Gravity}: {@code compute_accelerations}, all gravity passes. */
        GRAVITY,
        /** {@code CPU_Hydro}. */
        HYDRO,
        /** {@code CPU_Domain}: {@code domain_Decomposition}. */
        DOMAIN,
        /** {@code CPU_Potential}. */
        POTENTIAL,
        /** {@code CPU_Predict}: finding the next sync point and drifting, without the snapshots. */
        PREDICT,
        /** {@code CPU_TimeLine}: {@code advance_and_find_timesteps}. */
        TIME_LINE,
        /** {@code CPU_Snapshot}: {@code savepositions}. */
        SNAPSHOT,
        /** {@code CPU_TreeWalk}: the tree walks of the gravity passes. */
        TREE_WALK,
        /** {@code CPU_TreeConstruction}. */
        TREE_CONSTRUCTION,
        /** {@code CPU_CommSum}. */
        COMM_SUM,
        /** {@code CPU_Imbalance}. */
        IMBALANCE,
        /** {@code CPU_HydCompWalk}. */
        HYD_COMP_WALK,
        /** {@code CPU_HydCommSumm}. */
        HYD_COMM_SUMM,
        /** {@code CPU_HydImbalance}. */
        HYD_IMBALANCE,
        /** {@code CPU_EnsureNgb}. */
        ENSURE_NGB,
        /** {@code CPU_PM}: {@code long_range_force}. */
        PM,
        /** {@code CPU_Peano}. */
        PEANO
    }

    private static final Category[] CATEGORIES = Category.values();

    private final double[] seconds = new double[CATEGORIES.length];

    /** {@code second()}: the current clock reading, to pass to {@link #stop}. */
    public static long start() {
        return System.nanoTime();
    }

    /** Seconds elapsed since {@code t0}, never negative ({@code timediff}). */
    public static double since(long t0) {
        long dt = System.nanoTime() - t0;
        return dt < 0 ? 0 : dt * 1.0e-9;
    }

    /** Writes the counters of this rank. */
    public void writeState(DataOutput out) throws IOException {
        StateIo.writeDoubles(out, seconds, seconds.length);
    }

    /** Reads what {@link #writeState} wrote, for {@link #restore}. */
    public static double[] readState(DataInput in) throws IOException {
        double[] s = new double[CATEGORIES.length];
        StateIo.readDoubles(in, s, s.length);
        return s;
    }

    /**
     * Sets the counters to the saved ones, dropping what they hold: C overwrites {@code All}. The start-up time of the
     * resumed run is added afterwards.
     */
    public void restore(double[] saved) {
        System.arraycopy(saved, 0, seconds, 0, seconds.length);
    }

    /** Adds the time elapsed since {@code t0} (from {@link #start}) to {@code c}. */
    public void stop(Category c, long t0) {
        seconds[c.ordinal()] += since(t0);
    }

    /** Adds {@code s} seconds to {@code c}. */
    public void add(Category c, double s) {
        seconds[c.ordinal()] += s;
    }

    /** The accumulated seconds of {@code c}. */
    public double get(Category c) {
        return seconds[c.ordinal()];
    }
}
