// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_sumCost, domain_findSplit, domain_shiftSplit), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;

/**
 * Global work, particle count and gas count of every top-tree leaf ({@code DomainWork}, {@code DomainCount},
 * {@code DomainCountSph}), the input of the load balancing in {@link LoadBalance}.
 */
public final class LeafCosts {

    private final double[] work;
    private final int[] count;
    private final int[] countSph;

    private LeafCosts(double[] work, int[] count, int[] countSph) {
        this.work = work;
        this.count = count;
        this.countSph = countSph;
    }

    /** Costs given directly (copied), without gas; for tests and callers that already hold the global arrays. */
    static LeafCosts of(double[] work, int[] count) {
        return of(work, count, new int[count.length]);
    }

    /** Costs and gas counts given directly (copied); for tests. */
    static LeafCosts of(double[] work, int[] count, int[] countSph) {
        if (work.length != count.length) {
            throw new IllegalArgumentException("work and count lengths differ: " + work.length + " != " + count.length);
        }
        if (countSph.length != count.length) {
            throw new IllegalArgumentException(
                    "countSph and count lengths differ: " + countSph.length + " != " + count.length);
        }
        return new LeafCosts(work.clone(), count.clone(), countSph.clone());
    }

    /**
     * Sums the cost of the local particles per leaf and adds the result over all ranks
     * ({@code domain_sumCost}, domain.c:786-840). Collective.
     *
     * <p>Per particle: {@code work += (1 + GravCost) / (Ti_endstep - Ti_begstep)}, or {@code 1 + GravCost} if
     * the step length is not positive; {@code count += 1}. C's {@code GravCost} is a {@code float}
     * (allvars.h:516), so the stored double is rounded to {@code float} first; the sum and the quotient are then
     * double (C: {@code 1.0 + float} is a double, the {@code int} step difference is converted to double).
     * A gas particle also adds 1 to its leaf's gas count. C tests {@code P[n].Type == 0}; here gas is the block
     * {@code [0, p.gasCount())}, which holds exactly the type-0 particles of a gas run. Counting by index keeps
     * type-0 particles that a caller treats as collisionless ({@code gasCount = 0}) out of the gas counts.
     *
     * @param c    communicator
     * @param t    global top tree
     * @param p    local particles ({@code tiBegStep}, {@code tiEndStep}, {@code gravCost}, {@code gasCount})
     * @param n    number of local particles
     * @param keys Peano-Hilbert keys of the local particles, {@code keys[0..n)}
     * @return the global per-leaf costs, identical on every rank
     */
    public static LeafCosts sum(Communicator c, TopTree t, Particles p, int n, long[] keys) {
        int nLeaves = t.numLeaves();
        double[] localWork = new double[nLeaves];
        int[] localCount = new int[nLeaves];
        int[] localCountSph = new int[nLeaves];
        int nGas = p.gasCount();
        int[] tiBeg = p.tiBegStep();
        int[] tiEnd = p.tiEndStep();
        double[] gravCost = p.gravCost();

        for (int i = 0; i < n; i++) {
            int no = t.leafOf(keys[i]);
            float g = (float) gravCost[i];
            if (tiEnd[i] > tiBeg[i]) {
                localWork[no] += (1.0 + g) / (tiEnd[i] - tiBeg[i]);
            } else {
                localWork[no] += 1.0 + g;
            }
            localCount[no] += 1;
            if (i < nGas) { // C: P[n].Type == 0 (domain.c:828-829)
                localCountSph[no] += 1;
            }
        }

        double[] work = new double[nLeaves];
        int[] count = new int[nLeaves];
        int[] countSph = new int[nLeaves];
        // C: MPI_Allreduce(MPI_DOUBLE) and two MPI_Allreduce(MPI_INT), domain.c:832-834
        c.allreduce(localWork, work, nLeaves, ReduceOp.SUM);
        c.allreduce(localCount, count, nLeaves, ReduceOp.SUM);
        c.allreduce(localCountSph, countSph, nLeaves, ReduceOp.SUM);
        return new LeafCosts(work, count, countSph);
    }

    /** Number of leaves. */
    public int numLeaves() {
        return count.length;
    }

    /** Global work per leaf ({@code DomainWork}); a copy. */
    public double[] work() {
        return work.clone();
    }

    /**
     * Global particle count per leaf ({@code DomainCount}), widened to {@code long}; a copy. C keeps these as
     * {@code int} and reduces them with {@code MPI_INT}, and so does this class internally.
     */
    public long[] count() {
        long[] r = new long[count.length];
        for (int i = 0; i < r.length; i++) {
            r[i] = count[i];
        }
        return r;
    }

    /** Global gas count per leaf ({@code DomainCountSph}), widened to {@code long}; a copy. */
    public long[] countSph() {
        long[] r = new long[countSph.length];
        for (int i = 0; i < r.length; i++) {
            r[i] = countSph[i];
        }
        return r;
    }

    /** Work of leaf {@code i}, without copying. */
    double workOf(int i) {
        return work[i];
    }

    /** Count of leaf {@code i} (C {@code int}), without copying. */
    int countOf(int i) {
        return count[i];
    }

    /** Gas count of leaf {@code i} (C {@code int}), without copying. */
    int countSphOf(int i) {
        return countSph[i];
    }

    @Override
    public String toString() {
        return "LeafCosts[work=" + Arrays.toString(work) + ", count=" + Arrays.toString(count) + ", countSph="
                + Arrays.toString(countSph) + "]";
    }
}
