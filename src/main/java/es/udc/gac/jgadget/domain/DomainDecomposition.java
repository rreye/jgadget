// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_Decomposition, domain_decompose; predict.c: do_box_wrapping; restart.c),
// (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Locale;

/**
 * Driver of the domain decomposition ({@code domain_Decomposition}, domain.c:62-144, and {@code domain_decompose},
 * domain.c:154-310): box wrapping ({@code do_box_wrapping}, predict.c:103-132), global extent, Peano-Hilbert keys, top
 * tree, leaf costs, split over the ranks, particle exchange, and the final Peano-Hilbert reordering of the local
 * particles ({@code peano_hilbert_order}).
 *
 * <p>The "is it time for a new decomposition" test of C ({@code NumForcesSinceLastDomainDecomp >
 * TotNumPart * TreeDomainUpdateFrequency}) is left to the caller: {@link #decompose} always decomposes.
 *
 * <p>Gas is load-balanced as in C ({@code maxloadsph}) and exchanged in its own pass ({@code sphflag}, see
 * {@link ParticleExchange}); on every rank the gas particles stay first.
 *
 * <p>Not ported: the {@code UNEQUALSOFTENINGS} consistency check of domain.c:165-198 (it belongs to the
 * softening setup) and the stretched periodic boxes ({@code LONG_X}, {@code LONG_Y}, {@code LONG_Z}).
 */
public final class DomainDecomposition {

    /**
     * Statistics of the last decomposition, as printed by task 0 of C.
     *
     * @param numTopLeaves    {@code NTopleaves}
     * @param workLoadBalance {@code maxwork / (sumwork / NTask)} over the per-task work {@code list_work}
     * @param memoryBalance   {@code maxload / ((double) sumload / NTask)} over the per-task counts {@code list_load}
     */
    public record Stats(int numTopLeaves, double workLoadBalance, double memoryBalance) {}

    /** What a restart file keeps of the last decomposition: all that is needed until the next one. */
    public record State(DomainExtent extent, TopTree topTree, LoadBalance.Split split) {}

    private final Communicator c;
    private final long totNumPart;
    private final long totNumGas;
    private final int maxPart;
    private final int maxPartSph;
    private final long maxLoad;
    private final long maxLoadSph;
    private final double periodicBox; // 0 if not periodic
    private final int bunchSize;
    private final ParticleExchange.Buffers exchangeBuffers;
    private final CpuTimers timers;
    private final long[] keys;

    private DomainExtent extent;
    private TopTree topTree;
    private LoadBalance.Split split;
    private int[] listNumPart;
    private int[] listNumGas;
    private long[] exchanged;
    private Stats stats;

    /** A decomposition driver without timing and without gas. */
    public DomainDecomposition(Communicator c, Parameters params, long totNumPart) {
        this(c, params, totNumPart, 0, null);
    }

    /** A decomposition driver without gas. */
    public DomainDecomposition(Communicator c, Parameters params, long totNumPart, CpuTimers timers) {
        this(c, params, totNumPart, 0, timers);
    }

    /**
     * A decomposition driver.
     *
     * @param c          communicator
     * @param params     run parameters ({@code PartAllocFactor}, {@code BufferSize})
     * @param totNumPart total number of particles over all ranks ({@code All.TotNumPart})
     * @param totNumGas  total number of gas particles over all ranks ({@code All.TotN_gas})
     * @param timers     receives the time of the decomposition ({@code DOMAIN}) and of the reordering
     *                   ({@code PEANO}); may be {@code null}
     * @throws IllegalArgumentException if {@code totNumPart < 1}, {@code totNumGas} is outside
     *                                  {@code [0, totNumPart]}, or if {@code MaxPart} or {@code MaxPartSph} is too
     *                                  small to hold the particles ({@code NTask * maxload < totNumPart} or
     *                                  {@code NTask * maxloadsph < totNumGas}; C would stop in
     *                                  {@code domain_findSplit} with "No domain decomposition that stays within
     *                                  memory bounds is possible")
     */
    public DomainDecomposition(Communicator c, Parameters params, long totNumPart, long totNumGas,
            CpuTimers timers) {
        if (totNumPart < 1) {
            throw new IllegalArgumentException("totNumPart must be positive: " + totNumPart);
        }
        if (totNumGas < 0 || totNumGas > totNumPart) {
            throw new IllegalArgumentException(
                    "totNumGas must be in [0, totNumPart=" + totNumPart + "]: " + totNumGas);
        }
        int nTask = c.size();
        double partAllocFactor = params.getDouble(Param.PartAllocFactor);
        this.c = c;
        this.periodicBox = params.periodicBox();
        this.totNumPart = totNumPart;
        this.totNumGas = totNumGas;
        this.maxPart = Particles.maxPart(partAllocFactor, totNumPart, nTask);
        this.maxPartSph = Particles.maxPart(partAllocFactor, totNumGas, nTask);
        this.maxLoad = LoadBalance.maxLoad(maxPart);
        this.maxLoadSph = LoadBalance.maxLoadSph(maxPartSph);
        if (maxLoad * nTask < totNumPart) {
            throw new IllegalArgumentException("PartAllocFactor " + partAllocFactor + " is too small: MaxPart="
                    + maxPart + " (maxload " + maxLoad + ") per task cannot hold " + totNumPart + " particles on "
                    + nTask + " tasks");
        }
        if (maxLoadSph * nTask < totNumGas) {
            throw new IllegalArgumentException("PartAllocFactor " + partAllocFactor + " is too small: MaxPartSph="
                    + maxPartSph + " (maxloadsph " + maxLoadSph + ") per task cannot hold " + totNumGas
                    + " gas particles on " + nTask + " tasks");
        }
        this.bunchSize = ParticleExchange.bunchSize(params.getInt(Param.BufferSize));
        this.exchangeBuffers = new ParticleExchange.Buffers(Math.min(bunchSize, maxPart), totNumGas > 0);
        this.timers = timers;
        this.keys = new long[maxPart];
    }

    /** {@code All.MaxPart}: the particle capacity every rank's store must provide. */
    public int maxPart() {
        return maxPart;
    }

    /**
     * {@code All.MaxPartSph = PartAllocFactor * (TotN_gas / NTask)}: the gas capacity every rank's store must
     * provide; 0 without gas.
     */
    public int maxPartSph() {
        return maxPartSph;
    }

    /**
     * Decomposes the domain and moves every particle to its owner. Collective. On return the local particles are
     * those of this rank's leaves, in Peano-Hilbert order, and {@link #keys()} is sorted and aligned with them.
     * With {@code PeriodicBoundariesOn == 1} the positions are first mapped into {@code [0, BoxSize)}.
     *
     * @param p local particles, gas first; {@code p.capacity() >= maxPart()},
     *          {@code p.sphCapacity() >= maxPartSph()}
     * @throws IllegalArgumentException on every rank, if some rank has a store smaller than {@link #maxPart()} or
     *                                  a gas store smaller than {@link #maxPartSph()}, holds more than
     *                                  {@link #maxPart()} particles or more than {@link #maxPartSph()} gas
     *                                  particles, or the local counts do not add up to {@code totNumPart} and
     *                                  {@code totNumGas}
     * @throws IllegalStateException    on every rank, if no split stays within the memory bounds or the exchange
     *                                  cannot complete within {@link #maxPart()} and {@link #maxPartSph()}
     */
    public void decompose(Particles p) {
        // A failed decomposition must not leave the state of the previous one readable: the particles
        // may already have moved. Until the next successful decompose() the accessors throw.
        extent = null;
        topTree = null;
        split = null;
        listNumPart = null;
        listNumGas = null;
        exchanged = null;
        stats = null;
        long t0 = CpuTimers.start();
        int nTask = c.size();
        int n = p.count();

        // C: MPI_Allgather of NumPart and N_gas (domain.c:105-106); the capacity flags let every rank reject a bad
        // store alike instead of leaving the others in a collective.
        int stride = 4;
        int[] all = new int[stride * nTask];
        c.allgather(new int[] {n, p.gasCount(), p.capacity() >= maxPart ? 1 : 0,
            p.sphCapacity() >= maxPartSph ? 1 : 0}, stride, all);
        int[] list = new int[nTask];
        int[] listGas = new int[nTask];
        long sum = 0;
        long sumGas = 0;
        for (int r = 0; r < nTask; r++) {
            list[r] = all[stride * r];
            listGas[r] = all[stride * r + 1];
            sum += list[r];
            sumGas += listGas[r];
            if (all[stride * r + 2] == 0) {
                throw new IllegalArgumentException(
                        "the particle store of task " + r + " is smaller than MaxPart=" + maxPart);
            }
            if (all[stride * r + 3] == 0) {
                throw new IllegalArgumentException(
                        "the gas store of task " + r + " is smaller than MaxPartSph=" + maxPartSph);
            }
            if (list[r] > maxPart) {
                throw new IllegalArgumentException(
                        "task " + r + " holds " + list[r] + " particles, more than MaxPart=" + maxPart);
            }
            if (listGas[r] > maxPartSph) {
                throw new IllegalArgumentException("task " + r + " holds " + listGas[r]
                        + " gas particles, more than MaxPartSph=" + maxPartSph);
            }
        }
        if (sum != totNumPart) {
            throw new IllegalArgumentException("the local particle counts add up to " + sum + ", not totNumPart="
                    + totNumPart);
        }
        if (sumGas != totNumGas) {
            throw new IllegalArgumentException("the local gas counts add up to " + sumGas + ", not totNumGas="
                    + totNumGas);
        }

        // C: do_box_wrapping() (domain.c:80-82), before the extent and the keys
        if (periodicBox > 0) {
            doBoxWrapping(p, periodicBox);
        }
        DomainExtent e = DomainExtent.find(c, p);
        e.keys(p, n, keys);
        TopTree t = TopTree.determine(c, keys, n, totNumPart);
        LeafCosts costs = LeafCosts.sum(c, t, p, n, keys);
        LoadBalance.Split s = LoadBalance.split(costs, nTask, maxLoad, maxLoadSph);
        Stats st = statistics(t.numLeaves(), costs, s, nTask);

        // list and listGas become the post-exchange counts (updated in place, identically on every rank). On one
        // rank nothing moves (C: sumtogo = 0, domain.c:247-250) and the call is a no-op.
        long[] moved = ParticleExchange.run(c, p, keys, t, s, list, listGas, bunchSize, maxPart, maxPartSph,
                exchangeBuffers);
        if (timers != null) {
            timers.stop(CpuTimers.Category.DOMAIN, t0);
        }

        long t1 = CpuTimers.start();
        PeanoOrder.reorder(p, p.count(), keys);
        if (timers != null) {
            timers.stop(CpuTimers.Category.PEANO, t1);
        }

        extent = e;
        topTree = t;
        split = s;
        listNumPart = list;
        listNumGas = listGas;
        exchanged = moved;
        stats = st;
    }

    /**
     * {@code do_box_wrapping} (predict.c:103-132): maps every coordinate of the local particles into
     * {@code [0, boxSize)}. The order of the two loops matters: a tiny negative value rounds to {@code boxSize} in the
     * first one, and the second one turns it into 0.
     */
    private static void doBoxWrapping(Particles p, double boxSize) {
        double[] pos = p.pos();
        int n = 3 * p.count();
        for (int k = 0; k < n; k++) {
            while (pos[k] < 0) {
                pos[k] += boxSize;
            }
            while (pos[k] >= boxSize) {
                pos[k] -= boxSize;
            }
        }
    }

    /**
     * The statistics block of domain.c:226-245. {@code list_load} is the split's load; {@code list_work} is rebuilt
     * as in the first loop of {@code domain_shiftSplit} (domain.c:452-456), summing the leaf work per task in leaf
     * order. C keeps updating its {@code list_work} incrementally while shifting leaves, so the two may differ in
     * the last bits; the printed {@code %g} values do not depend on it.
     */
    private static Stats statistics(int numLeaves, LeafCosts costs, LoadBalance.Split s, int nTask) {
        double[] listWork = new double[nTask];
        double[] work = costs.work();
        int[] leafTask = s.leafTask();
        for (int i = 0; i < numLeaves; i++) {
            listWork[leafTask[i]] += work[i];
        }
        long[] listLoad = s.load();

        long sumload = 0;
        long maxload = 0; // C: a local int (domain.c:159); list_load never exceeds MaxPart, an int
        double sumwork = 0;
        double maxwork = 0;
        for (int i = 0; i < nTask; i++) {
            sumload += listLoad[i];
            sumwork += listWork[i];
            if (listLoad[i] > maxload) {
                maxload = listLoad[i];
            }
            if (listWork[i] > maxwork) {
                maxwork = listWork[i];
            }
        }
        return new Stats(numLeaves, maxwork / (sumwork / nTask), maxload / (((double) sumload) / nTask));
    }

    /** Writes the extent, the top tree and the split of the last decomposition. Local. */
    public void writeState(DataOutput out) throws IOException {
        requireDecomposed();
        extent.writeState(out);
        topTree.writeState(out);
        split.writeState(out);
    }

    /** Reads what {@link #writeState} wrote. Local. */
    public static State readState(DataInput in, int nTask) throws IOException {
        DomainExtent e = DomainExtent.readState(in);
        TopTree t = TopTree.readState(in);
        return new State(e, t, LoadBalance.Split.readState(in, t.numLeaves(), nTask));
    }

    /**
     * Makes {@code s} the last decomposition, as after {@link #decompose} in the run that saved it, except that its
     * statistics, counts and keys are not available. Local.
     */
    public void restore(State s) {
        extent = s.extent();
        topTree = s.topTree();
        split = s.split();
        listNumPart = null;
        listNumGas = null;
        exchanged = null;
        stats = null;
    }

    private void requireDecomposed() {
        if (split == null) {
            throw new IllegalStateException("decompose() has not been called yet");
        }
    }

    /** The keys and the statistics exist only after a decomposition of this run, not after {@link #restore}. */
    private void requireDecomposedHere() {
        requireDecomposed();
        if (stats == null) {
            throw new IllegalStateException("no decomposition since the run was resumed");
        }
    }

    /** Global extent of the last decomposition. */
    public DomainExtent extent() {
        requireDecomposed();
        return extent;
    }

    /** Global top tree of the last decomposition, identical on every rank. */
    public TopTree topTree() {
        requireDecomposed();
        return topTree;
    }

    /** Leaf-to-task assignment of the last decomposition, identical on every rank. */
    public LoadBalance.Split split() {
        requireDecomposed();
        return split;
    }

    /** Number of particles of every rank after the exchange ({@code list_NumPart}); a copy. */
    public int[] listNumPart() {
        requireDecomposedHere();
        return listNumPart.clone();
    }

    /** Number of gas particles of every rank after the exchange ({@code list_N_gas}); a copy. */
    public int[] listNumGas() {
        requireDecomposedHere();
        return listNumGas.clone();
    }

    /**
     * Peano-Hilbert keys of the local particles: the live array of length {@link #maxPart()}, whose first
     * {@code p.count()} entries are sorted and aligned with the particles after {@link #decompose}. It is
     * overwritten by the next decomposition.
     */
    public long[] keys() {
        requireDecomposedHere();
        return keys;
    }

    /**
     * Particles still to move at the start of every exchange sweep ({@code sumtogo}, printed by C as
     * {@code exchange of ... particles}); element 0 is the total moved; empty if nothing moved. A copy.
     */
    public long[] exchanged() {
        requireDecomposedHere();
        return exchanged.clone();
    }

    /** Statistics of the last decomposition, identical on every rank. */
    public Stats stats() {
        requireDecomposedHere();
        return stats;
    }

    /**
     * The text C's task 0 prints for the last decomposition (domain.c:85, 811, 243-244, 254-255, 124), with the
     * {@code %g} values formatted as C does:
     *
     * <pre>
     * domain decomposition...
     * NTopleaves= 428
     * work-load balance=1.01013   memory-balance=1.01013
     * exchange of 0000045989 particles
     * domain decomposition done.
     * </pre>
     *
     * <p>Both framing lines end with a space, as in C. There is one {@code exchange of} line per exchange sweep
     * and none if no particle moved. The Peano-Hilbert messages of {@code peano_hilbert_order} are not included.
     */
    public String statsMessage() {
        requireDecomposedHere();
        StringBuilder sb = new StringBuilder();
        sb.append("domain decomposition... \n");
        sb.append("NTopleaves= ").append(stats.numTopLeaves()).append('\n');
        sb.append("work-load balance=").append(Parameters.formatG(stats.workLoadBalance()))
                .append("   memory-balance=").append(Parameters.formatG(stats.memoryBalance())).append('\n');
        for (long s : exchanged) {
            // C: printf("exchange of %d%09d particles\n", (int) (sumtogo / 1000000000), (int) (sumtogo % 1000000000))
            sb.append(String.format(Locale.ROOT, "exchange of %d%09d particles\n", s / 1_000_000_000L,
                    s % 1_000_000_000L));
        }
        sb.append("domain decomposition done. \n");
        return sb.toString();
    }
}
