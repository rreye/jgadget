// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_sumCost, domain_findSplit, domain_shiftSplit; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Assignment of the top-tree leaves to ranks: a recursive bisection that balances particle counts
 * ({@code domain_findSplit}, domain.c:327-436) followed by boundary shifts that improve the work balance
 * ({@code domain_shiftSplit}, domain.c:447-524).
 *
 * <p>Every rank gets a contiguous run of leaves {@code startList[t]..endList[t]} in Peano order. After
 * {@code shiftSplit} a rank may hold no leaf at all; then {@code endList[t] == startList[t] - 1}, as in C.
 *
 * <p>Gas is balanced as in C: no rank may hold more than {@code maxloadsph} gas particles
 * ({@code DomainCountSph}, {@code list_loadsph}, domain.c:388-393, 472, 499).
 */
public final class LoadBalance {

    /** Gadget-2 {@code REDUC_FAC} (domain.c:30). */
    static final double REDUC_FAC = 0.98;

    private LoadBalance() {}

    /**
     * Result of the load balancing.
     *
     * @param leafTask  rank of every leaf ({@code DomainTask})
     * @param startList first leaf of every rank ({@code DomainStartList})
     * @param endList   last leaf of every rank, inclusive ({@code DomainEndList}); {@code startList[t] - 1} for a
     *                  rank without leaves
     * @param load      particle count of every rank ({@code list_load})
     * @param loadSph   gas particle count of every rank ({@code list_loadsph})
     */
    public record Split(int[] leafTask, int[] startList, int[] endList, long[] load, long[] loadSph) {

        /** A split without gas: {@code loadSph} is all zero. */
        public Split(int[] leafTask, int[] startList, int[] endList, long[] load) {
            this(leafTask, startList, endList, load, new long[startList.length]);
        }

        /**
         * Writes the assignment ({@code DomainTask}, {@code DomainStartList}, {@code DomainEndList}). The loads only
         * serve the statistics of the decomposition that found them and are not saved.
         */
        void writeState(DataOutput out) throws IOException {
            out.writeInt(leafTask.length);
            out.writeInt(startList.length);
            StateIo.writeInts(out, leafTask, leafTask.length);
            StateIo.writeInts(out, startList, startList.length);
            StateIo.writeInts(out, endList, endList.length);
        }

        /** Reads what {@link #writeState} wrote; the loads are 0. */
        static Split readState(DataInput in, int numLeaves, int nTask) throws IOException {
            int leaves = in.readInt();
            int tasks = in.readInt();
            if (leaves != numLeaves || tasks != nTask) {
                throw new IOException("damaged domain: " + leaves + " leaves on " + tasks + " tasks, not " + numLeaves
                        + " on " + nTask);
            }
            Split s = new Split(new int[leaves], new int[tasks], new int[tasks], new long[tasks]);
            StateIo.readInts(in, s.leafTask, leaves);
            StateIo.readInts(in, s.startList, tasks);
            StateIo.readInts(in, s.endList, tasks);
            return s;
        }
    }

    /**
     * Maximum particle load of one rank: C {@code maxload = All.MaxPart * REDUC_FAC} (domain.c:108), an
     * {@code int * double} product stored in the static {@code long long maxload} (domain.c:45), i.e.
     * truncated toward zero. (The local {@code int maxload} of domain.c:159 shadows it only in the
     * statistics print.)
     */
    public static long maxLoad(int maxPart) {
        return (long) (maxPart * REDUC_FAC);
    }

    /**
     * Maximum gas load of one rank: C {@code maxloadsph = All.MaxPartSph * REDUC_FAC} (domain.c:109), truncated
     * into the static {@code long long maxloadsph} as {@link #maxLoad}. Without gas C's {@code MaxPartSph} is 0,
     * so this is 0 and every gas test of the split is {@code 0 > 0}.
     */
    public static long maxLoadSph(int maxPartSph) {
        return (long) (maxPartSph * REDUC_FAC);
    }

    /**
     * {@link #split(LeafCosts, int, long, long)} without a gas limit ({@code maxLoadSph = Long.MAX_VALUE}); for
     * callers without gas.
     */
    public static Split split(LeafCosts costs, int nTask, long maxLoad) {
        return split(costs, nTask, maxLoad, Long.MAX_VALUE);
    }

    /**
     * Splits the leaves over {@code nTask} ranks ({@code domain_findSplit(0, NTask, 0, NTopleaves - 1)}, then
     * {@code domain_shiftSplit}). The result is identical on every rank if the costs are.
     *
     * @param maxLoad    {@code maxload}, see {@link #maxLoad}
     * @param maxLoadSph {@code maxloadsph}, see {@link #maxLoadSph}; {@code Long.MAX_VALUE} for no gas limit
     * @throws IllegalStateException    if no split keeps every rank within {@code maxLoad} and {@code maxLoadSph}
     *                                  (C: {@code endrun(0)}, domain.c:212-218)
     * @throws IllegalArgumentException if {@code nTask < 1} or there are fewer leaves than ranks (C would read
     *                                  past {@code NTopleaves} then)
     */
    public static Split split(LeafCosts costs, int nTask, long maxLoad, long maxLoadSph) {
        Split s = findSplit(costs, nTask, maxLoad, maxLoadSph);
        shiftSplit(costs, nTask, maxLoad, maxLoadSph, s);
        return s;
    }

    /** Only the count-balancing bisection ({@code domain_findSplit}), without a gas limit; for tests. */
    static Split findSplit(LeafCosts costs, int nTask, long maxLoad) {
        return findSplit(costs, nTask, maxLoad, Long.MAX_VALUE);
    }

    private static Split findSplit(LeafCosts costs, int nTask, long maxLoad, long maxLoadSph) {
        int nLeaves = costs.numLeaves();
        if (nTask < 1) {
            throw new IllegalArgumentException("nTask must be positive: " + nTask);
        }
        if (nLeaves < nTask) {
            throw new IllegalArgumentException("fewer leaves (" + nLeaves + ") than tasks (" + nTask + ")");
        }
        Split s = new Split(new int[nLeaves], new int[nTask], new int[nTask], new long[nTask], new long[nTask]);
        if (findSplit(costs, maxLoad, maxLoadSph, s, 0, nTask, 0, nLeaves - 1) != 0) {
            throw new IllegalStateException("No domain decomposition that stays within memory bounds is possible.");
        }
        return s;
    }

    /** C {@code dmax} (macro-free function in Gadget-2: {@code x > y ? x : y}). */
    private static double dmax(double x, double y) {
        return x > y ? x : y;
    }

    /**
     * C {@code load > max * ncpu} for {@code long long} operands that never overflow in C ({@code max} comes
     * from an {@code int}). Saturating, so that the "no gas limit" value {@code Long.MAX_VALUE} is never exceeded
     * instead of wrapping around.
     */
    private static boolean exceeds(long load, long max, int ncpu) {
        if (ncpu > 0 && max > Long.MAX_VALUE / ncpu) {
            return false; // max * ncpu > Long.MAX_VALUE >= load
        }
        return load > max * ncpu;
    }

    /**
     * domain.c:327-436. Returns 0 on success, -1 if no viable split exists. The gas sums only feed the gas test
     * and {@code list_loadsph}; the split point itself depends on the particle counts alone, as in C.
     */
    private static int findSplit(LeafCosts costs, long maxload, long maxloadsph, Split s, int cpustart, int ncpu,
            int first, int last) {
        int ncpuLeftOfSplit = ncpu / 2;

        long load = 0;
        long sphload = 0;
        for (int i = first; i <= last; i++) {
            load += costs.countOf(i);
            sphload += costs.countSphOf(i);
        }

        int split = first + ncpuLeftOfSplit;

        long loadLeftOfSplit = 0;
        for (int i = first; i < split; i++) {
            loadLeftOfSplit += costs.countOf(i);
        }

        // find the best split point in terms of work-load balance; the averages are long long / int
        // integer divisions converted to double for dmax (domain.c:356, 359)
        while (split < last - (ncpu - ncpuLeftOfSplit - 1) && split > 0) {
            double maxAvgLoadCurrentSplit = dmax(loadLeftOfSplit / ncpuLeftOfSplit,
                    (load - loadLeftOfSplit) / (ncpu - ncpuLeftOfSplit));

            double maxAvgLoadNewSplit = dmax((loadLeftOfSplit + costs.countOf(split)) / ncpuLeftOfSplit,
                    (load - loadLeftOfSplit - costs.countOf(split)) / (ncpu - ncpuLeftOfSplit));

            if (maxAvgLoadNewSplit <= maxAvgLoadCurrentSplit) {
                loadLeftOfSplit += costs.countOf(split);
                split++;
            } else {
                break;
            }
        }

        // check whether this solution is possible given the restrictions on the maximum load
        loadLeftOfSplit = 0;
        long sphloadLeftOfSplit = 0;
        for (int i = first; i < split; i++) {
            loadLeftOfSplit += costs.countOf(i);
            sphloadLeftOfSplit += costs.countSphOf(i);
        }

        if (loadLeftOfSplit > maxload * ncpuLeftOfSplit
                || (load - loadLeftOfSplit) > maxload * (ncpu - ncpuLeftOfSplit)) {
            return -1;
        }

        // domain.c:388-393
        if (exceeds(sphloadLeftOfSplit, maxloadsph, ncpuLeftOfSplit)
                || exceeds(sphload - sphloadLeftOfSplit, maxloadsph, ncpu - ncpuLeftOfSplit)) {
            return -1;
        }

        // C evaluates both halves, without short-circuit
        int okLeft = ncpuLeftOfSplit >= 2
                ? findSplit(costs, maxload, maxloadsph, s, cpustart, ncpuLeftOfSplit, first, split - 1) : 0;
        int okRight = (ncpu - ncpuLeftOfSplit) >= 2
                ? findSplit(costs, maxload, maxloadsph, s, cpustart + ncpuLeftOfSplit, ncpu - ncpuLeftOfSplit, split,
                        last) : 0;

        if (okLeft == 0 && okRight == 0) {
            if (ncpuLeftOfSplit == 1) {
                for (int i = first; i < split; i++) {
                    s.leafTask()[i] = cpustart;
                }
                s.load()[cpustart] = loadLeftOfSplit;
                s.loadSph()[cpustart] = sphloadLeftOfSplit;
                s.startList()[cpustart] = first;
                s.endList()[cpustart] = split - 1;
            }

            if ((ncpu - ncpuLeftOfSplit) == 1) {
                for (int i = split; i <= last; i++) {
                    s.leafTask()[i] = cpustart + ncpuLeftOfSplit;
                }
                s.load()[cpustart + ncpuLeftOfSplit] = load - loadLeftOfSplit;
                s.loadSph()[cpustart + ncpuLeftOfSplit] = sphload - sphloadLeftOfSplit;
                s.startList()[cpustart + ncpuLeftOfSplit] = split;
                s.endList()[cpustart + ncpuLeftOfSplit] = last;
            }
            return 0;
        }
        return -1;
    }

    /**
     * domain.c:447-524: moves single boundary leaves between neighbours {@code task}/{@code task+1} while the
     * larger of their works does not grow ({@code <=}, so ties move) and the receiver stays within
     * {@code maxload} and {@code maxloadsph} (domain.c:472, 499); at most {@code 10 * NTopleaves} sweeps.
     * Updates {@code s} in place. {@code list_work} is updated incrementally, exactly as in C.
     *
     * <p>One deliberate deviation from C: a move is skipped when the donor's slice is empty
     * ({@code startList > endList}). C has no such check: it then indexes the cell next to the empty slice,
     * which belongs to another task (breaking contiguity) or lies outside the leaf array
     * ({@code DomainWork[-1]} or {@code DomainWork[NTopleaves]}, undefined behaviour). This only happens when
     * both neighbours have zero work, e.g. with very few particles; every result where C stays inside the
     * donor's slice is unchanged.
     */
    private static void shiftSplit(LeafCosts costs, int nTask, long maxload, long maxloadsph, Split s) {
        int nLeaves = costs.numLeaves();
        int[] domainTask = s.leafTask();
        int[] startList = s.startList();
        int[] endList = s.endList();
        long[] listLoad = s.load();
        long[] listLoadSph = s.loadSph();
        double[] listWork = new double[nTask];

        for (int i = 0; i < nLeaves; i++) {
            listWork[domainTask[i]] += costs.workOf(i);
        }

        int iter = 0;
        int moved;
        do {
            moved = 0;
            for (int task = 0; task < nTask - 1; task++) {
                double maxw = dmax(listWork[task], listWork[task + 1]);

                if (listWork[task] < listWork[task + 1]) {
                    if (startList[task + 1] > endList[task + 1]) {
                        continue; // empty donor slice (deviation from C, see above)
                    }
                    int leaf = startList[task + 1];
                    double newmaxw = dmax(listWork[task] + costs.workOf(leaf), listWork[task + 1] - costs.workOf(leaf));
                    if (newmaxw <= maxw && listLoad[task] + costs.countOf(leaf) <= maxload) {
                        if (listLoadSph[task] + costs.countSphOf(leaf) > maxloadsph) {
                            continue;
                        }
                        // move one domain cell from right to left
                        listWork[task] += costs.workOf(leaf);
                        listLoad[task] += costs.countOf(leaf);
                        listLoadSph[task] += costs.countSphOf(leaf);
                        listWork[task + 1] -= costs.workOf(leaf);
                        listLoad[task + 1] -= costs.countOf(leaf);
                        listLoadSph[task + 1] -= costs.countSphOf(leaf);

                        domainTask[leaf] = task;
                        startList[task + 1] += 1;
                        endList[task] += 1;

                        moved++;
                    }
                } else {
                    if (endList[task] < startList[task]) {
                        continue; // empty donor slice (deviation from C, see above)
                    }
                    int leaf = endList[task];
                    double newmaxw = dmax(listWork[task] - costs.workOf(leaf), listWork[task + 1] + costs.workOf(leaf));
                    if (newmaxw <= maxw && listLoad[task + 1] + costs.countOf(leaf) <= maxload) {
                        if (listLoadSph[task + 1] + costs.countSphOf(leaf) > maxloadsph) {
                            continue;
                        }
                        // move one domain cell from left to right
                        listWork[task] -= costs.workOf(leaf);
                        listLoad[task] -= costs.countOf(leaf);
                        listLoadSph[task] -= costs.countSphOf(leaf);
                        listWork[task + 1] += costs.workOf(leaf);
                        listLoad[task + 1] += costs.countOf(leaf);
                        listLoadSph[task + 1] += costs.countSphOf(leaf);

                        domainTask[leaf] = task + 1;
                        endList[task] -= 1;
                        startList[task + 1] -= 1;

                        moved++;
                    }
                }
            }
            iter++;
        } while (moved > 0 && iter < 10 * nLeaves);
    }
}
