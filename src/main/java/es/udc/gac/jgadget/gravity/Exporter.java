// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (gravtree.c: gravity_tree), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;

/**
 * The export/import state machine of Gadget-2's {@code gravity_tree} (gravtree.c:75-280), shared
 * by every computation that walks the tree for local particles and ships the particles whose walk
 * reached top leaves of other ranks ({@code gravity_tree}, {@code compute_potential}). What is
 * evaluated is a {@link Kernel}; this class owns the rounds, the levels, the {@code ngrp} groups,
 * the buffers and the timings.
 *
 * <p>One {@link #run} is a sequence of rounds ({@code iter}). In each round every rank walks its
 * selected particles from where the previous round stopped while fewer than
 * {@code bunchSize - NTask} exports are queued, so all exports of a particle land in the same round.
 * The exports are grouped by destination rank (a stable counting sort: the order is the total
 * order (task, export index)), the per-pair counts are gathered, and the pairs {@code (r, r ^ ngrp)}
 * exchange requests for {@code ngrp = level, level+1, ...} as long as no rank's import buffer would
 * overflow (the decision only uses the gathered counts, so it is the same on every rank). The
 * imported particles are evaluated, a barrier measures the imbalance, the results travel back over
 * the same {@code ngrp} range and are added to the local particles; the next level starts at the
 * first {@code ngrp} that did not fit. A rank's local partial result is thus complete before any
 * remote one is added, and remote results arrive in ascending {@code ngrp}, independently of the
 * buffer size.
 *
 * <p>All buffers are allocated in the constructor: the C union {@code CommBuffer} becomes four
 * separate {@code byte[]} record areas (requests out and in, results out and in), sized by the
 * kernel's request and result record bytes, and three {@code int[]} tables. A run does not
 * allocate.
 */
public final class Exporter {

    /**
     * What is evaluated for one particle. Implementations keep their own scratch so that no call
     * allocates.
     */
    public interface Kernel {

        /** Whether local particle {@code i} takes part in this run (C: it is active). */
        boolean selected(int i);

        /**
         * Evaluates local particle {@code i} on this rank's tree (mode 0), stores its local partial
         * result and sets {@code exportFlag[task]} for every rank it must be exported to. The flags
         * arrive cleared.
         *
         * @return the cost (number of interactions)
         */
        double evaluateLocal(int i, boolean[] exportFlag);

        /** Writes the export record of local particle {@code i} at {@code b[off..]}. */
        void packRequest(int i, byte[] b, int off);

        /**
         * Evaluates the imported record at {@code in[inOff..]} on this rank's tree (mode 1) and
         * writes the result record at {@code out[outOff..]}.
         *
         * @return the cost (number of interactions)
         */
        double evaluateImported(byte[] in, int inOff, byte[] out, int outOff);

        /** Adds the result record at {@code b[off..]} to local particle {@code i}. */
        void addResult(int i, byte[] b, int off);
    }

    private final Communicator c;
    private final int nTask;
    private final int rank;
    /** Smallest {@code p} with {@code NTask <= 2^p} ({@code PTask}). */
    private final int pTask;
    private final int bunchSize;
    /** Bytes of one request record. */
    private final int req;
    /** Bytes of one result record. */
    private final int res;

    /** Requests of this rank sorted by destination ({@code GravDataIn}). */
    private final byte[] requestOut;
    /** Requests imported from the partners of the current level ({@code GravDataGet}). */
    private final byte[] requestIn;
    /** Results of the imported requests ({@code GravDataResult}). */
    private final byte[] resultOut;
    /** Results of this rank's requests, at the request's position ({@code GravDataOut}). */
    private final byte[] resultIn;
    /** Destination rank of each export, in export order. */
    private final int[] exportTask;
    /** Local particle of each export, in export order. */
    private final int[] exportIndex;
    /** Local particle of each sorted request ({@code GravDataIndexTable[].Index}). */
    private final int[] sortedIndex;

    private final boolean[] exportFlag;
    private final int[] nsendLocal;
    /** {@code nsend[a * NTask + b]}: number of requests from rank a to rank b in this round. */
    private final int[] nsend;
    private final int[] noffset;
    private final int[] nbuffer;
    private final int[] cursor;
    private final int[] one = new int[1];
    private final int[] perRank;

    private long nTotal;
    private int nExport;
    private int iterations;
    private int levels;
    private double interactions;
    private double walkSeconds;
    private double commSeconds;
    private double imbalanceSeconds;

    /**
     * Buffers of {@link ExportCodec#RECORD_BYTES}-byte requests and results (gravity and potential).
     *
     * @param bunchSize number of export records the buffers hold ({@code BunchSizeForce})
     * @throws IllegalArgumentException if {@code bunchSize <= NTask}
     */
    public Exporter(Communicator c, int bunchSize) {
        this(c, bunchSize, ExportCodec.RECORD_BYTES, ExportCodec.RECORD_BYTES);
    }

    /**
     * @param bunchSize number of export records the buffers hold ({@code BunchSizeForce},
     *     {@code BunchSizeDensity}, {@code BunchSizeHydro})
     * @param requestBytes bytes of one request record (C {@code *_data_in})
     * @param resultBytes bytes of one result record (C {@code *_data_out})
     * @throws IllegalArgumentException if {@code bunchSize <= NTask} (no particle could ever be
     *     queued), if a record size is not positive or if the buffers would exceed an array (the
     *     same on every rank for the same parameters)
     */
    public Exporter(Communicator c, int bunchSize, int requestBytes, int resultBytes) {
        this.c = c;
        this.nTask = c.size();
        this.rank = c.rank();
        if (requestBytes <= 0 || resultBytes <= 0) {
            throw new IllegalArgumentException("record sizes must be positive: " + requestBytes + ", " + resultBytes);
        }
        if (bunchSize <= nTask || bunchSize > Integer.MAX_VALUE / Math.max(requestBytes, resultBytes)) {
            throw new IllegalArgumentException("export buffer of " + bunchSize + " records with " + nTask
                    + " ranks: it must hold more than NTask records and fit in an array");
        }
        this.req = requestBytes;
        this.res = resultBytes;
        int p = 0;
        while ((1 << p) < nTask) {
            p++;
        }
        this.pTask = p;
        this.bunchSize = bunchSize;
        this.requestOut = new byte[bunchSize * req];
        this.requestIn = new byte[bunchSize * req];
        this.resultOut = new byte[bunchSize * res];
        this.resultIn = new byte[bunchSize * res];
        this.exportTask = new int[bunchSize];
        this.exportIndex = new int[bunchSize];
        this.sortedIndex = new int[bunchSize];
        this.exportFlag = new boolean[nTask];
        this.nsendLocal = new int[nTask];
        this.nsend = new int[nTask * nTask];
        this.noffset = new int[nTask];
        this.nbuffer = new int[nTask];
        this.cursor = new int[nTask];
        this.perRank = new int[nTask];
    }

    /**
     * Evaluates every selected particle among the first {@code numPart} local ones, with export
     * and import ({@code gravity_tree} from the {@code Allgather} of the counts to the end of the
     * rounds). Collective: every rank must call it, with or without selected particles.
     *
     * @param tagA message tag of the requests
     * @param tagB message tag of the results
     * @throws RankLocalException if a partner sends a message of an unexpected size
     */
    public void run(int numPart, Kernel k, int tagA, int tagB) {
        nExport = 0;
        iterations = 0;
        levels = 0;
        interactions = 0;
        walkSeconds = 0;
        commSeconds = 0;
        imbalanceSeconds = 0;

        int selected = 0;
        for (int i = 0; i < numPart; i++) {
            if (k.selected(i)) {
                selected++;
            }
        }
        one[0] = selected;
        c.allgather(one, 1, perRank);
        long ntot = 0;
        for (int j = 0; j < nTask; j++) {
            ntot += perRank[j];
        }
        nTotal = ntot;

        final int groups = 1 << pTask;
        int i = 0; // begin with this index
        long ntotleft = ntot; // particles left for all tasks together
        while (ntotleft > 0) {
            iterations++;
            for (int j = 0; j < nTask; j++) {
                nsendLocal[j] = 0;
            }

            // Local particles and the export list.
            double tstart = c.wtime();
            int nexport = 0;
            int ndone = 0;
            for (; i < numPart && nexport < bunchSize - nTask; i++) {
                if (!k.selected(i)) {
                    continue;
                }
                ndone++;
                for (int j = 0; j < nTask; j++) {
                    exportFlag[j] = false;
                }
                interactions += k.evaluateLocal(i, exportFlag);
                for (int j = 0; j < nTask; j++) {
                    if (exportFlag[j]) {
                        exportTask[nexport] = j;
                        exportIndex[nexport] = i;
                        nexport++;
                        nsendLocal[j]++;
                    }
                }
            }
            nExport += nexport;
            walkSeconds += c.wtime() - tstart;

            // Sort by destination (stable: the order of the C qsort is irrelevant within a task,
            // since every result returns to its particle through the same table).
            noffset[0] = 0;
            for (int j = 1; j < nTask; j++) {
                noffset[j] = noffset[j - 1] + nsendLocal[j - 1];
            }
            System.arraycopy(noffset, 0, cursor, 0, nTask);
            for (int e = 0; e < nexport; e++) {
                int place = cursor[exportTask[e]]++;
                sortedIndex[place] = exportIndex[e];
                k.packRequest(exportIndex[e], requestOut, place * req);
            }

            tstart = c.wtime();
            c.allgather(nsendLocal, nTask, nsend);
            imbalanceSeconds += c.wtime() - tstart;

            // The particles that need to be exported.
            for (int level = 1; level < groups; level++) {
                levels++;
                tstart = c.wtime();
                clearBuffers();
                int ngrp;
                for (ngrp = level; ngrp < groups; ngrp++) {
                    if (!fits(ngrp)) {
                        break;
                    }
                    int recvTask = rank ^ ngrp;
                    if (recvTask < nTask && (nsend[rank * nTask + recvTask] > 0
                            || nsend[recvTask * nTask + rank] > 0)) {
                        // get the particles
                        int expected = nsend[recvTask * nTask + rank] * req;
                        int got = c.sendrecv(requestOut, noffset[recvTask] * req, nsendLocal[recvTask] * req,
                                recvTask, tagA, requestIn, nbuffer[rank] * req, expected, recvTask, tagA);
                        checkSize(got, expected, recvTask, "requests");
                    }
                    advance(ngrp);
                }
                commSeconds += c.wtime() - tstart;

                tstart = c.wtime();
                for (int j = 0; j < nbuffer[rank]; j++) {
                    interactions += k.evaluateImported(requestIn, j * req, resultOut, j * res);
                }
                walkSeconds += c.wtime() - tstart;

                tstart = c.wtime();
                c.barrier();
                imbalanceSeconds += c.wtime() - tstart;

                // get the results
                tstart = c.wtime();
                clearBuffers();
                for (ngrp = level; ngrp < groups; ngrp++) {
                    if (!fits(ngrp)) {
                        break;
                    }
                    int recvTask = rank ^ ngrp;
                    if (recvTask < nTask && (nsend[rank * nTask + recvTask] > 0
                            || nsend[recvTask * nTask + rank] > 0)) {
                        int expected = nsendLocal[recvTask] * res;
                        int got = c.sendrecv(resultOut, nbuffer[rank] * res, nsend[recvTask * nTask + rank] * res,
                                recvTask, tagB, resultIn, noffset[recvTask] * res, expected, recvTask, tagB);
                        checkSize(got, expected, recvTask, "results");
                        // add the results to the particles
                        for (int j = 0; j < nsendLocal[recvTask]; j++) {
                            int place = noffset[recvTask] + j;
                            k.addResult(sortedIndex[place], resultIn, place * res);
                        }
                    }
                    advance(ngrp);
                }
                commSeconds += c.wtime() - tstart;

                level = ngrp - 1;
            }

            one[0] = ndone;
            c.allgather(one, 1, perRank);
            for (int j = 0; j < nTask; j++) {
                ntotleft -= perRank[j];
            }
        }
    }

    private void clearBuffers() {
        for (int j = 0; j < nTask; j++) {
            nbuffer[j] = 0;
        }
    }

    /**
     * Whether group {@code ngrp} still fits in every rank's import buffer: {@code maxfill} over
     * the ranks {@code j} whose partner {@code j ^ ngrp} exists (the same on every rank).
     */
    private boolean fits(int ngrp) {
        int maxfill = 0;
        for (int j = 0; j < nTask; j++) {
            if ((j ^ ngrp) < nTask) {
                int fill = nbuffer[j] + nsend[(j ^ ngrp) * nTask + j];
                if (maxfill < fill) {
                    maxfill = fill;
                }
            }
        }
        return maxfill < bunchSize;
    }

    private void advance(int ngrp) {
        for (int j = 0; j < nTask; j++) {
            if ((j ^ ngrp) < nTask) {
                nbuffer[j] += nsend[(j ^ ngrp) * nTask + j];
            }
        }
    }

    private static void checkSize(int got, int expected, int partner, String what) {
        if (got != expected) {
            throw new RankLocalException("rank " + partner + " sent " + got + " bytes of " + what + ", "
                    + expected + " expected");
        }
    }

    /** Global number of selected particles of the last run ({@code ntot}). */
    public long nTotal() {
        return nTotal;
    }

    /** Exports queued by this rank in the last run ({@code nexportsum}). */
    public int nExport() {
        return nExport;
    }

    /** Rounds of the last run ({@code iter}); the same on every rank. */
    public int iterations() {
        return iterations;
    }

    /** Levels of the last run, summed over its rounds; the same on every rank. */
    public int levels() {
        return levels;
    }

    /** Cost of the local and imported evaluations of this rank in the last run ({@code costtotal}). */
    public double interactions() {
        return interactions;
    }

    /** Seconds in local and imported evaluations ({@code timetree}). */
    public double walkSeconds() {
        return walkSeconds;
    }

    /** Seconds in the two exchange phases ({@code timecommsumm}). */
    public double commSeconds() {
        return commSeconds;
    }

    /** Seconds in the count gather and the barrier ({@code timeimbalance}). */
    public double imbalanceSeconds() {
        return imbalanceSeconds;
    }
}
