// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (gravtree.c: gravity_tree; density.c: density; hydra.c: hydro_force), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * {@link Exporter} with request and result records of different sizes, on a toy kernel whose
 * every byte is a function of the particle (and, for results, of the evaluating rank).
 */
class ExporterRecordSizeTest {

    /** What one rank saw: the failures and the round/level counts of its run. */
    private record RankOut(List<String> failures, int iterations, int levels) {}

    private static final int ID_STRIDE = 1000;

    private static int count(int rank) {
        return 5 + 3 * rank;
    }

    private static int id(int rank, int i) {
        return rank * ID_STRIDE + i;
    }

    private static boolean selected(int i) {
        return i % 4 != 3;
    }

    /**
     * Whether particle {@code id} of rank {@code id / ID_STRIDE} is exported to rank {@code t}:
     * even particles only to rank 0 (rank 0's to rank 1), so that the imports pile up on one rank
     * and the {@code ngrp} groups must be split over several levels; odd ones to a mixed subset.
     */
    private static boolean exportsTo(int id, int t) {
        int own = id / ID_STRIDE;
        if (t == own) {
            return false;
        }
        if (id % 2 == 0) {
            return t == (own == 0 ? 1 : 0);
        }
        return (id + t) % 3 != 0;
    }

    private static byte requestByte(int id, int j) {
        return (byte) (id * 31 + j * 7 + 1);
    }

    private static byte resultByte(int id, int evaluator, int j) {
        return (byte) (id * 13 + evaluator * 101 + j * 3 + 5);
    }

    private static void putInt(byte[] b, int off, int v) {
        b[off] = (byte) (v >>> 24);
        b[off + 1] = (byte) (v >>> 16);
        b[off + 2] = (byte) (v >>> 8);
        b[off + 3] = (byte) v;
    }

    private static int getInt(byte[] b, int off) {
        return ((b[off] & 0xff) << 24) | ((b[off + 1] & 0xff) << 16) | ((b[off + 2] & 0xff) << 8) | (b[off + 3] & 0xff);
    }

    /** Toy kernel: records filled byte by byte; failures are collected, never thrown. */
    private static final class ToyKernel implements Exporter.Kernel {
        private final int rank;
        private final int nTask;
        private final int req;
        private final int res;
        private final List<String> failures = new ArrayList<>();
        /** {@code answers[i * nTask + t]}: results of rank t added to local particle i. */
        private final int[] answers;
        private final boolean[] local;

        ToyKernel(int rank, int nTask, int req, int res) {
            this.rank = rank;
            this.nTask = nTask;
            this.req = req;
            this.res = res;
            this.answers = new int[count(rank) * nTask];
            this.local = new boolean[count(rank)];
        }

        @Override
        public boolean selected(int i) {
            return ExporterRecordSizeTest.selected(i);
        }

        @Override
        public double evaluateLocal(int i, boolean[] exportFlag) {
            if (local[i]) {
                failures.add("particle " + i + " evaluated locally twice");
            }
            local[i] = true;
            for (int t = 0; t < nTask; t++) {
                exportFlag[t] = exportsTo(id(rank, i), t);
            }
            return 1;
        }

        @Override
        public void packRequest(int i, byte[] b, int off) {
            if (off % req != 0) {
                failures.add("request packed at offset " + off + ", not a multiple of " + req);
            }
            int id = id(rank, i);
            putInt(b, off, id);
            for (int j = 4; j < req; j++) {
                b[off + j] = requestByte(id, j);
            }
        }

        @Override
        public double evaluateImported(byte[] in, int inOff, byte[] out, int outOff) {
            if (inOff % req != 0 || outOff % res != 0 || inOff / req != outOff / res) {
                failures.add("imported request at " + inOff + " answered at " + outOff);
            }
            int id = getInt(in, inOff);
            for (int j = 4; j < req; j++) {
                if (in[inOff + j] != requestByte(id, j)) {
                    failures.add("request of id " + id + " corrupt at byte " + j);
                    break;
                }
            }
            if (!exportsTo(id, rank)) {
                failures.add("rank " + rank + " got id " + id + ", which is not exported to it");
            }
            putInt(out, outOff, id);
            putInt(out, outOff + 4, rank);
            for (int j = 8; j < res; j++) {
                out[outOff + j] = resultByte(id, rank, j);
            }
            return 1;
        }

        @Override
        public void addResult(int i, byte[] b, int off) {
            if (off % res != 0) {
                failures.add("result added from offset " + off + ", not a multiple of " + res);
            }
            int id = getInt(b, off);
            int evaluator = getInt(b, off + 4);
            if (id != id(rank, i) || evaluator < 0 || evaluator >= nTask) {
                failures.add("particle " + id(rank, i) + " got the result of id " + id + " from " + evaluator);
                return;
            }
            for (int j = 8; j < res; j++) {
                if (b[off + j] != resultByte(id, evaluator, j)) {
                    failures.add("result of id " + id + " from " + evaluator + " corrupt at byte " + j);
                    break;
                }
            }
            answers[i * nTask + evaluator]++;
        }

        /** Checks that every selected particle got exactly one result from each rank it flagged. */
        void checkComplete() {
            for (int i = 0; i < count(rank); i++) {
                boolean sel = ExporterRecordSizeTest.selected(i);
                if (local[i] != sel) {
                    failures.add("particle " + i + " local evaluation " + local[i] + ", selected " + sel);
                }
                for (int t = 0; t < nTask; t++) {
                    int expected = sel && exportsTo(id(rank, i), t) ? 1 : 0;
                    if (answers[i * nTask + t] != expected) {
                        failures.add("id " + id(rank, i) + " got " + answers[i * nTask + t] + " results from rank "
                                + t + ", " + expected + " expected");
                    }
                }
            }
        }
    }

    private static List<RankOut> run(int np, int bunchSize, int req, int res) {
        return ThreadCommunicator.map(np, c -> {
            Exporter e = new Exporter(c, bunchSize, req, res);
            ToyKernel k = new ToyKernel(c.rank(), c.size(), req, res);
            e.run(count(c.rank()), k, 11, 12);
            k.checkComplete();
            return new RankOut(k.failures, e.iterations(), e.levels());
        });
    }

    /**
     * Runs the toy kernel and checks every rank's records.
     *
     * @param minRounds lower bound on the rounds
     * @param splitLevels whether some round must need more than one level
     */
    private static void assertRoundTrip(int np, int bunchSize, int req, int res, int minRounds, boolean splitLevels) {
        List<RankOut> outs = run(np, bunchSize, req, res);
        for (int r = 0; r < np; r++) {
            assertEquals(List.of(), outs.get(r).failures(), "rank " + r);
            assertEquals(outs.get(0).iterations(), outs.get(r).iterations());
            assertEquals(outs.get(0).levels(), outs.get(r).levels());
        }
        RankOut o = outs.get(0);
        assertTrue(o.iterations() >= minRounds, "rounds: " + o.iterations());
        if (splitLevels) {
            assertTrue(o.levels() > o.iterations(), "levels " + o.levels() + " in " + o.iterations() + " rounds");
        }
    }

    @Test
    void densitySizedRecordsRoundTrip() {
        assertRoundTrip(4, 4 + 3, 64, 56, 3, true);
        assertRoundTrip(4, 1000, 64, 56, 1, false);
    }

    @Test
    void hydroSizedRecordsAtNp3() {
        assertRoundTrip(3, 3 + 3, 112, 40, 3, false);
        assertRoundTrip(3, 8, 112, 40, 2, true);
        assertRoundTrip(3, 1000, 112, 40, 1, false);
    }

    @Test
    void asymmetricSizesDoNotOverlap() {
        assertRoundTrip(4, 4 + 3, 112, 40, 3, true);
        assertRoundTrip(4, 4 + 3, 40, 112, 3, true);
        assertRoundTrip(2, 2 + 1, 112, 40, 3, false);
    }

    @Test
    void overflowGuardUsesTheLargerRecord() {
        ThreadCommunicator.run(1, (Communicator c) -> {
            int tooMany = Integer.MAX_VALUE / 112 + 1;
            assertThrows(IllegalArgumentException.class, () -> new Exporter(c, tooMany, 112, 40));
            assertThrows(IllegalArgumentException.class, () -> new Exporter(c, tooMany, 40, 112));
            assertThrows(IllegalArgumentException.class, () -> new Exporter(c, 1, 64, 56));
        });
    }
}
