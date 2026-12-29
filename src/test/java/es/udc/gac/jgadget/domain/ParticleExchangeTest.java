// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class ParticleExchangeTest {

    private static final int[] NPS = {2, 3, 4, 5, 6, 8};

    /** Final state of one rank: (key, id) pairs sorted, plus the replicated listNumPart and the sweep count. */
    private record RankResult(long[][] keyId, int[] listNumPart, int sweeps) {}

    // ---------------------------------------------------------------- particle generation

    /** Global particle i: deterministic fields derived from its id, so alignment can be checked after moving. */
    private static void setParticle(Particles p, int slot, int id, Random rnd) {
        for (int k = 0; k < 3; k++) {
            p.pos()[3 * slot + k] = rnd.nextDouble();
            p.vel()[3 * slot + k] = id + 0.25 * k;
            p.gravAccel()[3 * slot + k] = -id - 0.5 * k;
            p.gravPM()[3 * slot + k] = 0.125 * id + 100.0 * k;
        }
        p.mass()[slot] = 1.0 + id;
        p.gravCost()[slot] = 2.0 * id;
        p.oldAcc()[slot] = 3.0 * id;
        p.id()[slot] = id;
        p.type()[slot] = (byte) (1 + id % 5);
        p.tiBegStep()[slot] = id;
        p.tiEndStep()[slot] = id + 7;
    }

    private static void assertFieldsMatchId(Particles p, int i) {
        assertFieldsMatchId(p, i, 1 + p.id()[i] % 5);
    }

    private static void assertFieldsMatchId(Particles p, int i, int type) {
        int id = p.id()[i];
        for (int k = 0; k < 3; k++) {
            assertEquals(id + 0.25 * k, p.vel()[3 * i + k]);
            assertEquals(-id - 0.5 * k, p.gravAccel()[3 * i + k]);
            assertEquals(0.125 * id + 100.0 * k, p.gravPM()[3 * i + k], "gravPM of id " + id);
        }
        assertEquals(1.0 + id, p.mass()[i]);
        assertEquals(2.0 * id, p.gravCost()[i]);
        assertEquals(3.0 * id, p.oldAcc()[i]);
        assertEquals(type, p.type()[i]);
        assertEquals(id, p.tiBegStep()[i]);
        assertEquals(id + 7, p.tiEndStep()[i]);
    }

    /**
     * Global set of {@code total} particles with random positions in the unit cube; particle g lives on rank
     * {@code owner[g]}. Every rank draws the same global sequence and keeps its own particles.
     */
    private static Particles scatter(Communicator c, int total, int[] owner, int capacity, long seed) {
        Particles p = Particles.allocate(capacity, 0);
        Random rnd = new Random(seed);
        int n = 0;
        for (int g = 0; g < total; g++) {
            // draw for every particle so positions do not depend on np
            Random r = new Random(rnd.nextLong());
            if (owner[g] == c.rank()) {
                setParticle(p, n++, g, r);
            }
        }
        p.setCounts(n, 0);
        return p;
    }

    private static int[] randomOwners(int total, int np, long seed) {
        Random rnd = new Random(seed);
        int[] owner = new int[total];
        for (int g = 0; g < total; g++) {
            owner[g] = rnd.nextInt(np);
        }
        return owner;
    }

    private static int[] gatherCounts(Communicator c, int n) {
        int[] list = new int[c.size()];
        c.allgather(new int[] {n}, 1, list);
        return list;
    }

    /** The real decomposition pipeline up to the split: extent, keys, top tree, leaf costs, split. */
    private static final class Domain {
        final DomainExtent extent;
        final long[] keys;
        final TopTree tree;
        final LeafCosts costs;
        final LoadBalance.Split split;

        Domain(Communicator c, Particles p, int total, int keyCapacity, int maxPartForSplit) {
            extent = DomainExtent.find(c, p);
            keys = new long[keyCapacity];
            extent.keys(p, p.count(), keys);
            tree = TopTree.determine(c, keys, p.count(), total);
            costs = LeafCosts.sum(c, tree, p, p.count(), keys);
            split = LoadBalance.split(costs, c.size(), LoadBalance.maxLoad(maxPartForSplit));
        }
    }

    private static long[][] sortedKeyId(Particles p, long[] keys) {
        int n = p.count();
        long[][] a = new long[n][];
        for (int i = 0; i < n; i++) {
            a[i] = new long[] {keys[i], p.id()[i]};
        }
        Arrays.sort(a, Comparator.<long[]>comparingLong(x -> x[0]).thenComparingLong(x -> x[1]));
        return a;
    }

    /** Runs the real pipeline and the exchange on np ranks and checks every per-rank invariant. */
    private static List<RankResult> exchangeRandom(int np, int total, int bunchSize, long seed) {
        int[] owner = randomOwners(total, np, seed);
        int maxPart = Particles.maxPart(3.0, total, np);
        return ThreadCommunicator.map(np, c -> {
            Particles p = scatter(c, total, owner, maxPart, seed);
            Domain d = new Domain(c, p, total, maxPart, maxPart);
            int[] list = gatherCounts(c, p.count());
            int sweeps = ParticleExchange.exchange(c, p, d.keys, d.tree, d.split, list, new int[np], bunchSize,
                    maxPart, 0);

            for (int i = 0; i < p.count(); i++) {
                assertEquals(d.extent.keyOf(p.pos(), i), d.keys[i], "key not aligned with particle " + i);
                assertEquals(c.rank(), d.split.leafTask()[d.tree.leafOf(d.keys[i])],
                        "rank " + c.rank() + " holds a particle of another task");
                assertFieldsMatchId(p, i);
            }
            assertArrayEquals(gatherCounts(c, p.count()), list, "listNumPart differs from the real counts");
            return new RankResult(sortedKeyId(p, d.keys), list, sweeps);
        });
    }

    private static void assertIdsArePermutation(List<RankResult> res, int total) {
        boolean[] seen = new boolean[total];
        int n = 0;
        for (RankResult r : res) {
            for (long[] ki : r.keyId) {
                int id = (int) ki[1];
                assertTrue(!seen[id], "duplicate id " + id);
                seen[id] = true;
                n++;
            }
        }
        assertEquals(total, n);
    }

    // ---------------------------------------------------------------- tests

    @Test
    void bunchSizeMatchesC() {
        // allocate.c:74-79 with DOUBLEPRECISION: 25*2^20 / (120 + 168 + 8) = 88562 (already even)
        assertEquals(88562, ParticleExchange.bunchSize(25));
        // 1*2^20 / 296 = 3542.48 -> 3542 (even); 3*2^20 / 296 = 10627.4 -> 10627 -> 10626 (made even)
        assertEquals(3542, ParticleExchange.bunchSize(1));
        assertEquals(10626, ParticleExchange.bunchSize(3));
        assertThrows(IllegalArgumentException.class, () -> ParticleExchange.bunchSize(0));
    }

    @Test
    void everyParticleEndsOnItsOwner() {
        for (int np : NPS) {
            int total = 400 * np;
            List<RankResult> res = exchangeRandom(np, total, ParticleExchange.bunchSize(25), 1000L + np);
            assertIdsArePermutation(res, total);
            for (RankResult r : res) {
                assertArrayEquals(res.get(0).listNumPart, r.listNumPart, "np=" + np);
            }
        }
    }

    /** Each particle keeps its own gravPM across an exchange and across a second, different decomposition. */
    @Test
    void exchangeCarriesGravPmWithTheParticle() {
        int np = 3;
        int total = 240;
        long seed = 4321L;
        int[] owner = randomOwners(total, np, seed);
        int maxPart = Particles.maxPart(3.0, total, np);
        List<Integer> moved = ThreadCommunicator.map(np, c -> {
            Particles p = scatter(c, total, owner, maxPart, seed);
            Domain d = new Domain(c, p, total, maxPart, maxPart);
            long[] first = ParticleExchange.run(c, p, d.keys, d.tree, d.split, gatherCounts(c, p.count()),
                    new int[np], 88562, maxPart, 0);
            assertTrue(first.length > 0 && first[0] > 0, "the first exchange must move particles");
            for (int i = 0; i < p.count(); i++) {
                assertFieldsMatchId(p, i);
            }
            // second decomposition: new positions (a function of the id), so most particles change owner again
            for (int i = 0; i < p.count(); i++) {
                Random r = new Random(7919L * p.id()[i] + 1);
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] = r.nextDouble();
                }
            }
            Domain d2 = new Domain(c, p, total, maxPart, maxPart);
            long[] second = ParticleExchange.run(c, p, d2.keys, d2.tree, d2.split, gatherCounts(c, p.count()),
                    new int[np], 88562, maxPart, 0);
            for (int i = 0; i < p.count(); i++) {
                assertFieldsMatchId(p, i);
            }
            return (int) (second.length > 0 ? second[0] : 0);
        });
        assertTrue(moved.get(0) > 0, "the second exchange must move particles too");
    }

    /** np = 4 with 3 particles: at least one rank ends empty, which must not break the exchange. */
    @Test
    void emptyRankAfterExchangeKeepsInvariants() {
        int np = 4;
        int total = 3;
        int maxPart = total; // Particles.maxPart(3.0, 3, 4) would be 0
        for (long seed : new long[] {1L, 2L, 3L}) {
            int[] owner = randomOwners(total, np, seed);
            List<long[][]> res = ThreadCommunicator.map(np, c -> {
                Particles p = scatter(c, total, owner, maxPart, seed);
                Domain d = new Domain(c, p, total, maxPart, maxPart);
                int[] list = gatherCounts(c, p.count());
                ParticleExchange.run(c, p, d.keys, d.tree, d.split, list, new int[np], 88562, maxPart, 0);
                for (int i = 0; i < p.count(); i++) {
                    assertEquals(d.extent.keyOf(p.pos(), i), d.keys[i], "key not aligned with particle " + i);
                    assertEquals(c.rank(), d.split.leafTask()[d.tree.leafOf(d.keys[i])]);
                    assertFieldsMatchId(p, i);
                }
                assertArrayEquals(gatherCounts(c, p.count()), list, "listNumPart differs from the real counts");
                return sortedKeyId(p, d.keys);
            });
            boolean anyEmpty = false;
            int n = 0;
            for (long[][] r : res) {
                anyEmpty |= r.length == 0;
                n += r.length;
            }
            assertEquals(total, n, "seed=" + seed);
            assertTrue(anyEmpty, "3 particles on 4 ranks leave a rank empty");
        }
    }

    /** run() returns sumtogo at the start of every sweep: first the number of misplaced particles, then decreasing. */
    @Test
    void runReturnsRemainingCountPerSweep() {
        int np = 4;
        int total = 240;
        long seed = 1234L;
        int[] owner = randomOwners(total, np, seed);
        int maxPart = Particles.maxPart(3.0, total, np);
        for (int bunchSize : new int[] {88562, 3}) {
            List<long[]> logs = ThreadCommunicator.map(np, c -> {
                Particles p = scatter(c, total, owner, maxPart, seed);
                Domain d = new Domain(c, p, total, maxPart, maxPart);
                int misplaced = 0;
                for (int i = 0; i < p.count(); i++) {
                    if (d.split.leafTask()[d.tree.leafOf(d.keys[i])] != c.rank()) {
                        misplaced++;
                    }
                }
                int[] all = new int[np];
                c.allgather(new int[] {misplaced}, 1, all);
                long expected = Arrays.stream(all).asLongStream().sum();
                long[] log = ParticleExchange.run(c, p, d.keys, d.tree, d.split, gatherCounts(c, p.count()),
                        new int[np], bunchSize, maxPart, 0);
                assertTrue(expected > 0);
                assertEquals(expected, log[0], "first entry is the total number of particles to move");
                return log;
            });
            for (long[] log : logs) {
                assertArrayEquals(logs.get(0), log, "log differs between ranks");
            }
            long[] log = logs.get(0);
            for (int i = 1; i < log.length; i++) {
                assertTrue(log[i] < log[i - 1] && log[i] > 0, "remaining counts must decrease: " + Arrays.toString(log));
            }
            assertEquals(bunchSize == 3, log.length > 1, "bunchSize " + bunchSize + ": " + Arrays.toString(log));
        }
    }

    @Test
    void runReturnsEmptyLogWhenNothingMoves() {
        int np = 3;
        List<long[]> logs = ThreadCommunicator.map(np, c -> {
            Particles p = scatter(c, 30, new int[30], 30, 9L); // everything on rank 0 first
            Domain d = new Domain(c, p, 30, 30, 30);
            ParticleExchange.run(c, p, d.keys, d.tree, d.split, gatherCounts(c, p.count()), new int[np], 88562,
                    30, 0);
            return ParticleExchange.run(c, p, d.keys, d.tree, d.split, gatherCounts(c, p.count()), new int[np],
                    88562, 30, 0);
        });
        for (long[] log : logs) {
            assertEquals(0, log.length);
        }
    }

    @Test
    void bunchSizeOneNeedsManyRoundsSameResult() {
        for (int np : NPS) {
            int total = 60 * np;
            long seed = 77L + np;
            List<RankResult> big = exchangeRandom(np, total, 88562, seed);
            List<RankResult> one = exchangeRandom(np, total, 1, seed);
            assertEquals(1, big.get(0).sweeps, "np=" + np + ": everything fits in one sweep");
            assertTrue(one.get(0).sweeps > 1, "np=" + np + ": bunchSize 1 must need several sweeps");
            for (int r = 0; r < np; r++) {
                assertEquals(one.get(0).sweeps, one.get(r).sweeps, "sweeps differ between ranks");
                long[][] a = big.get(r).keyId;
                long[][] b = one.get(r).keyId;
                assertEquals(a.length, b.length, "np=" + np + " rank " + r);
                for (int i = 0; i < a.length; i++) {
                    assertArrayEquals(a[i], b[i], "np=" + np + " rank " + r + " entry " + i);
                }
            }
            assertIdsArePermutation(one, total);
        }
    }

    /**
     * Equal initial loads; the real split is then skewed by hand (leaves of task 1 handed to task 0) so that
     * task 0's final load is above maxPart while every initial load fits. Every rank must throw the same
     * exception, without moving anything and without hanging.
     */
    @Test
    void overflowAbortsAllRanks() {
        for (int np : new int[] {2, 3, 4, 8}) {
            int total = 300 * np;
            int[] owner = new int[total];
            for (int g = 0; g < total; g++) {
                owner[g] = g % np; // equal initial loads, so only the final load can overflow
            }
            int capacity = Particles.maxPart(3.0, total, np);
            List<String> msgs = assertTimeoutPreemptively(Duration.ofSeconds(5),
                    () -> ThreadCommunicator.map(np, c -> {
                        Particles p = scatter(c, total, owner, capacity, 5L + np);
                        Domain d = new Domain(c, p, total, capacity, capacity);
                        int[] leafTask = d.split.leafTask().clone();
                        long load0 = d.split.load()[0];
                        for (int l = d.split.startList()[1]; load0 < total / np + 2; l++) {
                            leafTask[l] = 0;
                            load0 += d.costs.count()[l];
                        }
                        LoadBalance.Split skewed = new LoadBalance.Split(leafTask, d.split.startList(),
                                d.split.endList(), d.split.load());
                        int maxPart = (int) load0 - 1;
                        int[] list = gatherCounts(c, p.count());
                        assertTrue(Arrays.stream(list).max().getAsInt() <= maxPart,
                                "test setup: initial loads must fit, only the final one must overflow");
                        int before = p.count();
                        IllegalStateException e = assertThrows(IllegalStateException.class,
                                () -> ParticleExchange.run(c, p, d.keys, d.tree, skewed, list, new int[np], 16,
                                        maxPart, 0));
                        assertEquals(before, p.count(), "nothing must move before the decision");
                        return e.getMessage();
                    }));
            assertTrue(msgs.get(0).startsWith("Task 0 would exceed PartAllocFactor"), msgs.get(0));
            for (String m : msgs) {
                assertEquals(msgs.get(0), m, "np=" + np);
            }
        }
    }

    // ---------------------------------------------------------------- synthetic ownership

    /**
     * Synthetic set-up: a real top tree built from random keys, but a hand-made leaf assignment
     * ({@code leafTask[l] = l % np}). Keys are drawn so that each (initial rank, final owner) cell holds an
     * exact number of particles: {@code cells[from][to]}.
     */
    private static List<String> runSynthetic(int np, int[][] cells, int maxPart, int bunchSize,
            List<int[]> countsOut) {
        return ThreadCommunicator.map(np, c -> {
            Random rnd = new Random(42);
            long[] seedKeys = new long[4000];
            for (int i = 0; i < seedKeys.length; i++) {
                seedKeys[i] = (long) (rnd.nextDouble() * PeanoKey.CELLS);
            }
            // every rank builds the same tree from the same keys (np = 1 view, no communication)
            TopTree tree = TopTree.global(new long[] {0}, new int[] {seedKeys.length}, 1, seedKeys.length, np);
            int nLeaves = tree.numLeaves();
            int[] leafTask = new int[nLeaves];
            for (int l = 0; l < nLeaves; l++) {
                leafTask[l] = l % np;
            }
            LoadBalance.Split split = new LoadBalance.Split(leafTask, new int[np], new int[np], new long[np]);

            int capacity = Math.max(maxPart, 1);
            Particles p = Particles.allocate(capacity, 0);
            long[] keys = new long[capacity];
            int n = 0;
            int nextId = 0;
            Random kr = new Random(7);
            for (int from = 0; from < np; from++) {
                for (int to = 0; to < np; to++) {
                    for (int k = 0; k < cells[from][to]; k++) {
                        long key;
                        do {
                            key = (long) (kr.nextDouble() * PeanoKey.CELLS);
                        } while (leafTask[tree.leafOf(key)] != to);
                        int id = nextId++;
                        if (from == c.rank()) {
                            setParticle(p, n, id, kr);
                            keys[n] = key;
                            n++;
                        }
                    }
                }
            }
            p.setCounts(n, 0);
            int[] list = gatherCounts(c, n);
            String msg = null;
            try {
                ParticleExchange.run(c, p, keys, tree, split, list, new int[np], bunchSize, maxPart, 0);
                for (int i = 0; i < p.count(); i++) {
                    assertEquals(c.rank(), leafTask[tree.leafOf(keys[i])]);
                    assertFieldsMatchId(p, i);
                }
                assertArrayEquals(gatherCounts(c, p.count()), list);
                synchronized (countsOut) {
                    countsOut.add(new int[] {c.rank(), p.count()});
                }
            } catch (IllegalStateException e) {
                msg = e.getMessage();
            }
            return msg;
        });
    }

    @Test
    void emptyRankAndNoMovement() {
        // rank 0 empty, rank 1 holds only its own particles, rank 2 sends to everybody
        int[][] cells = {
            {0, 0, 0},
            {0, 25, 0},
            {10, 7, 13},
        };
        List<int[]> counts = new ArrayList<>();
        List<String> msgs = runSynthetic(3, cells, 100, 4, counts);
        msgs.forEach(m -> assertEquals(null, m));
        counts.sort(Comparator.comparingInt(a -> a[0]));
        assertArrayEquals(new int[] {0, 10}, counts.get(0));
        assertArrayEquals(new int[] {1, 32}, counts.get(1));
        assertArrayEquals(new int[] {2, 13}, counts.get(2));

        // nothing to move at all: no sweep
        int[][] still = {
            {5, 0, 0},
            {0, 0, 0},
            {0, 0, 9},
        };
        counts.clear();
        msgs = runSynthetic(3, still, 100, 4, counts);
        msgs.forEach(m -> assertEquals(null, m));
        counts.sort(Comparator.comparingInt(a -> a[0]));
        assertArrayEquals(new int[] {0, 5}, counts.get(0));
        assertArrayEquals(new int[] {1, 0}, counts.get(1));
        assertArrayEquals(new int[] {2, 9}, counts.get(2));
    }

    /** np = 3, 5, 6: some partners rank ^ ngrp are >= np and must be skipped; all-to-all traffic. */
    @Test
    void nonPowerOfTwoSkipsMissingPartners() {
        for (int np : new int[] {3, 5, 6}) {
            int[][] cells = new int[np][np];
            int[] fin = new int[np];
            for (int a = 0; a < np; a++) {
                for (int b = 0; b < np; b++) {
                    cells[a][b] = 1 + (3 * a + 5 * b) % 7;
                    fin[b] += cells[a][b];
                }
            }
            for (int bunch : new int[] {1, 3, 1000}) {
                List<int[]> counts = new ArrayList<>();
                List<String> msgs = runSynthetic(np, cells, 200, bunch, counts);
                msgs.forEach(m -> assertEquals(null, m));
                for (int[] rc : counts) {
                    assertEquals(fin[rc[0]], rc[1], "np=" + np + " bunch=" + bunch + " rank " + rc[0]);
                }
            }
        }
    }

    /**
     * Capacity limits force several sweeps: rank 0 is full of rank 1's particles while rank 1 holds rank 0's.
     * findExchangeNumbers lets them swap within MaxPart (send A is allowed because B sends as many back).
     */
    @Test
    void fullRanksSwapWithinMaxPart() {
        int[][] cells = {
            {2, 8},
            {8, 2},
        };
        List<int[]> counts = new ArrayList<>();
        List<String> msgs = runSynthetic(2, cells, 10, 3, counts);
        msgs.forEach(m -> assertEquals(null, m));
        counts.sort(Comparator.comparingInt(a -> a[0]));
        assertArrayEquals(new int[] {0, 10}, counts.get(0));
        assertArrayEquals(new int[] {1, 10}, counts.get(1));
    }

    /**
     * A cycle of full ranks (0 holds only 1's particles, 1 holds 2's, 2 holds 0's, all at MaxPart): every final
     * load fits, but no pair can move anything. C would loop forever in {@code while(sumtogo > 0)}; here every
     * rank detects the stalled sweep from the replicated bookkeeping and throws the same exception.
     */
    @Test
    void stalledCycleAbortsAllRanks() {
        int[][] cells = {
            {0, 6, 0},
            {0, 0, 6},
            {6, 0, 0},
        };
        List<String> msgs = assertTimeoutPreemptively(Duration.ofSeconds(5),
                () -> runSynthetic(3, cells, 6, 100, new ArrayList<>()));
        assertNotNull(msgs.get(0));
        assertTrue(msgs.get(0).contains("would exceed PartAllocFactor"), msgs.get(0));
        for (String m : msgs) {
            assertEquals(msgs.get(0), m);
        }
    }

    // ---------------------------------------------------------------- gas (sphflag = 1)

    /** Final state of one rank of a gas run; {@code error} is the IllegalStateException message, if any. */
    private record GasResult(String error, int count, int gasCount, int[] ids, int[] listNumPart, int[] listNumGas,
            long[] log) {}

    private static double[][] gasScalars(Particles p) {
        return new double[][] {p.density(), p.entropy(), p.hsml(), p.pressure(), p.dtEntropy(), p.divVel(),
            p.curlVel(), p.dhsmlDensityFactor(), p.maxSignalVel(), p.left(), p.right(), p.numNgb()};
    }

    private static double[][] gasVectors(Particles p) {
        return new double[][] {p.hydroAccel(), p.velPred(), p.rot()};
    }

    /** Gas particle: type 0 and every SPH field derived from its id ({@code density = id}). */
    private static void setGasParticle(Particles p, int slot, int id, Random rnd) {
        setParticle(p, slot, id, rnd);
        p.type()[slot] = 0;
        double[][] s = gasScalars(p);
        for (int k = 0; k < s.length; k++) {
            s[k][slot] = id + 1000.0 * k;
        }
        double[][] v = gasVectors(p);
        for (int k = 0; k < v.length; k++) {
            for (int d = 0; d < 3; d++) {
                v[k][3 * slot + d] = -id - 100.0 * k - 10.0 * d;
            }
        }
    }

    private static void assertGasFieldsMatchId(Particles p, int i) {
        int id = p.id()[i];
        assertEquals(id, p.density()[i], "density of gas particle " + id);
        double[][] s = gasScalars(p);
        for (int k = 0; k < s.length; k++) {
            assertEquals(id + 1000.0 * k, s[k][i], "SPH scalar " + k + " of gas particle " + id);
        }
        double[][] v = gasVectors(p);
        for (int k = 0; k < v.length; k++) {
            for (int d = 0; d < 3; d++) {
                assertEquals(-id - 100.0 * k - 10.0 * d, v[k][3 * i + d], "SPH vector " + k + " of gas " + id);
            }
        }
    }

    /** The local side of a synthetic gas set-up. */
    private record GasSetup(Particles p, long[] keys, TopTree tree, LoadBalance.Split split) {}

    /** Collective set-up of {@link #runGasSynthetic}. */
    private static GasSetup gasSetup(Communicator c, int[][] gasCells, int[][] cells, int maxPart, int maxPartSph) {
        int np = c.size();
        Random rnd = new Random(42);
        long[] seedKeys = new long[4000];
        for (int i = 0; i < seedKeys.length; i++) {
            seedKeys[i] = (long) (rnd.nextDouble() * PeanoKey.CELLS);
        }
        TopTree tree = TopTree.global(new long[] {0}, new int[] {seedKeys.length}, 1, seedKeys.length, np);
        int nLeaves = tree.numLeaves();
        int[] leafTask = new int[nLeaves];
        for (int l = 0; l < nLeaves; l++) {
            leafTask[l] = l % np;
        }
        LoadBalance.Split split = new LoadBalance.Split(leafTask, new int[np], new int[np], new long[np]);

        int capacity = Math.max(maxPart, 1);
        Particles p = Particles.allocate(capacity, maxPartSph);
        long[] keys = new long[capacity];
        int n = 0;
        int nGas = 0;
        int nextId = 0;
        Random kr = new Random(7);
        int[][][] layers = {gasCells, cells};
        for (int layer = 0; layer < 2; layer++) {
            for (int from = 0; from < np; from++) {
                for (int to = 0; to < np; to++) {
                    for (int k = 0; k < layers[layer][from][to]; k++) {
                        long key;
                        do {
                            key = (long) (kr.nextDouble() * PeanoKey.CELLS);
                        } while (leafTask[tree.leafOf(key)] != to);
                        int id = nextId++;
                        if (from == c.rank()) {
                            if (layer == 0) {
                                setGasParticle(p, n, id, kr);
                                nGas++;
                            } else {
                                setParticle(p, n, id, kr);
                            }
                            keys[n] = key;
                            n++;
                        }
                    }
                }
            }
        }
        p.setCounts(n, nGas);
        return new GasSetup(p, keys, tree, split);
    }

    /**
     * Synthetic gas set-up, as {@link #runSynthetic}: {@code gasCells[from][to]} gas particles and
     * {@code cells[from][to]} non-gas particles go from rank {@code from} to rank {@code to}. Global ids
     * {@code [0, G)} are the gas particles ({@code G = sum(gasCells)}), the rest are non-gas; gas is stored first on
     * every rank. After the exchange every rank checks ownership, the gas-first layout, the alignment of every
     * field (SPH fields included) with the id, and the replicated listNumPart/listNumGas against the real counts.
     */
    private static List<GasResult> runGasSynthetic(int np, int[][] gasCells, int[][] cells, int maxPart,
            int maxPartSph, int bunchSize) {
        return ThreadCommunicator.map(np, c -> {
            GasSetup g = gasSetup(c, gasCells, cells, maxPart, maxPartSph);
            Particles p = g.p;
            long[] keys = g.keys;
            TopTree tree = g.tree;
            int[] leafTask = g.split.leafTask();
            int[] list = gatherCounts(c, p.count());
            int[] listGas = gatherCounts(c, p.gasCount());
            long[] log;
            try {
                log = ParticleExchange.run(c, p, keys, tree, g.split, list, listGas, bunchSize, maxPart, maxPartSph);
            } catch (IllegalStateException e) {
                return new GasResult(e.getMessage(), p.count(), p.gasCount(), null, list, listGas, null);
            }
            int[] ids = new int[p.count()];
            for (int i = 0; i < p.count(); i++) {
                assertEquals(c.rank(), leafTask[tree.leafOf(keys[i])], "particle " + i + " not on its owner");
                boolean gas = i < p.gasCount();
                assertEquals(gas, p.type()[i] == 0,
                        "rank " + c.rank() + " slot " + i + ": gas must be exactly [0, " + p.gasCount() + ")");
                assertFieldsMatchId(p, i, gas ? 0 : 1 + p.id()[i] % 5);
                if (gas) {
                    assertGasFieldsMatchId(p, i);
                }
                ids[i] = p.id()[i];
            }
            assertArrayEquals(gatherCounts(c, p.count()), list, "listNumPart differs from the real counts");
            assertArrayEquals(gatherCounts(c, p.gasCount()), listGas, "listNumGas differs from the real counts");
            return new GasResult(null, p.count(), p.gasCount(), ids, list, listGas, log);
        });
    }

    /** Runs a gas case and checks the final counts, the replicated lists and the conservation of every id. */
    private static List<GasResult> runGasCase(int np, int[][] gasCells, int[][] cells, int maxPart, int maxPartSph,
            int bunchSize) {
        List<GasResult> res = runGasSynthetic(np, gasCells, cells, maxPart, maxPartSph, bunchSize);
        String what = "np=" + np + " bunch=" + bunchSize;
        int[] finGas = new int[np];
        int[] fin = new int[np];
        int totGas = 0;
        int total = 0;
        for (int a = 0; a < np; a++) {
            for (int b = 0; b < np; b++) {
                finGas[b] += gasCells[a][b];
                fin[b] += gasCells[a][b] + cells[a][b];
                totGas += gasCells[a][b];
                total += gasCells[a][b] + cells[a][b];
            }
        }
        boolean[] seen = new boolean[total];
        for (int r = 0; r < np; r++) {
            GasResult g = res.get(r);
            assertEquals(null, g.error, what);
            assertEquals(fin[r], g.count, what + " count of rank " + r);
            assertEquals(finGas[r], g.gasCount, what + " gas count of rank " + r);
            assertArrayEquals(fin, g.listNumPart, what);
            assertArrayEquals(finGas, g.listNumGas, what);
            assertArrayEquals(res.get(0).log, g.log, what + ": log differs between ranks");
            for (int i = 0; i < g.ids.length; i++) {
                int id = g.ids[i];
                assertTrue(!seen[id], what + ": duplicate id " + id);
                seen[id] = true;
                assertEquals(i < g.gasCount, id < totGas, what + ": id " + id + " changed kind on rank " + r);
            }
        }
        for (int id = 0; id < total; id++) {
            assertTrue(seen[id], what + ": id " + id + " lost");
        }
        return res;
    }

    private static int[][] allToAllGas(int np) {
        int[][] g = new int[np][np];
        for (int a = 0; a < np; a++) {
            for (int b = 0; b < np; b++) {
                g[a][b] = (2 * a + 3 * b + 1) % 5;
            }
        }
        return g;
    }

    private static int[][] allToAll(int np) {
        int[][] g = new int[np][np];
        for (int a = 0; a < np; a++) {
            for (int b = 0; b < np; b++) {
                g[a][b] = 1 + (3 * a + 5 * b) % 7;
            }
        }
        return g;
    }

    /**
     * Ranks send gas and non-gas to the same partner in the same sweep; small bunch sizes force several sweeps.
     * After the exchange {@code [0, N_gas)} holds exactly the gas particles on every rank.
     */
    @Test
    void gasStaysFirstAfterExchange() {
        for (int np : new int[] {2, 3, 4}) {
            for (int bunch : new int[] {1, 3, 1000}) {
                List<GasResult> res = runGasCase(np, allToAllGas(np), allToAll(np), 200, 100, bunch);
                int sweeps = res.get(0).log.length;
                assertTrue(bunch == 1 ? sweeps > 1 : bunch != 1000 || sweeps == 1, "np=" + np + " bunch=" + bunch);
            }
        }
        // both receive branches of domain.c:685-699: non-gas count above, equal to and below recv_count
        int[][] gas = {{0, 6}, {5, 0}};
        for (int[][] cells : new int[][][] {{{9, 0}, {0, 9}}, {{6, 0}, {0, 5}}, {{5, 0}, {0, 6}}, {{1, 0}, {0, 2}},
            {{0, 0}, {0, 0}}}) {
            for (int bunch : new int[] {2, 1000}) {
                runGasCase(2, gas, cells, 100, 50, bunch);
            }
        }
    }

    /** Every SPH field (density = id) moves with its particle, through several sweeps. */
    @Test
    void sphFieldsTravelWithTheirParticle() {
        for (int np : new int[] {2, 3, 4}) {
            int[][] gas = new int[np][np];
            int[][] cells = new int[np][np];
            for (int a = 0; a < np; a++) {
                gas[a][(a + 1) % np] = 7; // every rank sends all its gas to the next one
                gas[a][a] = 2;
                cells[a][(a + np - 1) % np] = 3;
            }
            List<GasResult> res = runGasCase(np, gas, cells, 100, 50, 2);
            assertTrue(res.get(0).log.length > 1, "np=" + np + ": bunchSize 2 must need several sweeps");
        }
    }

    /** No id is lost or duplicated, gas ids stay gas, and the replicated counts match the real ones. */
    @Test
    void idsConserved() {
        for (int np : new int[] {2, 3, 4}) {
            for (int bunch : new int[] {1, 4, 88562}) {
                runGasCase(np, allToAllGas(np), allToAll(np), 300, 150, bunch);
            }
        }
    }

    /**
     * domain_findExchangeNumbers (domain.c:534-586) with sphflag = 1, values derived by hand: the second fixed point
     * bounds the gas counts by MaxPartSph even when MaxPart does not bind.
     */
    @Test
    void exchangeNumbersRespectMaxPartSph() {
        int[] sr = new int[2];
        // A: 20 particles, 10 gas, 5 gas to B. B: 20 particles, 8 gas. MaxPart 100 does not bind (5, 0);
        // MaxPartSph 10: maxsendA = min(10 - 8 + 0, 5) = 2.
        ParticleExchange.findExchangeNumbers(0, 1, true, new int[] {0, 5, 0, 0}, new int[] {0, 5, 0, 0},
                new int[] {20, 20}, new int[] {10, 8}, 2, 100, 100, 10, sr);
        assertArrayEquals(new int[] {2, 0}, sr);
        // both full of gas (10 = MaxPartSph) with 4 to swap each way: min(10 - 10 + 4, 4) = 4 both ways
        ParticleExchange.findExchangeNumbers(0, 1, true, new int[] {0, 4, 4, 0}, new int[] {0, 4, 4, 0},
                new int[] {20, 20}, new int[] {10, 10}, 2, 100, 100, 10, sr);
        assertArrayEquals(new int[] {4, 4}, sr);
        // B full of gas and sending nothing back: nothing can go
        ParticleExchange.findExchangeNumbers(0, 1, true, new int[] {0, 7, 0, 0}, new int[] {0, 4, 0, 0},
                new int[] {7, 10}, new int[] {4, 10}, 2, 100, 100, 10, sr);
        assertArrayEquals(new int[] {0, 0}, sr);
        // the non-SPH pass sends toGo - toGoSph and ignores MaxPartSph
        ParticleExchange.findExchangeNumbers(0, 1, false, new int[] {0, 7, 0, 0}, new int[] {0, 4, 0, 0},
                new int[] {7, 10}, new int[] {4, 10}, 2, 100, 100, 10, sr);
        assertArrayEquals(new int[] {3, 0}, sr);
        // bunch size first, then MaxPart, then MaxPartSph: min(7, 5) = 5; MaxPart 12: min(12 - 10 + 0, 5) = 2
        ParticleExchange.findExchangeNumbers(0, 1, true, new int[] {0, 7, 0, 0}, new int[] {0, 7, 0, 0},
                new int[] {7, 10}, new int[] {7, 0}, 2, 5, 12, 10, sr);
        assertArrayEquals(new int[] {2, 0}, sr);

        // End to end, np = 3, MaxPart 100, MaxPartSph 10. Rank 0: 4 gas and 3 non-gas for rank 1; rank 1: 10 gas
        // (full) for rank 2; rank 2: 2 own non-gas. Sweep 1 (sumtogo 17): pair (0,1) SPH pass gets
        // min(10 - 10 + 0, 4) = 0, non-SPH pass sends 3; pair (1,2) sends the 10 gas. Sweep 2 (sumtogo 4): pair (0,1)
        // sends the 4 gas, min(10 - 0 + 0, 4) = 4.
        int[][] gas = {{0, 4, 0}, {0, 0, 10}, {0, 0, 0}};
        int[][] cells = {{0, 3, 0}, {0, 0, 0}, {0, 0, 2}};
        List<GasResult> res = runGasCase(3, gas, cells, 100, 10, 1000);
        assertArrayEquals(new long[] {17, 4}, res.get(0).log);
    }

    /** Ranks without gas (before, after or throughout the exchange) take part in the gas passes. */
    @Test
    void noGasRankStillWorks() {
        // rank 1 starts without gas and receives some; rank 2 sends all its gas away
        int[][] gas1 = {{3, 4, 0}, {0, 0, 0}, {2, 3, 0}};
        int[][] cells1 = {{2, 1, 3}, {4, 5, 1}, {0, 2, 3}};
        // rank 1 never holds gas
        int[][] gas2 = {{2, 0, 3}, {0, 0, 0}, {4, 0, 1}};
        int[][] cells2 = {{1, 2, 0}, {3, 0, 2}, {0, 4, 1}};
        for (int bunch : new int[] {1, 2, 1000}) {
            runGasCase(3, gas1, cells1, 100, 50, bunch);
            runGasCase(3, gas2, cells2, 100, 50, bunch);
        }
        // np = 4 with two gas-free ranks
        int[][] gas4 = {{1, 0, 0, 2}, {0, 0, 0, 0}, {0, 0, 0, 0}, {3, 0, 0, 0}};
        for (int bunch : new int[] {1, 1000}) {
            runGasCase(4, gas4, allToAll(4), 100, 50, bunch);
        }
    }

    /** Gas-full ranks swap their gas within MaxPartSph (B's sends make room for A's). */
    @Test
    void gasFullRanksSwapWithinMaxPartSph() {
        int[][] gas = {{2, 8}, {8, 2}};
        int[][] cells = {{3, 1}, {1, 3}};
        for (int bunch : new int[] {3, 1000}) {
            runGasCase(2, gas, cells, 100, 10, bunch);
        }
    }

    /** A final gas load above MaxPartSph is rejected on every rank before anything moves. */
    @Test
    void gasOverflowAbortsAllRanks() {
        int[][] gas = {{0, 6}, {0, 6}};
        int[][] cells = {{0, 0}, {0, 0}};
        List<GasResult> res = assertTimeoutPreemptively(Duration.ofSeconds(5),
                () -> runGasSynthetic(2, gas, cells, 100, 10, 1000));
        for (GasResult g : res) {
            assertNotNull(g.error);
            assertTrue(g.error.startsWith("Task 1 would exceed PartAllocFactor"), g.error);
            assertEquals(res.get(0).error, g.error);
            assertEquals(6, g.count, "nothing must move before the decision");
        }
    }

    /** One rank with gas: nothing can move, the exchange is a no-op. */
    @Test
    void oneRankWithGasIsANoOp() {
        ThreadCommunicator.run(1, c -> {
            Particles p = Particles.allocate(4, 4);
            p.setCounts(3, 2);
            for (int i = 0; i < 3; i++) {
                p.id()[i] = 10 + i;
            }
            p.density()[0] = 10;
            p.density()[1] = 11;
            TopTree tree = TopTree.global(new long[] {0}, new int[] {3}, 1, 3, 1);
            LoadBalance.Split split = new LoadBalance.Split(new int[tree.numLeaves()], new int[1], new int[1],
                    new long[1]);
            int[] list = {3};
            int[] listGas = {2};
            long[] log = ParticleExchange.run(c, p, new long[4], tree, split, list, listGas, 8, 4, 4);
            assertEquals(0, log.length);
            assertEquals(3, p.count());
            assertEquals(2, p.gasCount());
            assertArrayEquals(new int[] {3}, list);
            assertArrayEquals(new int[] {2}, listGas);
            for (int i = 0; i < 3; i++) {
                assertEquals(10 + i, p.id()[i]);
            }
            assertEquals(10, p.density()[0]);
            assertEquals(11, p.density()[1]);
        });
    }

    /** listNumGas must match the real gas counts; every rank rejects a mismatch alike. */
    @Test
    void rejectsListNumGasThatDoesNotMatch() {
        ThreadCommunicator.run(2, c -> {
            Particles p = Particles.allocate(4, 4);
            p.setCounts(2, 0); // no gas anywhere, but listNumGas claims one gas particle on task 0
            TopTree tree = TopTree.global(new long[] {0}, new int[] {1}, 1, 1, 2);
            LoadBalance.Split split = new LoadBalance.Split(new int[tree.numLeaves()], new int[2], new int[2],
                    new long[2]);
            assertThrows(IllegalArgumentException.class, () -> ParticleExchange.run(c, p, new long[4], tree, split,
                    new int[] {2, 2}, new int[] {1, 0}, 8, 4, 4));
            assertThrows(IllegalArgumentException.class, () -> ParticleExchange.run(c, p, new long[4], tree, split,
                    new int[] {2, 2}, new int[] {0}, 8, 4, 4));
        });
    }

    // ---------------------------------------------------------------- buffers

    private static int[][] times(int factor, int[][] cells) {
        return Arrays.stream(cells).map(row -> Arrays.stream(row).map(n -> factor * n).toArray()).toArray(int[][]::new);
    }

    /** One exchange of a synthetic set-up; the bits of every field of the local particles, and their keys. */
    private static byte[] exchangeWith(Communicator c, ParticleExchange.Buffers buffers, int[][] gasCells,
            int[][] cells, int bunchSize) {
        GasSetup g = gasSetup(c, gasCells, cells, 2000, 1000);
        ParticleExchange.run(c, g.p, g.keys, g.tree, g.split, gatherCounts(c, g.p.count()),
                gatherCounts(c, g.p.gasCount()), bunchSize, 2000, 1000, buffers);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bytes)) {
            g.p.writeState(out);
            for (int i = 0; i < g.p.count(); i++) {
                out.writeLong(g.keys[i]);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return bytes.toByteArray();
    }

    /** A small exchange after a large one with the same buffers must not see what the first one left there. */
    @Test
    void reusedBuffersGiveTheSameResult() {
        int np = 4;
        ThreadCommunicator.run(np, c -> {
            ParticleExchange.Buffers kept = new ParticleExchange.Buffers(16, true);
            for (int factor : new int[] {12, 1}) {
                int[][] gas = times(factor, allToAllGas(np));
                int[][] rest = times(factor, allToAll(np));
                assertArrayEquals(exchangeWith(c, new ParticleExchange.Buffers(16, true), gas, rest, 16),
                        exchangeWith(c, kept, gas, rest, 16), "factor " + factor + ", rank " + c.rank());
            }
        });
    }

    @Test
    void buffersAreAllocatedOnceAndOnlyWhenNeeded() {
        ThreadCommunicator.run(1, c -> {
            ParticleExchange.Buffers b = new ParticleExchange.Buffers(16, true);
            exchangeWith(c, b, new int[][] {{5}}, new int[][] {{5}}, 16);
            assertNull(b.sendPart);
            assertNull(b.sendSph);
        });
        ThreadCommunicator.run(2, c -> {
            ParticleExchange.Buffers b = new ParticleExchange.Buffers(16, true);
            exchangeWith(c, b, allToAllGas(2), allToAll(2), 16);
            List<byte[]> first = List.of(b.sendPart, b.recvPart, b.sendKey, b.recvKey, b.sendSph, b.recvSph);
            exchangeWith(c, b, allToAllGas(2), allToAll(2), 16);
            List<byte[]> second = List.of(b.sendPart, b.recvPart, b.sendKey, b.recvKey, b.sendSph, b.recvSph);
            for (int i = 0; i < first.size(); i++) {
                assertSame(first.get(i), second.get(i));
            }
        });
    }

    @Test
    void buffersWithoutGasHaveNoSphArrays() {
        ThreadCommunicator.run(2, c -> {
            ParticleExchange.Buffers b = new ParticleExchange.Buffers(16, false);
            exchangeWith(c, b, new int[2][2], allToAll(2), 16);
            assertNotNull(b.recvPart);
            assertNull(b.sendSph);
            assertNull(b.recvSph);
        });
    }

    @Test
    void rejectsBuffersThatDoNotFit() {
        ThreadCommunicator.run(2, c -> {
            for (ParticleExchange.Buffers b : List.of(new ParticleExchange.Buffers(16, false),
                    new ParticleExchange.Buffers(15, true))) {
                assertThrows(IllegalArgumentException.class,
                        () -> exchangeWith(c, b, allToAllGas(2), allToAll(2), 16));
            }
            // a pass never moves more than maxPart (2000) particles, whatever the bunch size
            exchangeWith(c, new ParticleExchange.Buffers(2000, true), allToAllGas(2), allToAll(2), 88562);
        });
    }
}
