// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class LoadBalanceTest {

    private static LeafCosts costs(double[] work, int[] count) {
        return LeafCosts.of(work, count);
    }

    private static int[] fill(int n, int v) {
        int[] a = new int[n];
        Arrays.fill(a, v);
        return a;
    }

    private static double[] fillD(int n, double v) {
        double[] a = new double[n];
        Arrays.fill(a, v);
        return a;
    }

    /** Checks the structural invariants of a split whose tasks all hold at least one leaf. */
    private static void assertContiguous(LoadBalance.Split s, int[] count, int nTask) {
        int nLeaves = count.length;
        assertEquals(0, s.startList()[0]);
        assertEquals(nLeaves - 1, s.endList()[nTask - 1]);
        for (int t = 0; t < nTask; t++) {
            if (t > 0) {
                assertEquals(s.endList()[t - 1] + 1, s.startList()[t], "gap or overlap before task " + t);
            }
            long load = 0;
            for (int i = s.startList()[t]; i <= s.endList()[t]; i++) {
                assertEquals(t, s.leafTask()[i], "leaf " + i);
                load += count[i];
            }
            assertEquals(load, s.load()[t], "load of task " + t);
        }
    }

    @Test
    void maxLoadTruncatesLikeC() {
        // C: static long long maxload; maxload = All.MaxPart * REDUC_FAC (int * double, truncated)
        assertEquals(98, LoadBalance.maxLoad(100));
        assertEquals(97, LoadBalance.maxLoad(99)); // 97.02
        assertEquals(0, LoadBalance.maxLoad(1)); // 0.98
        assertEquals((long) (2_000_000_000 * 0.98), LoadBalance.maxLoad(2_000_000_000));
    }

    @Test
    void uniformCountsGiveEqualLoads() {
        for (int np : new int[] {2, 3, 4, 8}) {
            int[] count = fill(64, 100);
            LoadBalance.Split s = LoadBalance.split(costs(fillD(64, 1.0), count), np, 100_000);
            assertContiguous(s, count, np);
            for (int t = 0; t < np; t++) {
                int leaves = s.endList()[t] - s.startList()[t] + 1;
                assertTrue(Math.abs(leaves - 64.0 / np) <= 1.0,
                        "np=" + np + " task " + t + " has " + leaves + " leaves");
            }
        }
    }

    @Test
    void segmentsAreContiguousAndCoverAllLeaves() {
        Random rnd = new Random(20261117L);
        for (int np = 1; np <= 8; np++) {
            for (int rep = 0; rep < 20; rep++) {
                int n = np + rnd.nextInt(100);
                int[] count = new int[n];
                double[] work = new double[n];
                long tot = 0;
                for (int i = 0; i < n; i++) {
                    count[i] = 1 + rnd.nextInt(1000);
                    work[i] = 0.01 + rnd.nextDouble() * 50; // strictly positive, as with real particles
                    tot += count[i];
                }
                LoadBalance.Split s = LoadBalance.split(costs(work, count), np, tot);
                assertContiguous(s, count, np);
            }
        }
    }

    @Test
    void singleTaskTakesEverything() {
        int[] count = {3, 1, 4, 1, 5};
        LoadBalance.Split s = LoadBalance.split(costs(fillD(5, 2.0), count), 1, 14);
        assertArrayEquals(new int[] {0, 0, 0, 0, 0}, s.leafTask());
        assertArrayEquals(new int[] {0}, s.startList());
        assertArrayEquals(new int[] {4}, s.endList());
        assertArrayEquals(new long[] {14}, s.load());
        assertThrows(IllegalStateException.class,
                () -> LoadBalance.split(costs(fillD(5, 2.0), count), 1, 13));
    }

    /**
     * A simple case: leaves {5, 4, 4}, np = 2. Both divisors are 1 at np = 2, so this case cannot tell
     * integer from double averages; it is kept as a plain check. Hand calculation (domain.c:342-370):
     * ncpu_left = 1, load = 13, split = 1, load_left = 5; loop guard 1 < 2 - 0 holds:
     * current = max(5/1, 8/1) = 8, new = max(9/1, 4/1) = 9 > 8, break. Task 0 = {0}, task 1 = {1, 2}.
     */
    @Test
    void caseFiveFourFour() {
        LoadBalance.Split s = LoadBalance.findSplit(costs(fillD(3, 1.0), new int[] {5, 4, 4}), 2, 100);
        assertArrayEquals(new int[] {0, 1, 1}, s.leafTask());
        assertArrayEquals(new long[] {5, 8}, s.load());
    }

    /**
     * Leaves {1, 2, 2, 1, 1}, np = 4: the smallest case found where C's integer averages cut differently from
     * double averages. Hand calculation following domain.c:342-370 (all quotients long long / int):
     *
     * <pre>
     * top:   ncpu=4, ncpu_left=2, first=0, last=4, load=7, split=2, load_left=1+2=3
     *        guard 2 < 4-(4-2-1)=3 and 2 > 0:
     *          current = dmax(3/2, 4/2)         = dmax(1, 2) = 2
     *          new     = dmax((3+2)/2, (4-2)/2) = dmax(2, 1) = 2   2 <= 2: split=3, load_left=5
     *        guard 3 < 3 fails: left = leaves 0..2 (2 cpus), right = leaves 3..4 (2 cpus)
     *        [double averages: current = max(1.5, 2.0) = 2.0, new = max(2.5, 1.0) = 2.5 > 2.0: split stays 2]
     * left:  ncpu=2, first=0, last=2, load=5, split=1, load_left=1
     *        guard 1 < 2: current = dmax(1, 4) = 4, new = dmax(3, 2) = 3 <= 4: split=2
     *        guard 2 < 2 fails: task 0 = {0, 1} (load 3), task 1 = {2} (load 2)
     * right: ncpu=2, first=3, last=4, load=2, split=4: guard 4 < 4 fails: task 2 = {3}, task 3 = {4}
     * </pre>
     *
     * C: {0, 0, 1, 2, 3}; with double averages it would be {0, 1, 2, 3, 3}.
     */
    @Test
    void integerDivisionAsInC() {
        LoadBalance.Split s =
                LoadBalance.findSplit(costs(fillD(5, 1.0), new int[] {1, 2, 2, 1, 1}), 4, 100);
        assertArrayEquals(new int[] {0, 0, 1, 2, 3}, s.leafTask());
        assertArrayEquals(new int[] {0, 2, 3, 4}, s.startList());
        assertArrayEquals(new int[] {1, 2, 3, 4}, s.endList());
        assertArrayEquals(new long[] {3, 2, 1, 1}, s.load());
    }

    /**
     * Counts {10, 10, 10, 10}, work {1, 1, 1, 10}, np = 2. findSplit balances counts: {0, 1} | {2, 3}, work
     * 2 | 11. shiftSplit: 2 < 11, moving leaf 2 gives max(3, 10) = 10 <= 11, so it moves if 20 + 10 <=
     * maxLoad. Then moving leaf 3 would give max(13, 0) = 13 > 10: stop.
     */
    @Test
    void shiftSplitMovesWorkNotCount() {
        int[] count = {10, 10, 10, 10};
        double[] work = {1, 1, 1, 10};

        LoadBalance.Split moved = LoadBalance.split(costs(work, count), 2, 30);
        assertArrayEquals(new int[] {0, 0, 0, 1}, moved.leafTask());
        assertArrayEquals(new int[] {0, 3}, moved.startList());
        assertArrayEquals(new int[] {2, 3}, moved.endList());
        assertArrayEquals(new long[] {30, 10}, moved.load());

        // 20 + 10 > 29: the memory bound blocks the move
        LoadBalance.Split kept = LoadBalance.split(costs(work, count), 2, 29);
        assertArrayEquals(new int[] {0, 0, 1, 1}, kept.leafTask());
        assertArrayEquals(new long[] {20, 20}, kept.load());
    }

    @Test
    void maxLoadSphTruncatesLikeC() {
        // C: static long long maxloadsph; maxloadsph = All.MaxPartSph * REDUC_FAC (domain.c:109)
        assertEquals(5, LoadBalance.maxLoadSph(6)); // 5.88
        assertEquals(6, LoadBalance.maxLoadSph(7)); // 6.86
        assertEquals(0, LoadBalance.maxLoadSph(0)); // no gas: C's MaxPartSph = factor * (0 / NTask) = 0
    }

    /**
     * The sph limit binds in shiftSplit (maxloadsph, not maxload, is the binding limit). Counts
     * {10, 10, 10, 10}, work {1, 1, 1, 10}, countSph {4, 0, 2, 0}, np = 2, maxLoad = 30. Hand calculation:
     *
     * <pre>
     * findSplit (domain.c:337-389): ncpu_left = 1, load = 40, sphload = 6, split = 1, load_left = 10
     *   guard 1 < 3: current = dmax(10, 30) = 30, new = dmax(20, 20) = 20 <= 30: split = 2
     *   guard 2 < 3: current = dmax(20, 20) = 20, new = dmax(30, 10) = 30 > 20: break
     *   recount: load_left = 20, sphload_left = 4 + 0 = 4
     *   20 > 30*1? no; 20 > 30*1? no.  sph: 4 > maxloadsph*1? no; 6 - 4 = 2 > maxloadsph*1? no (maxloadsph >= 4)
     *   task 0 = {0, 1}, load 20, loadsph 4; task 1 = {2, 3}, load 20, loadsph 2
     * shiftSplit (domain.c:452-508): list_work = {2, 11}
     *   sweep 1, task 0: maxw = 11; 2 < 11: leaf = DomainStartList[1] = 2, newmaxw = dmax(3, 10) = 10 <= 11
     *     load: 20 + 10 = 30 <= 30 passes; sph (domain.c:472): 4 + 2 = 6 > maxloadsph?
     *     maxloadsph = 5: yes, continue; moved = 0: the loop ends. Result {0, 0, 1, 1}, loadsph {4, 2}.
     *     maxloadsph = 6: no, leaf 2 moves: work {3, 10}, load {30, 10}, loadsph {6, 0}
     *   sweep 2 (only with 6), task 0: maxw = 10; 3 < 10: leaf 3, newmaxw = dmax(13, 0) = 13 > 10: no move; end.
     *     Result {0, 0, 0, 1}, start {0, 3}, end {2, 3}.
     * </pre>
     *
     * With maxLoad alone (3-arg split, no sph limit) the move happens, as with maxloadsph = 6.
     */
    @Test
    void sphLoadLimitBinds() {
        int[] count = {10, 10, 10, 10};
        double[] work = {1, 1, 1, 10};
        int[] sph = {4, 0, 2, 0};

        LoadBalance.Split blocked = LoadBalance.split(LeafCosts.of(work, count, sph), 2, 30, 5);
        assertArrayEquals(new int[] {0, 0, 1, 1}, blocked.leafTask());
        assertArrayEquals(new int[] {0, 2}, blocked.startList());
        assertArrayEquals(new int[] {1, 3}, blocked.endList());
        assertArrayEquals(new long[] {20, 20}, blocked.load());
        assertArrayEquals(new long[] {4, 2}, blocked.loadSph());

        LoadBalance.Split moved = LoadBalance.split(LeafCosts.of(work, count, sph), 2, 30, 6);
        assertArrayEquals(new int[] {0, 0, 0, 1}, moved.leafTask());
        assertArrayEquals(new int[] {0, 3}, moved.startList());
        assertArrayEquals(new int[] {2, 3}, moved.endList());
        assertArrayEquals(new long[] {30, 10}, moved.load());
        assertArrayEquals(new long[] {6, 0}, moved.loadSph());

        // maxload alone: the 3-arg split has no sph limit
        LoadBalance.Split countOnly = LoadBalance.split(LeafCosts.of(work, count, sph), 2, 30);
        assertArrayEquals(new int[] {0, 0, 0, 1}, countOnly.leafTask());
        assertArrayEquals(new long[] {6, 0}, countOnly.loadSph());
    }

    /**
     * Mirror case for the left-to-right move (domain.c:491-512, sph test at 499). Counts {10, 10, 10, 10},
     * work {10, 1, 1, 1}, countSph {0, 2, 0, 4}, np = 2, maxLoad = 30. findSplit is the same as in {@link #sphLoadLimitBinds}
     * (same counts): task 0 = {0, 1}, loadsph 2; task 1 = {2, 3}, loadsph 4 (both <= 5).
     *
     * <pre>
     * shiftSplit: list_work = {11, 2}; 11 >= 2, else branch: leaf = DomainEndList[0] = 1,
     *   newmaxw = dmax(10, 3) = 10 <= 11; load 20 + 10 = 30 <= 30; sph 4 + 2 = 6 > maxloadsph?
     *   maxloadsph = 5: continue, no move.
     *   maxloadsph = 6: leaf 1 moves: work {10, 3}, load {10, 30}, loadsph {0, 6};
     *     sweep 2: 10 >= 3, leaf 0, newmaxw = dmax(0, 13) = 13 > 10: no move.
     * </pre>
     *
     * Task 0 ends with zero gas (a rank with zero gas).
     */
    @Test
    void sphLoadLimitBindsLeftToRight() {
        int[] count = {10, 10, 10, 10};
        double[] work = {10, 1, 1, 1};
        int[] sph = {0, 2, 0, 4};

        LoadBalance.Split blocked = LoadBalance.split(LeafCosts.of(work, count, sph), 2, 30, 5);
        assertArrayEquals(new int[] {0, 0, 1, 1}, blocked.leafTask());
        assertArrayEquals(new long[] {20, 20}, blocked.load());
        assertArrayEquals(new long[] {2, 4}, blocked.loadSph());

        LoadBalance.Split moved = LoadBalance.split(LeafCosts.of(work, count, sph), 2, 30, 6);
        assertArrayEquals(new int[] {0, 1, 1, 1}, moved.leafTask());
        assertArrayEquals(new int[] {0, 1}, moved.startList());
        assertArrayEquals(new int[] {0, 3}, moved.endList());
        assertArrayEquals(new long[] {10, 30}, moved.load());
        assertArrayEquals(new long[] {0, 6}, moved.loadSph());
    }

    /**
     * findSplit fails on the gas bound alone (domain.c:388-393). Counts {4, 4, 4, 4}, countSph {4, 4, 0, 0},
     * work all 1, np = 2, maxLoad = 100. Hand calculation: load = 16, split = 1, load_left = 4;
     * guard 1 < 3: current = dmax(4, 12) = 12, new = dmax(8, 8) = 8 <= 12: split = 2;
     * guard 2 < 3: current = dmax(8, 8) = 8, new = dmax(12, 4) = 12 > 8: break. sphload_left = 8,
     * sphload = 8: 8 > maxloadsph * 1 is true for maxloadsph = 7 (-1, C endrun) and false for 8.
     * shiftSplit with 8: work {2, 2}, not {@code <}: else branch, leaf 1, newmaxw = dmax(1, 3) = 3 > 2: no move.
     */
    @Test
    void sphLoadLimitMakesSplitImpossible() {
        int[] count = fill(4, 4);
        int[] sph = {4, 4, 0, 0};
        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> LoadBalance.split(LeafCosts.of(fillD(4, 1.0), count, sph), 2, 100, 7));
        assertEquals("No domain decomposition that stays within memory bounds is possible.", e.getMessage());

        LoadBalance.Split s = LoadBalance.split(LeafCosts.of(fillD(4, 1.0), count, sph), 2, 100, 8);
        assertArrayEquals(new int[] {0, 0, 1, 1}, s.leafTask());
        assertArrayEquals(new long[] {8, 8}, s.load());
        assertArrayEquals(new long[] {8, 0}, s.loadSph());
    }

    /**
     * The golden file comes from C with DomainCountSph = 0 and maxloadsph = 0, which is what
     * DomainDecomposition passes without gas (C's MaxPartSph is 0 then): the 4-arg split must reproduce it.
     */
    @Test
    void matchesCOracleWithZeroGasAndZeroMaxLoadSph() throws Exception {
        List<String> lines = Files.readAllLines(TestResources.path("domain/loadbalance-c-golden.txt"));
        int cases = 0;
        int i = 0;
        while (i < lines.size()) {
            if (lines.get(i).startsWith("#")) {
                i++;
                continue;
            }
            String[] head = lines.get(i++).split(" ");
            int nTask = Integer.parseInt(head[1]);
            long maxLoad = Long.parseLong(head[3]);
            int[] count = ints(lines.get(i++), "count");
            double[] work = Arrays.stream(tail(lines.get(i++), "work")).mapToDouble(Double::parseDouble).toArray();
            LeafCosts lc = LeafCosts.of(work, count, new int[count.length]);
            String what = "case " + cases + ": " + String.join(" ", head);
            cases++;
            if (lines.get(i).equals("fail")) {
                i++;
                assertThrows(IllegalStateException.class, () -> LoadBalance.split(lc, nTask, maxLoad, 0), what);
                continue;
            }
            LoadBalance.Split s = LoadBalance.split(lc, nTask, maxLoad, 0);
            assertArrayEquals(ints(lines.get(i++), "task"), s.leafTask(), what);
            assertArrayEquals(ints(lines.get(i++), "start"), s.startList(), what);
            assertArrayEquals(ints(lines.get(i++), "end"), s.endList(), what);
            assertArrayEquals(Arrays.stream(ints(lines.get(i++), "load")).asLongStream().toArray(), s.load(), what);
            assertArrayEquals(new long[nTask], s.loadSph(), what);
        }
        assertEquals(40, cases);
    }

    @Test
    void impossibleSplitThrows() {
        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> LoadBalance.split(costs(fillD(4, 1.0), fill(4, 10)), 2, 9));
        assertEquals("No domain decomposition that stays within memory bounds is possible.", e.getMessage());
        // a deeper level fails: 3 tasks, the right pair cannot hold 10 + 10 in 2 * 9
        assertThrows(IllegalStateException.class,
                () -> LoadBalance.split(costs(fillD(3, 1.0), new int[] {1, 10, 10}), 3, 9));
    }

    /**
     * Counts {5, 0, 0, 0, 0}, work {7, 0, 0, 0, 0}, np = 2 (zero-work leaves are empty leaves).
     * findSplit: split moves right while max(5, 0) does not grow, up to the guard split < 4: task 0 =
     * {0..3}, task 1 = {4}. shiftSplit (only the pair 0/1, one move per sweep; 7 >= 0, else branch moves
     * task 0's last leaf whenever max does not grow): sweeps 1-3 move leaves 3, 2, 1 (work 0); sweep 4 moves
     * leaf 0 (max(0, 7) = 7 <= 7): task 0 is empty. Sweep 5: 0 < 7, the if branch moves leaf 0 back; sweep 6
     * moves it again, and so on until iter = 10 * 5 = 50 (even: task 0 empty). Final: task 0 holds no leaf,
     * endList[0] = startList[0] - 1 = -1.
     */
    @Test
    void taskMayEndWithZeroLeaves() {
        LoadBalance.Split s = LoadBalance.split(
                costs(new double[] {7, 0, 0, 0, 0}, new int[] {5, 0, 0, 0, 0}), 2, 5);
        assertArrayEquals(new int[] {1, 1, 1, 1, 1}, s.leafTask());
        assertArrayEquals(new int[] {0, 0}, s.startList());
        assertArrayEquals(new int[] {-1, 4}, s.endList());
        assertArrayEquals(new long[] {0, 5}, s.load());
    }

    /**
     * Two neighbouring zero-work tasks whose donor slice is empty: C reads {@code DomainWork[-1]} (undefined
     * behaviour); the port skips such moves. Counts {0, 0, 0, 5}, work {0, 0, 0, 7}, np = 4.
     */
    @Test
    void emptyDonorSliceDoesNotCrash() {
        int[] count = {0, 0, 0, 5};
        LoadBalance.Split s = LoadBalance.split(costs(new double[] {0, 0, 0, 7}, count), 4, 5);
        assertContiguous(s, count, 4);
    }

    /** Real top trees from 1..40 particles over np = 2..8 ranks must always give a valid split. */
    @Test
    void smallRealTreesGiveValidSplits() {
        for (int nPart = 1; nPart <= 40; nPart++) {
            int n = nPart;
            Random rnd = new Random(1000 + n);
            Particles all = Particles.allocate(n, 0);
            all.setCounts(n, 0);
            for (int i = 0; i < 3 * n; i++) {
                all.pos()[i] = rnd.nextDouble() * 10;
            }
            long[] keys = new long[n];
            ThreadCommunicator.map(1, c -> {
                DomainExtent.find(c, all).keys(all, n, keys);
                return null;
            });
            for (int np = 2; np <= 8; np++) {
                int nTask = np;
                int nn = n;
                List<String> errors = ThreadCommunicator.map(np, c -> {
                    int r = c.rank();
                    int lo = (int) ((long) nn * r / nTask);
                    int hi = (int) ((long) nn * (r + 1) / nTask);
                    int m = hi - lo;
                    long[] myKeys = Arrays.copyOfRange(keys, lo, hi);
                    Particles p = Particles.allocate(Math.max(m, 1), 0);
                    p.setCounts(m, 0);
                    for (int i = 0; i < m; i++) {
                        p.tiBegStep()[i] = 0;
                        p.tiEndStep()[i] = 1 + (lo + i) % 3;
                        p.gravCost()[i] = 1 + (lo + i) % 7;
                    }
                    TopTree t = TopTree.determine(c, myKeys, m, nn);
                    LeafCosts lc = LeafCosts.sum(c, t, p, m, myKeys);
                    try {
                        LoadBalance.Split s = LoadBalance.split(lc, nTask, nn);
                        int[] cnt = Arrays.stream(lc.count()).mapToInt(x -> (int) x).toArray();
                        assertContiguous(s, cnt, nTask);
                        return null;
                    } catch (RuntimeException | AssertionError e) {
                        return "n=" + nn + " np=" + nTask + " leaves=" + t.numLeaves() + ": " + e;
                    }
                });
                for (String e : errors) {
                    assertEquals(null, e);
                }
            }
        }
    }

    @Test
    void matchesCOracleOnRandomCases() throws Exception {
        List<String> lines = Files.readAllLines(TestResources.path("domain/loadbalance-c-golden.txt"));
        int cases = 0;
        int failures = 0;
        int i = 0;
        while (i < lines.size()) {
            if (lines.get(i).startsWith("#")) {
                i++;
                continue;
            }
            String[] head = lines.get(i++).split(" ");
            int nTask = Integer.parseInt(head[1]);
            long maxLoad = Long.parseLong(head[3]);
            int[] count = ints(lines.get(i++), "count");
            double[] work = Arrays.stream(tail(lines.get(i++), "work")).mapToDouble(Double::parseDouble).toArray();
            String what = "case " + cases + ": " + String.join(" ", head);
            cases++;
            if (lines.get(i).equals("fail")) {
                i++;
                failures++;
                assertThrows(IllegalStateException.class,
                        () -> LoadBalance.split(costs(work, count), nTask, maxLoad), what);
                continue;
            }
            LoadBalance.Split s = LoadBalance.split(costs(work, count), nTask, maxLoad);
            assertArrayEquals(ints(lines.get(i++), "task"), s.leafTask(), what);
            assertArrayEquals(ints(lines.get(i++), "start"), s.startList(), what);
            assertArrayEquals(ints(lines.get(i++), "end"), s.endList(), what);
            assertArrayEquals(Arrays.stream(ints(lines.get(i++), "load")).asLongStream().toArray(), s.load(), what);
        }
        assertEquals(40, cases);
        assertTrue(failures > 0 && failures < cases);
    }

    private static String[] tail(String line, String tag) {
        String[] f = line.split(" ");
        assertEquals(tag, f[0]);
        return Arrays.copyOfRange(f, 1, f.length);
    }

    private static int[] ints(String line, String tag) {
        return Arrays.stream(tail(line, tag)).mapToInt(Integer::parseInt).toArray();
    }

    // ------------------------------------------------------------------------------------------------
    // LeafCosts.sum

    /** Each of 3 ranks contributes partial costs; the global arrays are identical on all ranks. */
    @Test
    void leafCostsSumAcrossRanks() {
        int nPerRank = 50;
        int np = 3;
        long[][] allKeys = new long[np][nPerRank];
        Random rnd = new Random(7);
        for (int r = 0; r < np; r++) {
            for (int i = 0; i < nPerRank; i++) {
                allKeys[r][i] = (long) (rnd.nextDouble() * rnd.nextDouble() * PeanoKey.CELLS);
            }
        }
        List<LeafCosts> res = ThreadCommunicator.map(np, c -> {
            int r = c.rank();
            Particles p = Particles.allocate(nPerRank, 0);
            p.setCounts(nPerRank, 0);
            for (int i = 0; i < nPerRank; i++) {
                p.tiBegStep()[i] = 8 * i;
                p.tiEndStep()[i] = i % 5 == 0 ? 8 * i : 8 * i + 2 + (i % 3); // some zero-length steps
                p.gravCost()[i] = 0.1 + i + r * 1000.0;
            }
            TopTree t = TopTree.determine(c, allKeys[r], nPerRank, (long) np * nPerRank);
            return LeafCosts.sum(c, t, p, nPerRank, allKeys[r]);
        });

        // serial expectation: per-rank partial sums in particle order, then ThreadCommunicator's
        // allreduce, which adds the partials in rank order
        TopTree t = ThreadCommunicator.map(np, c -> TopTree.determine(c, allKeys[c.rank()], nPerRank,
                (long) np * nPerRank)).get(0);
        int nl = t.numLeaves();
        assertTrue(nl > 1, "test needs several leaves");
        double[][] partial = new double[np][nl];
        long[] expCount = new long[nl];
        for (int r = 0; r < np; r++) {
            for (int i = 0; i < nPerRank; i++) {
                int leaf = t.leafOf(allKeys[r][i]);
                int tb = 8 * i;
                int te = i % 5 == 0 ? 8 * i : 8 * i + 2 + (i % 3);
                float g = (float) (0.1 + i + r * 1000.0);
                partial[r][leaf] += te > tb ? (1.0 + g) / (te - tb) : 1.0 + g;
                expCount[leaf]++;
            }
        }
        for (int k = 0; k < np; k++) {
            LeafCosts lc = res.get(k);
            assertArrayEquals(expCount, lc.count());
            assertEquals(nl, lc.work().length);
            for (int leaf = 0; leaf < nl; leaf++) {
                assertEquals(partial[0][leaf] + partial[1][leaf] + partial[2][leaf], lc.work()[leaf],
                        "leaf " + leaf);
            }
            assertArrayEquals(res.get(0).work(), lc.work(), "identical on all ranks");
        }
    }

    /**
     * Gas counts per leaf (domain.c:828-834): rank 0 holds 30 gas out of 40, rank 1 holds no gas.
     * The expected counts are a plain hand count over the particles with index below gasCount (gas first).
     */
    @Test
    void leafCostsCountGasPerLeaf() {
        int nPerRank = 40;
        int np = 2;
        int[] nGas = {30, 0};
        long[][] allKeys = new long[np][nPerRank];
        Random rnd = new Random(11);
        for (int r = 0; r < np; r++) {
            for (int i = 0; i < nPerRank; i++) {
                allKeys[r][i] = (long) (rnd.nextDouble() * rnd.nextDouble() * PeanoKey.CELLS);
            }
        }
        List<LeafCosts> res = ThreadCommunicator.map(np, c -> {
            int r = c.rank();
            Particles p = Particles.allocate(nPerRank, nPerRank);
            p.setCounts(nPerRank, nGas[r]);
            for (int i = 0; i < nPerRank; i++) {
                p.type()[i] = (byte) (i < nGas[r] ? 0 : 1);
                p.gravCost()[i] = 1;
            }
            TopTree t = TopTree.determine(c, allKeys[r], nPerRank, (long) np * nPerRank);
            return LeafCosts.sum(c, t, p, nPerRank, allKeys[r]);
        });

        TopTree t = ThreadCommunicator.map(np, c -> TopTree.determine(c, allKeys[c.rank()], nPerRank,
                (long) np * nPerRank)).get(0);
        int nl = t.numLeaves();
        assertTrue(nl > 1, "test needs several leaves");
        long[] expCount = new long[nl];
        long[] expSph = new long[nl];
        for (int r = 0; r < np; r++) {
            for (int i = 0; i < nPerRank; i++) {
                int leaf = t.leafOf(allKeys[r][i]);
                expCount[leaf]++;
                if (i < nGas[r]) {
                    expSph[leaf]++;
                }
            }
        }
        assertEquals(30, Arrays.stream(expSph).sum());
        assertTrue(Arrays.stream(expSph).filter(x -> x > 0).count() > 1, "gas spread over several leaves");
        for (LeafCosts lc : res) {
            assertArrayEquals(expCount, lc.count());
            assertArrayEquals(expSph, lc.countSph());
            for (int leaf = 0; leaf < nl; leaf++) {
                assertEquals(expSph[leaf], lc.countSphOf(leaf));
            }
        }
    }

    @Test
    void twoArgOfHasNoGas() {
        LeafCosts lc = LeafCosts.of(new double[] {1, 2}, new int[] {3, 4});
        assertArrayEquals(new long[] {0, 0}, lc.countSph());
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> LeafCosts.of(new double[] {1, 2}, new int[] {3, 4}, new int[] {1}));
        assertTrue(e.getMessage().contains("countSph"), e.getMessage());
    }

    @Test
    void gravCostIsRoundedToFloat() {
        // 0.1 as a double differs from (float) 0.1: (1 + (float) 0.1) / 1 != 1.1
        long[] keys = {0};
        LeafCosts lc = ThreadCommunicator.map(1, c -> {
            Particles p = Particles.allocate(1, 0);
            p.setCounts(1, 0);
            p.tiBegStep()[0] = 0;
            p.tiEndStep()[0] = 1;
            p.gravCost()[0] = 0.1;
            TopTree t = TopTree.determine(c, keys, 1, 1);
            assertEquals(0, t.leafOf(0));
            return LeafCosts.sum(c, t, p, 1, keys);
        }).get(0);
        assertEquals(1.0 + (double) 0.1f, lc.work()[0]);
        assertTrue(lc.work()[0] != 1.1);
        assertEquals(1, lc.count()[0]);
        assertEquals(1, Arrays.stream(lc.count()).sum());
    }
}
