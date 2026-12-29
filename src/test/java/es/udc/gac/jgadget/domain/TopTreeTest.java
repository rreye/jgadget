// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class TopTreeTest {

    private static LoadedIcs ics;

    @BeforeAll
    static void load() throws Exception {
        ics = IcLoader.load(ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile,
                        TestResources.path("ics/galaxy_littleendian.dat").toString()));
    }

    /** Particles at the given global indices of the loaded IC, positions only. */
    private static Particles subset(int[] idx) {
        double[] pos = ics.particles().pos();
        Particles p = Particles.allocate(Math.max(idx.length, 1), 0);
        p.setCounts(idx.length, 0);
        for (int i = 0; i < idx.length; i++) {
            System.arraycopy(pos, 3 * idx[i], p.pos(), 3 * i, 3);
        }
        return p;
    }

    private static int[] range(int lo, int hi) {
        int[] r = new int[hi - lo];
        for (int i = 0; i < r.length; i++) {
            r[i] = lo + i;
        }
        return r;
    }

    /** Contiguous index slice of rank {@code r} out of {@code np}. */
    private static int[] slice(int r, int np) {
        int n = ics.particles().count();
        return range((int) ((long) n * r / np), (int) ((long) n * (r + 1) / np));
    }

    /** Gadget-2 read_ic distribution of the galaxy IC, see {@link TestDistributions#cStyle}. */
    private static int[] cStyle(int r, int np) {
        return TestDistributions.cStyle(ics, r, np);
    }

    @FunctionalInterface
    private interface Distribution {
        int[] indices(int rank, int np);
    }

    /** Builds the top tree with the galaxy IC distributed over {@code np} ranks; returns every rank's tree. */
    private static List<TopTree> galaxyTrees(int np, Distribution d) {
        long tot = ics.particles().count();
        return ThreadCommunicator.map(np, c -> {
            Particles p = subset(d.indices(c.rank(), np));
            DomainExtent e = DomainExtent.find(c, p);
            long[] keys = new long[p.count()];
            e.keys(p, p.count(), keys);
            long[] copy = keys.clone();
            TopTree t = TopTree.determine(c, keys, p.count(), tot);
            assertTrue(Arrays.equals(copy, keys), "determine must not modify the key array");
            return t;
        });
    }

    private static long[] galaxyKeysAll() {
        Particles p = ics.particles();
        DomainExtent e = ThreadCommunicator.map(1, c -> DomainExtent.find(c, p)).get(0);
        long[] keys = new long[p.count()];
        e.keys(p, p.count(), keys);
        return keys;
    }

    private static TopTree single(long[] keys, long tot) {
        return ThreadCommunicator.map(1, c -> TopTree.determine(c, keys, keys.length, tot)).get(0);
    }

    /** Leaf nodes in Peano order (leaf index order). */
    private static int[] leafNodes(TopTree t) {
        int[] nodes = new int[t.numLeaves()];
        Arrays.fill(nodes, -1);
        for (int no = 0; no < t.numNodes(); no++) {
            if (t.daughter(no) == -1) {
                assertEquals(-1, nodes[t.leaf(no)], "leaf number used twice");
                nodes[t.leaf(no)] = no;
            } else {
                assertEquals(-1, t.leaf(no), "internal node with a leaf number");
            }
        }
        return nodes;
    }

    /** Leaves tile [0, CELLS) in leaf order with no gaps or overlaps; leafOf maps each leaf range back. */
    private static void assertPartition(TopTree t) {
        int[] nodes = leafNodes(t);
        long next = 0;
        for (int l = 0; l < nodes.length; l++) {
            int no = nodes[l];
            assertTrue(no >= 0, "missing leaf " + l);
            assertEquals(next, t.startKey(no), "gap or overlap before leaf " + l);
            assertTrue(t.size(no) >= 1);
            assertEquals(l, t.leafOf(t.startKey(no)));
            assertEquals(l, t.leafOf(t.startKey(no) + t.size(no) - 1));
            next += t.size(no);
        }
        assertEquals(PeanoKey.CELLS, next);
    }

    private static void assertSameTree(TopTree a, TopTree b) {
        assertEquals(a.numNodes(), b.numNodes());
        assertEquals(a.numLeaves(), b.numLeaves());
        for (int no = 0; no < a.numNodes(); no++) {
            assertEquals(a.daughter(no), b.daughter(no));
            assertEquals(a.leaf(no), b.leaf(no));
            assertEquals(a.startKey(no), b.startKey(no));
            assertEquals(a.size(no), b.size(no));
            assertEquals(a.count(no), b.count(no));
        }
    }

    private static long leafCountSum(TopTree t) {
        long s = 0;
        for (int no : leafNodes(t)) {
            s += t.count(no);
        }
        return s;
    }

    @Test
    void leavesPartitionTheKeySpace() {
        long[] all = galaxyKeysAll();
        Arrays.sort(all);
        for (int np : new int[] {1, 2, 3, 4}) {
            List<TopTree> trees = galaxyTrees(np, TopTreeTest::slice);
            for (TopTree t : trees) {
                assertSameTree(trees.get(0), t);
            }
            TopTree t = trees.get(0);
            assertPartition(t);
            int prev = 0;
            for (long k : all) {
                int l = t.leafOf(k);
                assertTrue(l >= prev, "leafOf is not monotonic in the key");
                prev = l;
            }
        }
    }

    @Test
    void leafCountsSumToN() {
        for (int np : new int[] {1, 2, 3, 4}) {
            TopTree t = galaxyTrees(np, TopTreeTest::slice).get(0);
            assertEquals(60000L, leafCountSum(t), "np=" + np);
            assertEquals(60000L, t.count(0));
        }
    }

    @Test
    void leafSizeRespectsThreshold() {
        long[] keys = galaxyKeysAll();
        TopTree t = single(keys, keys.length);
        long[] sorted = keys.clone();
        Arrays.sort(sorted);
        for (int no : leafNodes(t)) {
            // np=1: per-leaf counts are exact
            long lo = t.startKey(no);
            long hi = lo + t.size(no);
            long exact = Arrays.stream(sorted).filter(k -> k >= lo && k < hi).count();
            assertEquals(exact, t.count(no));
            if (t.count(no) > keys.length / 20.0) {
                assertEquals(1L, t.size(no), "over-threshold leaf that could still be split");
            }
        }
    }

    @Test
    void numLeavesMatchesCForGalaxyNp1() {
        long[] keys = galaxyKeysAll();
        assertEquals(176, single(keys, keys.length).numLeaves());
        assertEquals(176, galaxyTrees(1, TopTreeTest::cStyle).get(0).numLeaves());
    }

    @Test
    void numLeavesMatchesCForGalaxyNp4() {
        List<TopTree> trees = galaxyTrees(4, TopTreeTest::cStyle);
        assertEquals(428, trees.get(0).numLeaves());
    }

    @Test
    void coincidentKeysTerminate() {
        long key = 0x123456789ABL;
        List<TopTree> trees = ThreadCommunicator.map(2, c -> {
            long[] keys = new long[500];
            Arrays.fill(keys, key);
            return TopTree.determine(c, keys, keys.length, 1000);
        });
        TopTree t = trees.get(0);
        assertSameTree(t, trees.get(1));
        assertPartition(t);
        assertEquals(1000L, leafCountSum(t));
        int leaf = t.leafOf(key);
        int no = leafNodes(t)[leaf];
        assertEquals(1L, t.size(no));
        assertEquals(key, t.startKey(no));
        assertEquals(1000L, t.count(no));
        // 18 levels of 8 children below the root, one of which is split at each level but the last
        assertEquals(1 + 18 * 8, t.numNodes());
        assertEquals(7 * 18 + 1, t.numLeaves());
    }

    @Test
    void singleParticle() {
        long key = PeanoKey.CELLS - 1;
        TopTree t = single(new long[] {key}, 1);
        // threshold 1/20 < 1: every non-empty node splits down to size 1
        assertEquals(1 + 18 * 8, t.numNodes());
        assertEquals(7 * 18 + 1, t.numLeaves());
        assertPartition(t);
        assertEquals(1L, leafCountSum(t));
        assertEquals(t.numLeaves() - 1, t.leafOf(key));
    }

    @Test
    void emptyRankContributesNothing() {
        long[] all = galaxyKeysAll();
        int n = all.length;
        List<TopTree> trees = ThreadCommunicator.map(3, c -> {
            int lo = c.rank() == 0 ? 0 : (c.rank() == 1 ? n / 2 : n / 2);
            int hi = c.rank() == 0 ? n / 2 : (c.rank() == 1 ? n / 2 : n);
            long[] keys = Arrays.copyOfRange(all, lo, hi);
            return TopTree.determine(c, keys, keys.length, n);
        });
        for (TopTree t : trees) {
            assertSameTree(trees.get(0), t);
        }
        TopTree t = trees.get(0);
        assertPartition(t);
        assertEquals((long) n, leafCountSum(t));
        // the empty rank only sends zero-count blocks, so the tree is the one built from the other two
        TopTree.Leaves a = TopTree.localLeaves(Arrays.copyOfRange(all, 0, n / 2), n / 2, n, 3);
        TopTree.Leaves b = TopTree.localLeaves(Arrays.copyOfRange(all, n / 2, n), n - n / 2, n, 3);
        TopTree.Leaves e = TopTree.localLeaves(new long[0], 0, n, 3);
        assertEquals(8, e.count());
        for (int i = 0; i < e.count(); i++) {
            assertEquals(0, e.blockCount(i));
        }
        long[] sk = new long[a.count() + b.count()];
        int[] cnt = new int[sk.length];
        for (int i = 0; i < a.count(); i++) {
            sk[i] = a.startKey(i);
            cnt[i] = a.blockCount(i);
        }
        for (int i = 0; i < b.count(); i++) {
            sk[a.count() + i] = b.startKey(i);
            cnt[a.count() + i] = b.blockCount(i);
        }
        assertSameTree(t, TopTree.global(sk, cnt, sk.length, n, 3));
    }

    @Test
    void localLeavesTileTheKeySpace() {
        long[] keys = galaxyKeysAll();
        TopTree.Leaves l = TopTree.localLeaves(keys, keys.length, keys.length, 2);
        // the leaves come in node allocation order; tile them in key order
        long[][] blocks = new long[l.count()][];
        for (int i = 0; i < l.count(); i++) {
            blocks[i] = new long[] {l.startKey(i), l.size(i), l.blockCount(i)};
        }
        Arrays.sort(blocks, (x, y) -> Long.compare(x[0], y[0]));
        long next = 0;
        long sum = 0;
        for (long[] b : blocks) {
            assertEquals(next, b[0]);
            next += b[1];
            sum += b[2];
        }
        assertEquals(PeanoKey.CELLS, next);
        assertEquals(keys.length, sum);
    }

    @Test
    void overflowIsReported() {
        Random rnd = new Random(42);
        long[] keys = new long[100000];
        for (int i = 0; i < keys.length; i++) {
            keys[i] = (rnd.nextLong() >>> 10) % PeanoKey.CELLS;
        }
        // threshold 1e5 / (20 * 100 * 100) = 0.5: every non-empty node splits
        IllegalStateException ex = assertThrows(IllegalStateException.class,
                () -> TopTree.localLeaves(keys, keys.length, keys.length, 100));
        assertTrue(ex.getMessage().contains("top-tree overflow"), ex.getMessage());
    }

    @Test
    void localOverflowOnOneRankFailsEveryRank() {
        // rank 0 holds 100000 random keys, rank 1 none; with totNumPart 40 the local threshold is
        // 40 / (20 * 2 * 2) = 0.5, so rank 0 overflows MAXTOPNODES alone before the allgather
        Random rnd = new Random(42);
        long[] keys = new long[100000];
        for (int i = 0; i < keys.length; i++) {
            keys[i] = (rnd.nextLong() >>> 10) % PeanoKey.CELLS;
        }
        Throwable[] failures = new Throwable[2];
        // as Main does, every rank catches its own failure: none may be left waiting in the allgather
        ThreadCommunicator.run(2, Duration.ofSeconds(3), c -> {
            try {
                TopTree.determine(c, c.rank() == 0 ? keys : new long[0], c.rank() == 0 ? keys.length : 0, 40);
            } catch (IllegalStateException e) {
                failures[c.rank()] = e;
            }
        });
        for (int r = 0; r < 2; r++) {
            assertTrue(failures[r] != null, "rank " + r + " did not fail");
            String m = failures[r].getMessage();
            assertTrue(m.contains("top-tree overflow in the local phase") && m.contains("task 0"), m);
        }
    }

    @Test
    void leafOfRejectsKeysOutsideTheSpace() {
        TopTree t = single(new long[] {5}, 1);
        assertThrows(IllegalArgumentException.class, () -> t.leafOf(-1));
        assertThrows(IllegalArgumentException.class, () -> t.leafOf(PeanoKey.CELLS));
    }
}
