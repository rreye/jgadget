// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (gravtree.c: gravity_tree; forcetree.c: force_treeevaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.pm.LongRange;
import es.udc.gac.jgadget.gravity.pm.PmRegion;
import es.udc.gac.jgadget.gravity.pm.ShortRangeTable;
import es.udc.gac.jgadget.gravity.tree.DecomposedSet;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.gravity.tree.TreeWalk;
import es.udc.gac.jgadget.gravity.tree.TreeWalkShortRange;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** {@code gravity_tree} with export and import on thread ranks against the same code on one rank. */
class DistributedGravityTest {

    private static final double TOL = 1e-12;
    private static final int SMALL = 6000;
    private static final int BUFFER_MB = 25;
    private static final Duration TIMEOUT = Duration.ofSeconds(60);

    private static Parameters params;
    private static Softening softening;
    private static LoadedIcs ics;
    private static int[] small;
    private static int[] all;
    private static final Map<String, Run> REFERENCE = new HashMap<>();

    /** Which particles are active: by the rank that holds them after the decomposition, and their ID. */
    @FunctionalInterface
    private interface Active {
        boolean test(int rank, int id);
    }

    private static final Active ALL = (rank, id) -> true;

    /** Per-ID outputs of the Barnes-Hut pass and of the following relative-criterion pass. */
    private record Run(Map<Integer, double[]> bh, Map<Integer, double[]> rel, Map<Integer, Double> oldAcc,
            Map<Integer, Double> costBh, Map<Integer, Double> costRel, List<RankOut> ranks) {}

    private record RankOut(Map<Integer, double[]> bh, Map<Integer, double[]> rel, Map<Integer, Double> oldAcc,
            Map<Integer, Double> costBh, Map<Integer, Double> costRel, DistributedGravity.Result resultBh,
            DistributedGravity.Result resultRel, int levelsBh, int levelsRel) {}

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        softening = Softening.create(params);
        ics = IcLoader.load(params);
        small = DecomposedSet.firstIds(ics.particles(), SMALL);
        all = DecomposedSet.firstIds(ics.particles(), ics.particles().count());
    }

    /**
     * Runs a Barnes-Hut pass and then a relative-criterion pass on {@code np} ranks. Before the
     * second pass {@code oldAcc} is overwritten by ID with {@code oldAccRef} if given, so that every
     * np opens the same nodes.
     *
     * @param bunchSize the export buffer in records, or 0 for {@code BufferSize = 25} MB
     */
    private static Run run(int np, int[] idx, int bunchSize, Active active, Map<Integer, Double> oldAccRef) {
        List<RankOut> outs = ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), idx);
            Particles p = s.p();
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
            DistributedGravity g = bunchSize == 0
                    ? new DistributedGravity(c, s.tree(), s.top(), walk, p, BUFFER_MB)
                    : DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, p, bunchSize, 0.0);
            for (int i = 0; i < p.count(); i++) {
                p.tiEndStep()[i] = active.test(c.rank(), p.id()[i]) ? 0 : 1;
            }
            Map<Integer, double[]> bh = new HashMap<>();
            Map<Integer, double[]> rel = new HashMap<>();
            Map<Integer, Double> oldAcc = new HashMap<>();
            Map<Integer, Double> costBh = new HashMap<>();
            Map<Integer, Double> costRel = new HashMap<>();
            DistributedGravity.Result r1 = g.compute(0, true);
            int levels1 = g.lastLevelCount();
            collect(p, bh, costBh);
            for (int i = 0; i < p.count(); i++) {
                if (p.tiEndStep()[i] == 0) {
                    oldAcc.put(p.id()[i], p.oldAcc()[i]);
                    if (oldAccRef != null) {
                        p.oldAcc()[i] = oldAccRef.get(p.id()[i]);
                    }
                }
            }
            DistributedGravity.Result r2 = g.compute(0, false);
            int levels2 = g.lastLevelCount();
            collect(p, rel, costRel);
            return new RankOut(bh, rel, oldAcc, costBh, costRel, r1, r2, levels1, levels2);
        });
        Map<Integer, double[]> bh = new HashMap<>();
        Map<Integer, double[]> rel = new HashMap<>();
        Map<Integer, Double> oldAcc = new HashMap<>();
        Map<Integer, Double> costBh = new HashMap<>();
        Map<Integer, Double> costRel = new HashMap<>();
        for (RankOut o : outs) {
            bh.putAll(o.bh);
            rel.putAll(o.rel);
            oldAcc.putAll(o.oldAcc);
            costBh.putAll(o.costBh);
            costRel.putAll(o.costRel);
        }
        return new Run(bh, rel, oldAcc, costBh, costRel, outs);
    }

    private static void collect(Particles p, Map<Integer, double[]> acc, Map<Integer, Double> cost) {
        for (int i = 0; i < p.count(); i++) {
            if (p.tiEndStep()[i] == 0) {
                acc.put(p.id()[i], new double[] {p.gravAccel()[3 * i], p.gravAccel()[3 * i + 1],
                        p.gravAccel()[3 * i + 2]});
                cost.put(p.id()[i], p.gravCost()[i]);
            }
        }
    }

    /** The one-rank run of the subset, with every particle active (cached). */
    private static Run reference(int[] idx) {
        return REFERENCE.computeIfAbsent(idx == small ? "small" : "all", k -> run(1, idx, 0, ALL, null));
    }

    /** Largest {@code |a - a1| / |a1|} over the IDs of {@code expected}. */
    private static double maxRelError(Map<Integer, double[]> expected, Map<Integer, double[]> actual) {
        assertEquals(expected.keySet(), actual.keySet());
        double max = 0;
        for (Map.Entry<Integer, double[]> e : expected.entrySet()) {
            double[] a1 = e.getValue();
            double[] a = actual.get(e.getKey());
            double dx = a[0] - a1[0];
            double dy = a[1] - a1[1];
            double dz = a[2] - a1[2];
            double err = Math.sqrt(dx * dx + dy * dy + dz * dz)
                    / Math.sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
            max = Math.max(max, err);
        }
        return max;
    }

    private static long totalExports(Run r) {
        long n = 0;
        for (RankOut o : r.ranks) {
            n += o.resultBh.nExport();
        }
        return n;
    }

    private static void assertMatches(Run ref, Run run, String what) {
        double eBh = maxRelError(ref.bh, run.bh);
        double eRel = maxRelError(ref.rel, run.rel);
        System.out.printf(Locale.ROOT, "%s: max rel error BH %.3e, relative %.3e, exports %d%n", what, eBh, eRel,
                totalExports(run));
        assertTrue(eBh < TOL, what + " BH: " + eBh);
        assertTrue(eRel < TOL, what + " relative: " + eRel);
    }

    @Test
    void forcesMatchSingleRank() {
        Run ref = reference(small);
        for (int np : new int[] {2, 3}) {
            Run r = run(np, small, 0, ALL, ref.oldAcc);
            assertTrue(totalExports(r) > 0, "np=" + np + " must export");
            for (RankOut o : r.ranks) {
                assertEquals(SMALL, o.resultBh.nTotal());
            }
            assertMatches(ref, r, "6000 np=" + np);
        }
        Run refAll = reference(all);
        Run r4 = run(4, all, 0, ALL, refAll.oldAcc);
        assertMatches(refAll, r4, "60000 np=4");
    }

    @Test
    void singleRankEqualsLocalWalk() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
            DistributedGravity g = new DistributedGravity(c, s.tree(), s.top(), walk, p, BUFFER_MB);
            DistributedGravity.Result r = g.compute(0, true);
            assertEquals(0, r.nExport());
            assertEquals(1, r.iterations());
            double[] acc = new double[3];
            double sum = 0;
            for (int i = 0; i < p.count(); i++) {
                double cost = walk.evaluateRaw(i, acc, true);
                sum += cost;
                assertEquals(cost, p.gravCost()[i]);
                for (int k = 0; k < 3; k++) {
                    assertEquals(Double.doubleToRawLongBits(acc[k]),
                            Double.doubleToRawLongBits(p.gravAccel()[3 * i + k]), "particle " + i);
                }
                assertEquals(Math.sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]), p.oldAcc()[i]);
            }
            assertEquals(sum, r.interactions());
        });
    }

    @Test
    void tinyBufferGivesBitIdenticalForces() {
        int np = 3;
        Run ref = reference(small);
        Run big = run(np, small, 0, ALL, ref.oldAcc);
        Run tiny = run(np, small, 3 * np + 2, ALL, ref.oldAcc);
        RankOut r0 = tiny.ranks.get(0);
        int iterations = r0.resultBh.iterations();
        int levels = r0.levelsBh;
        for (RankOut o : tiny.ranks) {
            assertEquals(iterations, o.resultBh.iterations(), "same rounds on all ranks");
            assertEquals(levels, o.levelsBh, "same levels on all ranks");
        }
        System.out.printf(Locale.ROOT, "tiny buffer: BH %d rounds, %d levels; relative %d rounds, %d levels%n",
                iterations, levels, r0.resultRel.iterations(), r0.levelsRel);
        assertTrue(iterations > 1, "the tiny buffer must need several rounds: " + iterations);
        assertTrue(levels > iterations, "some round must need several levels: " + levels + " levels in "
                + iterations + " rounds");
        assertEquals(1, big.ranks.get(0).resultBh.iterations());
        assertBitIdentical(big.bh, tiny.bh, "BH");
        assertBitIdentical(big.rel, tiny.rel, "relative");
        assertEquals(big.costBh, tiny.costBh);
        assertEquals(big.costRel, tiny.costRel);
        assertEquals(big.oldAcc, tiny.oldAcc);
    }

    private static void assertBitIdentical(Map<Integer, double[]> a, Map<Integer, double[]> b, String what) {
        assertEquals(a.keySet(), b.keySet());
        for (Map.Entry<Integer, double[]> e : a.entrySet()) {
            double[] x = e.getValue();
            double[] y = b.get(e.getKey());
            for (int k = 0; k < 3; k++) {
                assertEquals(Double.doubleToRawLongBits(x[k]), Double.doubleToRawLongBits(y[k]),
                        what + " id " + e.getKey() + " component " + k);
            }
        }
    }

    @Test
    void rankWithNoActiveParticlesStillParticipates() {
        Active onlyRank1 = (rank, id) -> rank == 1;
        Run first = run(3, small, 0, onlyRank1, null);
        Set<Integer> ids = new HashSet<>(first.bh.keySet());
        assertTrue(!ids.isEmpty() && ids.size() < SMALL);
        assertTrue(first.ranks.get(0).bh.isEmpty() && first.ranks.get(2).bh.isEmpty());
        Run ref = run(1, small, 0, (rank, id) -> ids.contains(id), null);
        Run r = run(3, small, 0, onlyRank1, ref.oldAcc);
        for (RankOut o : r.ranks) {
            assertEquals(ids.size(), o.resultBh.nTotal());
        }
        assertEquals(0, r.ranks.get(0).resultBh.nExport());
        assertTrue(r.ranks.get(1).resultBh.nExport() > 0);
        assertMatches(ref, r, "only rank 1 active np=3");
    }

    @Test
    void np3AndNp5CoverAllPairs() {
        Run ref = reference(small);
        for (int np : new int[] {3, 5}) {
            Run r = run(np, small, 0, ALL, ref.oldAcc);
            for (RankOut o : r.ranks) {
                assertTrue(o.resultBh.nExport() > 0, "np=" + np + ": every rank exports");
            }
            assertMatches(ref, r, "6000 np=" + np);
        }
    }

    @Test
    void gravCostIncludesRemoteInteractions() {
        Run ref = reference(small);
        Run r = run(2, small, 0, ALL, ref.oldAcc);
        double sum1 = 0;
        double sum2 = 0;
        for (int id : ref.costBh.keySet()) {
            sum1 += ref.costBh.get(id);
            double c2 = r.costBh.get(id);
            sum2 += c2;
            assertTrue(c2 > 0, "id " + id);
            assertEquals(Math.rint(c2), c2, "an integer count");
        }
        assertTrue(sum2 >= sum1, "np=2 " + sum2 + " < np=1 " + sum1);
        double interactions = 0;
        for (RankOut o : r.ranks) {
            interactions += o.resultBh.interactions();
        }
        assertEquals(sum2, interactions, "the per-rank cost totals add up to the particle costs");
    }

    @Test
    void comovingTermIsAddedBeforeOldAcc() {
        double fac = 0.37;
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
            DistributedGravity plain = DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, p, 20000, 0.0);
            DistributedGravity comoving = DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, p, 20000,
                    fac);
            plain.compute(0, true);
            double[] a0 = java.util.Arrays.copyOf(p.gravAccel(), 3 * p.count());
            comoving.compute(0, true);
            for (int i = 0; i < p.count(); i++) {
                double[] a = new double[3];
                for (int k = 0; k < 3; k++) {
                    a[k] = a0[3 * i + k] + fac * p.pos()[3 * i + k];
                    assertEquals(Double.doubleToRawLongBits(a[k]),
                            Double.doubleToRawLongBits(p.gravAccel()[3 * i + k]), "particle " + i);
                }
                assertEquals(Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), p.oldAcc()[i]);
            }
        });
    }

    @Test
    void rejectsTreeBuiltWithAnotherTopLevel() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            TreeWalk walk = new TreeWalk(s.tree(), s.p(), softening, params, 1.0, false);
            TopLevel other = TopLevel.single(s.p(), s.p().count());
            assertThrows(RankLocalException.class,
                    () -> new DistributedGravity(c, s.tree(), other, walk, s.p(), BUFFER_MB));
        });
    }

    /** Per-ID {@code gravAccel} of a Barnes-Hut pass with a buffer of {@code mb} MB, and the rounds of the pass. */
    private record Sized(Map<Integer, double[]> acc, int bunchSize, int iterations) {}

    /**
     * {@code mode} 0 builds the exporter with the constructor without {@code unequalSoftenings}, 1 with
     * {@code unequalSoftenings = true} and 2 with {@code false}.
     */
    private static Sized sized(int np, int mb, int mode) {
        List<Sized> outs = ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), all);
            Particles p = s.p();
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
            DistributedGravity g = mode == 0
                    ? new DistributedGravity(c, s.tree(), s.top(), walk, p, mb)
                    : new DistributedGravity(c, s.tree(), s.top(), walk, p, mb, 0.0, mode == 1);
            DistributedGravity.Result r = g.compute(0, true);
            Map<Integer, double[]> acc = new HashMap<>();
            collect(p, acc, new HashMap<>());
            return new Sized(acc, g.bunchSize(), r.iterations());
        });
        Map<Integer, double[]> acc = new HashMap<>();
        for (Sized o : outs) {
            acc.putAll(o.acc());
        }
        return new Sized(acc, outs.get(0).bunchSize(), outs.get(0).iterations());
    }

    /**
     * The exporter is sized by {@code BunchSizes.force(mb, unequalSoftenings)}; the constructor without
     * {@code unequalSoftenings} uses the 40-byte-record size. The size only changes the number of export rounds:
     * np = 1, 2, 3 give the accelerations of that constructor to 1e-12 (with 1 MB of buffer, so that the rounds can
     * differ).
     */
    @Test
    void bunchSizeForceUsesUnequalSoftenings() {
        int mb = 1;
        for (int np : new int[] {1, 2, 3}) {
            Sized byDefault = sized(np, mb, 0);
            Sized unequal = sized(np, mb, 1);
            Sized equal = sized(np, mb, 2);
            assertEquals(BunchSizes.force(mb, true), byDefault.bunchSize(), "np " + np);
            assertEquals(BunchSizes.force(mb, true), unequal.bunchSize(), "np " + np);
            assertEquals(BunchSizes.force(mb, false), equal.bunchSize(), "np " + np);
            assertEquals(byDefault.acc().keySet(), equal.acc().keySet());
            for (Map.Entry<Integer, double[]> e : byDefault.acc().entrySet()) {
                for (int k = 0; k < 3; k++) {
                    double a = e.getValue()[k];
                    assertEquals(a, equal.acc().get(e.getKey())[k], TOL * Math.max(1, Math.abs(a)),
                            "np " + np + " id " + e.getKey() + " axis " + k);
                    assertEquals(a, unequal.acc().get(e.getKey())[k], TOL * Math.max(1, Math.abs(a)));
                }
            }
            assertTrue(equal.iterations() <= unequal.iterations(),
                    "np " + np + ": a larger buffer needs no more rounds");
        }
    }

    /**
     * With {@code enablePm(g)}, {@code oldAcc} is {@code |gravAccel + gravPM / g|} (gravtree.c:305-317) and
     * {@code gravAccel} itself is the tree sum alone. The {@code gravPM} given is the plain pass's acceleration
     * rotated by one component and scaled by {@code g}, so that it changes every {@code oldAcc}.
     */
    @Test
    void oldAccIncludesGravPM() {
        double g = 2.5;
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
            DistributedGravity plain = new DistributedGravity(c, s.tree(), s.top(), walk, p, BUFFER_MB);
            DistributedGravity pm = new DistributedGravity(c, s.tree(), s.top(), walk, p, BUFFER_MB);
            pm.enablePm(g);
            plain.compute(0, true);
            double[] a0 = java.util.Arrays.copyOf(p.gravAccel(), 3 * p.count());
            double[] oldAcc0 = java.util.Arrays.copyOf(p.oldAcc(), p.count());
            for (int i = 0; i < p.count(); i++) {
                for (int k = 0; k < 3; k++) {
                    p.gravPM()[3 * i + k] = g * a0[3 * i + (k + 1) % 3];
                }
            }
            // the same oldAcc as the plain pass, so that the walk opens the same nodes
            System.arraycopy(oldAcc0, 0, p.oldAcc(), 0, p.count());
            pm.compute(0, true);
            int changed = 0;
            for (int i = 0; i < p.count(); i++) {
                double[] a = new double[3];
                for (int k = 0; k < 3; k++) {
                    assertEquals(Double.doubleToRawLongBits(a0[3 * i + k]),
                            Double.doubleToRawLongBits(p.gravAccel()[3 * i + k]), "gravAccel " + i);
                    a[k] = p.gravAccel()[3 * i + k] + p.gravPM()[3 * i + k] / g;
                }
                double expected = Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                assertEquals(expected, p.oldAcc()[i], Math.ulp(expected), "oldAcc " + i);
                if (Math.abs(p.oldAcc()[i] - oldAcc0[i]) > 1e-6 * oldAcc0[i]) {
                    changed++;
                }
            }
            assertTrue(changed > p.count() / 2, "gravPM must change oldAcc: " + changed + " of " + p.count());
        });
    }

    /** With PMGRID the comoving term is in gravPM: an instance that adds it to the tree pass refuses PM. */
    @Test
    void enablePmRejectsComoving() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            TreeWalk walk = new TreeWalk(s.tree(), s.p(), softening, params, 1.0, false);
            DistributedGravity comoving = DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, s.p(), 20000,
                    0.37);
            assertThrows(IllegalStateException.class, () -> comoving.enablePm(1.0));
            DistributedGravity plain = DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, s.p(), 20000,
                    0.0);
            plain.enablePm(1.0);
        });
    }

    /** NaN is the internal "PM disabled" marker, so enablePm refuses a G that is not finite and positive. */
    @Test
    void enablePmRejectsInvalidG() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            TreeWalk walk = new TreeWalk(s.tree(), s.p(), softening, params, 1.0, false);
            DistributedGravity g = DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, s.p(), 20000, 0.0);
            for (double bad : new double[] {Double.NaN, 0.0, -1.0, Double.POSITIVE_INFINITY}) {
                IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> g.enablePm(bad));
                assertTrue(e.getMessage().contains(String.valueOf(bad)), e.getMessage());
            }
            g.enablePm(1.0);
        });
    }

    /** Per-ID outputs of the short-range passes and the PM force of one TreePM run, and the exports of each rank. */
    private record PmRun(Map<Integer, double[]> bh, Map<Integer, double[]> rel, Map<Integer, double[]> pm,
            Map<Integer, Double> oldAcc, List<int[]> exports) {}

    /**
     * A TreePM force computation on {@code np} ranks, as {@code compute_accelerations} at step 0: the PM force
     * ({@link LongRange}, {@code PMGRID=16}, {@code ENLARGEREGION=1.2}, G = 1), then a Barnes-Hut and a
     * relative-criterion short-range pass through {@link DistributedGravity} with {@code enablePm}. Before the second
     * pass {@code oldAcc} is overwritten by ID with {@code oldAccRef} if given, so that every np opens the same nodes.
     */
    private static PmRun runPm(int np, Map<Integer, Double> oldAccRef) {
        List<Object[]> outs = ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            LongRange lr = new LongRange(c, p, 16, 1.2, 1.0, 0.1, 0.0, 0.0, false);
            PmRegion region = lr.initRegion();
            lr.force();
            TreeWalkShortRange walk = new TreeWalkShortRange(s.tree(), p, softening, params, 1.0,
                    ShortRangeTable.force());
            walk.setSplit(region.asmth(), region.rcut());
            DistributedGravity g = new DistributedGravity(c, s.tree(), s.top(), walk, p, BUFFER_MB);
            g.enablePm(1.0);
            Map<Integer, double[]> bh = new HashMap<>();
            Map<Integer, double[]> rel = new HashMap<>();
            Map<Integer, double[]> pm = new HashMap<>();
            Map<Integer, Double> oldAcc = new HashMap<>();
            DistributedGravity.Result r1 = g.compute(0, true);
            collect(p, bh, new HashMap<>());
            for (int i = 0; i < p.count(); i++) {
                oldAcc.put(p.id()[i], p.oldAcc()[i]);
                if (oldAccRef != null) {
                    p.oldAcc()[i] = oldAccRef.get(p.id()[i]);
                }
                pm.put(p.id()[i], new double[] {p.gravPM()[3 * i], p.gravPM()[3 * i + 1], p.gravPM()[3 * i + 2]});
            }
            DistributedGravity.Result r2 = g.compute(0, false);
            collect(p, rel, new HashMap<>());
            return new Object[] {bh, rel, pm, oldAcc, new int[] {r1.nExport(), r2.nExport()}};
        });
        Map<Integer, double[]> bh = new HashMap<>();
        Map<Integer, double[]> rel = new HashMap<>();
        Map<Integer, double[]> pm = new HashMap<>();
        Map<Integer, Double> oldAcc = new HashMap<>();
        List<int[]> exports = new java.util.ArrayList<>();
        for (Object[] o : outs) {
            @SuppressWarnings("unchecked")
            Map<Integer, double[]> b = (Map<Integer, double[]>) o[0];
            @SuppressWarnings("unchecked")
            Map<Integer, double[]> r = (Map<Integer, double[]>) o[1];
            @SuppressWarnings("unchecked")
            Map<Integer, double[]> m = (Map<Integer, double[]>) o[2];
            @SuppressWarnings("unchecked")
            Map<Integer, Double> a = (Map<Integer, Double>) o[3];
            bh.putAll(b);
            rel.putAll(r);
            pm.putAll(m);
            oldAcc.putAll(a);
            exports.add((int[]) o[4]);
        }
        return new PmRun(bh, rel, pm, oldAcc, exports);
    }

    /** Largest {@code |a - a1|} over the IDs of {@code expected}, divided by the largest {@code |a1|}. */
    private static double maxErrorOfMax(Map<Integer, double[]> expected, Map<Integer, double[]> actual) {
        assertEquals(expected.keySet(), actual.keySet());
        double maxErr = 0;
        double maxRef = 0;
        for (Map.Entry<Integer, double[]> e : expected.entrySet()) {
            double[] a1 = e.getValue();
            double[] a = actual.get(e.getKey());
            double dx = a[0] - a1[0];
            double dy = a[1] - a1[1];
            double dz = a[2] - a1[2];
            maxErr = Math.max(maxErr, Math.sqrt(dx * dx + dy * dy + dz * dz));
            maxRef = Math.max(maxRef, Math.sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]));
        }
        return maxErr / maxRef;
    }

    /**
     * The short-range walk through {@link DistributedGravity} (pseudo particles in mode 0, imported particles in mode
     * 1) and the PM force on 2, 3 and 4 ranks give, per particle, the one-rank result to 1e-12 of the largest value.
     * Every rank exports in the Barnes-Hut pass, so the export paths of the short-range walk are exercised.
     */
    @Test
    void distributedShortRangeMatchesSingleRank() {
        PmRun ref = runPm(1, null);
        assertEquals(SMALL, ref.pm.size());
        assertTrue(maxErrorOfMax(ref.bh, ref.rel) > 0, "the two criteria differ");
        for (int np : new int[] {1, 2, 3, 4}) {
            PmRun r = runPm(np, ref.oldAcc);
            double eBh = maxErrorOfMax(ref.bh, r.bh);
            double eRel = maxErrorOfMax(ref.rel, r.rel);
            double ePm = maxErrorOfMax(ref.pm, r.pm);
            long exported = 0;
            for (int[] e : r.exports) {
                exported += e[0];
            }
            System.out.printf(Locale.ROOT, "TreePM np=%d: short-range BH %.3e, relative %.3e, pm %.3e, exports %d%n",
                    np, eBh, eRel, ePm, exported);
            assertTrue(eBh < TOL, "np=" + np + " BH: " + eBh);
            assertTrue(eRel < TOL, "np=" + np + " relative: " + eRel);
            assertTrue(ePm < TOL, "np=" + np + " pm: " + ePm);
            if (np > 1) {
                for (int k = 0; k < np; k++) {
                    assertTrue(r.exports.get(k)[0] > 0, "np=" + np + ": rank " + k + " exports");
                }
            }
        }
    }
}
