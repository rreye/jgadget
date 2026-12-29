// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (potential.c: compute_potential; forcetree.c: force_treeevaluate_potential), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.tree.DecomposedSet;
import es.udc.gac.jgadget.gravity.tree.TreePotential;
import es.udc.gac.jgadget.gravity.tree.TreeWalk;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** {@code compute_potential} with export and import on thread ranks against the same code on one rank. */
class DistributedPotentialTest {

    private static final double TOL = 1e-12;
    private static final int SMALL = 6000;
    private static final int BUFFER_MB = 25;
    private static final double G = 43007.1;
    private static final Duration TIMEOUT = Duration.ofSeconds(60);

    private static Parameters params;
    private static Softening softening;
    private static LoadedIcs ics;
    private static int[] small;
    private static Run reference;

    /** Per-ID raw potentials of a Barnes-Hut pass and of a relative-criterion pass. */
    private record Run(Map<Integer, Double> bh, Map<Integer, Double> rel, Map<Integer, Double> oldAcc,
            List<RankOut> ranks) {}

    private record RankOut(Map<Integer, Double> bh, Map<Integer, Double> rel, Map<Integer, Double> oldAcc,
            DistributedGravity.Result resultBh, DistributedGravity.Result resultRel, int levelsBh) {}

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        softening = Softening.create(params);
        ics = IcLoader.load(params);
        small = DecomposedSet.firstIds(ics.particles(), SMALL);
        reference = run(1, 0, false, null);
    }

    private static DistributedGravity create(Communicator c, DecomposedSet s, int bunchSize) {
        Particles p = s.p();
        TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, 1.0, false);
        TreePotential pot = new TreePotential(s.tree(), p, softening, params, G);
        return bunchSize == 0
                ? new DistributedGravity(c, s.tree(), s.top(), walk, pot, p, BUFFER_MB, 0.0)
                : DistributedGravity.withBunchSize(c, s.tree(), s.top(), walk, pot, p, bunchSize, 0.0);
    }

    /**
     * On {@code np} ranks: a gravity pass sets {@code oldAcc} (overwritten by ID with
     * {@code oldAccRef} if given, so that every np opens the same nodes), then the potential is
     * computed with the Barnes-Hut and with the relative criterion.
     *
     * @param bunchSize the export buffer in records, or 0 for {@code BufferSize = 25} MB
     * @param halfInactive whether the particles with odd ID are made inactive after the gravity pass
     */
    private static Run run(int np, int bunchSize, boolean halfInactive, Map<Integer, Double> oldAccRef) {
        List<RankOut> outs = ThreadCommunicator.map(np, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            DistributedGravity g = create(c, s, bunchSize);
            g.compute(0, true);
            Map<Integer, Double> oldAcc = new HashMap<>();
            for (int i = 0; i < p.count(); i++) {
                oldAcc.put(p.id()[i], p.oldAcc()[i]);
                if (oldAccRef != null) {
                    p.oldAcc()[i] = oldAccRef.get(p.id()[i]);
                }
                if (halfInactive && p.id()[i] % 2 != 0) {
                    p.tiEndStep()[i] = 1;
                }
            }
            double[] potential = new double[p.count()];
            Arrays.fill(potential, Double.NaN);
            DistributedGravity.Result r1 = g.computePotential(true, potential);
            int levels = g.lastLevelCount();
            Map<Integer, Double> bh = byId(p, potential);
            Arrays.fill(potential, Double.NaN);
            DistributedGravity.Result r2 = g.computePotential(false, potential);
            Map<Integer, Double> rel = byId(p, potential);
            return new RankOut(bh, rel, oldAcc, r1, r2, levels);
        });
        Map<Integer, Double> bh = new HashMap<>();
        Map<Integer, Double> rel = new HashMap<>();
        Map<Integer, Double> oldAcc = new HashMap<>();
        for (RankOut o : outs) {
            bh.putAll(o.bh);
            rel.putAll(o.rel);
            oldAcc.putAll(o.oldAcc);
        }
        return new Run(bh, rel, oldAcc, outs);
    }

    private static Map<Integer, Double> byId(Particles p, double[] potential) {
        Map<Integer, Double> m = new HashMap<>();
        for (int i = 0; i < p.count(); i++) {
            m.put(p.id()[i], potential[i]);
        }
        return m;
    }

    /** Largest {@code |phi - phi1| / |phi1|} over the IDs of {@code expected}. */
    private static double maxRelError(Map<Integer, Double> expected, Map<Integer, Double> actual) {
        assertEquals(expected.keySet(), actual.keySet());
        double max = 0;
        for (Map.Entry<Integer, Double> e : expected.entrySet()) {
            double p1 = e.getValue();
            double err = Math.abs(actual.get(e.getKey()) - p1) / Math.abs(p1);
            assertTrue(!Double.isNaN(err), "id " + e.getKey());
            max = Math.max(max, err);
        }
        return max;
    }

    private static long totalExports(Run r, boolean bh) {
        long n = 0;
        for (RankOut o : r.ranks) {
            n += (bh ? o.resultBh : o.resultRel).nExport();
        }
        return n;
    }

    @Test
    void potentialMatchesSingleRank() {
        assertEquals(SMALL, reference.bh.size());
        for (int np : new int[] {2, 3, 4}) {
            Run r = run(np, 0, false, reference.oldAcc);
            assertTrue(totalExports(r, true) > 0, "np=" + np + " BH must export");
            assertTrue(totalExports(r, false) > 0, "np=" + np + " relative must export");
            double eBh = maxRelError(reference.bh, r.bh);
            double eRel = maxRelError(reference.rel, r.rel);
            System.out.printf(Locale.ROOT, "potential np=%d: max rel error BH %.3e, relative %.3e, exports %d/%d%n",
                    np, eBh, eRel, totalExports(r, true), totalExports(r, false));
            assertTrue(eBh < TOL, "np=" + np + " BH: " + eBh);
            assertTrue(eRel < TOL, "np=" + np + " relative: " + eRel);
        }
    }

    @Test
    void singleRankIsTheLocalTreeSum() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            Particles p = s.p();
            DistributedGravity g = create(c, s, 0);
            g.compute(0, true);
            TreePotential local = new TreePotential(s.tree(), p, softening, params, G);
            double[] potential = new double[p.count()];
            for (boolean ubh : new boolean[] {true, false}) {
                DistributedGravity.Result r = g.computePotential(ubh, potential);
                assertEquals(0, r.nExport());
                assertEquals(1, r.iterations());
                assertEquals(p.count(), r.nTotal());
                for (int i = 0; i < p.count(); i++) {
                    double pot = (potential[i] + p.mass()[i] / softening.table(p.type()[i])) * G;
                    assertEquals(Double.doubleToRawLongBits(local.evaluate(i, ubh)), Double.doubleToRawLongBits(pot),
                            "particle " + i + " BH " + ubh);
                }
            }
        });
    }

    @Test
    void tinyBufferGivesBitIdenticalPotential() {
        int np = 3;
        Run big = run(np, 0, false, reference.oldAcc);
        Run tiny = run(np, 3 * np + 2, false, reference.oldAcc);
        RankOut r0 = tiny.ranks.get(0);
        int iterations = r0.resultBh.iterations();
        for (RankOut o : tiny.ranks) {
            assertEquals(iterations, o.resultBh.iterations(), "same rounds on all ranks");
            assertEquals(r0.levelsBh, o.levelsBh, "same levels on all ranks");
        }
        System.out.printf(Locale.ROOT, "tiny buffer potential: BH %d rounds, %d levels; relative %d rounds%n",
                iterations, r0.levelsBh, r0.resultRel.iterations());
        assertTrue(iterations > 1, "the tiny buffer must need several rounds: " + iterations);
        assertTrue(r0.resultRel.iterations() > 1, "relative: " + r0.resultRel.iterations());
        assertTrue(r0.levelsBh > iterations, "some round must need several levels");
        assertEquals(1, big.ranks.get(0).resultBh.iterations());
        assertBitIdentical(big.bh, tiny.bh, "BH");
        assertBitIdentical(big.rel, tiny.rel, "relative");
    }

    private static void assertBitIdentical(Map<Integer, Double> a, Map<Integer, Double> b, String what) {
        assertEquals(a.keySet(), b.keySet());
        for (Map.Entry<Integer, Double> e : a.entrySet()) {
            assertEquals(Double.doubleToRawLongBits(e.getValue()), Double.doubleToRawLongBits(b.get(e.getKey())),
                    what + " id " + e.getKey());
        }
    }

    @Test
    void potentialUsesAllParticlesNotOnlyActive() {
        Run all = run(3, 0, false, reference.oldAcc);
        Run half = run(3, 0, true, reference.oldAcc);
        for (RankOut o : half.ranks) {
            assertEquals(SMALL, o.resultBh.nTotal());
            assertEquals(SMALL, o.resultRel.nTotal());
        }
        assertEquals(SMALL, half.bh.size());
        assertBitIdentical(all.bh, half.bh, "BH");
        assertBitIdentical(all.rel, half.rel, "relative");
    }

    @Test
    void rejectsShortPotentialArray() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            DistributedGravity g = create(c, s, 0);
            assertThrows(RankLocalException.class, () -> g.computePotential(true, new double[s.p().count() - 1]));
        });
    }

    @Test
    void potentialNeedsAPotentialWalk() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            DecomposedSet s = DecomposedSet.build(c, params, softening, ics.particles(), small);
            TreeWalk walk = new TreeWalk(s.tree(), s.p(), softening, params, 1.0, false);
            DistributedGravity g = new DistributedGravity(c, s.tree(), s.top(), walk, s.p(), BUFFER_MB);
            assertThrows(IllegalStateException.class, () -> g.computePotential(true, new double[s.p().count()]));
        });
    }
}
