// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeevaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** Modes 0 and 1 of {@code force_treeevaluate} on a galaxy subset decomposed over thread ranks. */
class TreeWalkModesTest {

    private static final int N = 6000;
    /** Opens every node of non-zero size: a direct sum over the reachable particles. */
    private static final String DIRECT = "1e-12";
    /** Accepts the root for every target. */
    private static final String ROOT_ONLY = "1e6";

    private static Parameters params;
    private static Softening softening;
    private static List<DecomposedSet> np2;
    private static List<DecomposedSet> np3;
    private static LoadedIcs ics;
    private static int[] idx;

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        softening = Softening.create(params);
        ics = IcLoader.load(params);
        idx = DecomposedSet.firstIds(ics.particles(), N);
        np2 = decomposed(2);
        np3 = decomposed(3);
    }

    private static List<DecomposedSet> decomposed(int np) {
        return ThreadCommunicator.map(np, c -> DecomposedSet.build(c, params, softening, ics.particles(), idx));
    }

    private static TreeWalk walk(DecomposedSet s, String theta) {
        return new TreeWalk(s.tree(), s.p(), softening, params.withOverride(Param.ErrTolTheta, theta), 1.0,
                false);
    }

    private static boolean hasLeaves(TopLevel top, int task) {
        return top.lastOf(task) >= top.startOf(task);
    }

    @Test
    void mode0ExportsEveryRemoteLeafThatIsReached() {
        for (List<DecomposedSet> ranks : List.of(np2, np3)) {
            int np = ranks.size();
            for (int r = 0; r < np; r++) {
                DecomposedSet s = ranks.get(r);
                Particles p = s.p();
                TreeWalk direct = walk(s, DIRECT);
                TreeWalk rootOnly = walk(s, ROOT_ONLY);
                double[] acc = new double[3];
                boolean[] flags = new boolean[np];
                for (int i = 0; i < p.count(); i += 97) {
                    java.util.Arrays.fill(flags, false);
                    double n = direct.evaluateLocal(i, acc, true, flags);
                    // Every local particle is reached (self term included), no remote one.
                    assertEquals(p.count(), n, "np=" + np + " rank " + r + " particle " + i);
                    for (int task = 0; task < np; task++) {
                        assertEquals(task != r && hasLeaves(s.top(), task), flags[task],
                                "np=" + np + " rank " + r + " particle " + i + " flag " + task);
                    }

                    java.util.Arrays.fill(flags, false);
                    n = rootOnly.evaluateLocal(i, acc, true, flags);
                    assertEquals(1, n, "the accepted root is one interaction");
                    assertArrayEquals(new boolean[np], flags, "an accepted root exports nothing");
                }
            }
        }
    }

    @Test
    void mode1SkipsTopNodesWithoutLocalLeaf() {
        List<DecomposedSet> own = decomposed(2); // poisoned below
        DecomposedSet a = own.get(0);
        DecomposedSet b = own.get(1);
        Particles pa = a.p();
        double[] acc = new double[3];

        // Direct sum: an imported particle meets exactly the local particles of B.
        TreeWalk direct = walk(b, DIRECT);
        for (int i = 0; i < pa.count(); i += 97) {
            double n = direct.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1], pa.pos()[3 * i + 2],
                    pa.type()[i], 0.0, acc, true);
            assertEquals(b.p().count(), n, "particle " + i);
        }

        // With the real criteria, the nodes holding only remote leaves must never be read. Skipping
        // them is a short cut (below them there are only accepted top nodes, which mode 1 skips
        // anyway, and pseudo particles), so the result alone cannot show it: poison them so that
        // reading one fails (no centre of mass, infinite mass and no softening type, C's
        // endrun(986)), and the imported walk must not change by a single bit.
        TreeWalk bh = walk(b, "0.5");
        int sample = (pa.count() + 96) / 97;
        double[][] before = new double[2 * sample][3];
        double[] costBefore = new double[2 * sample];
        for (int i = 0, k = 0; i < pa.count(); i += 97, k++) {
            costBefore[2 * k] = bh.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1], pa.pos()[3 * i + 2],
                    pa.type()[i], 0.0, before[2 * k], true);
            costBefore[2 * k + 1] = bh.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1],
                    pa.pos()[3 * i + 2], pa.type()[i], 1e-3, before[2 * k + 1], false);
        }
        Octree t = b.tree();
        int poisoned = 0;
        for (int k = 0; k < t.numNodes(); k++) {
            if ((t.bitflags()[k] & 3) == 1) {
                t.sx()[k] = Double.NaN;
                t.sy()[k] = Double.NaN;
                t.sz()[k] = Double.NaN;
                t.mass()[k] = Double.POSITIVE_INFINITY;
                t.bitflags()[k] = (t.bitflags()[k] & 3) | (Octree.NO_SOFT_TYPE << 2);
                poisoned++;
            }
        }
        assertTrue(poisoned > 0, "the tree of rank 1 must have remote-only top nodes");
        for (int i = 0, k = 0; i < pa.count(); i += 97, k++) {
            double n = bh.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1], pa.pos()[3 * i + 2],
                    pa.type()[i], 0.0, acc, true);
            assertEquals(costBefore[2 * k], n);
            assertBitwise(before[2 * k], acc, "BH particle " + i);
            n = bh.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1], pa.pos()[3 * i + 2], pa.type()[i],
                    1e-3, acc, false);
            assertEquals(costBefore[2 * k + 1], n);
            assertBitwise(before[2 * k + 1], acc, "relative particle " + i);
        }
        // The poison is visible to a walk that does use those nodes: mode 0 of B.
        boolean[] flags = new boolean[2];
        assertThrows(RankLocalException.class, () -> {
            for (int i = 0; i < b.p().count(); i++) {
                bh.evaluateLocal(i, new double[3], true, flags);
            }
        });
    }

    @Test
    void mode1SkipsAcceptedTopNodeWithoutInteracting() {
        DecomposedSet a = np2.get(0);
        DecomposedSet b = np2.get(1);
        Particles pa = a.p();
        TreeWalk rootA = walk(a, ROOT_ONLY);
        TreeWalk rootB = walk(b, ROOT_ONLY);
        double[] acc = new double[3];
        boolean[] flags = new boolean[2];
        for (int i = 0; i < pa.count(); i += 97) {
            assertEquals(1, rootA.evaluateLocal(i, acc, true, flags));
            assertTrue(acc[0] != 0 || acc[1] != 0 || acc[2] != 0, "the exporter uses the root");
            double n = rootB.evaluateImported(pa.pos()[3 * i], pa.pos()[3 * i + 1], pa.pos()[3 * i + 2],
                    pa.type()[i], 0.0, acc, true);
            assertEquals(0, n, "particle " + i + ": the importer must not use the root again");
            assertArrayEquals(new double[3], acc);
        }
    }

    @Test
    void evaluateRawRejectsPseudoParticles() {
        DecomposedSet a = np2.get(0);
        TreeWalk direct = walk(a, DIRECT);
        RankLocalException e = assertThrows(RankLocalException.class,
                () -> direct.evaluateRaw(0, new double[3], true));
        assertTrue(e.getMessage().contains("pseudo particle"), e.getMessage());
    }

    private static void assertBitwise(double[] expected, double[] actual, String what) {
        for (int k = 0; k < 3; k++) {
            assertTrue(Double.isFinite(actual[k]), what);
            assertEquals(Double.doubleToRawLongBits(expected[k]), Double.doubleToRawLongBits(actual[k]), what);
        }
    }
}
