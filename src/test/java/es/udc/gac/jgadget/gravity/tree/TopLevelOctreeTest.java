// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class TopLevelOctreeTest {

    private static final double ALLOC_FACTOR = 1.5;

    private static Parameters params;
    private static Softening softening;
    private static LoadedIcs ics;
    private static List<Rank> np1;
    private static List<Rank> np3;

    /** One rank after the decomposition of galaxy and the tree build. */
    private record Rank(DomainDecomposition d, Particles p, TopLevel top, Octree t) {}

    @BeforeAll
    static void load() throws Exception {
        params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        softening = Softening.create(params);
        ics = IcLoader.load(params);
        np1 = galaxy(1);
        np3 = galaxy(3);
    }

    /** Galaxy decomposed on {@code np} thread ranks, then one tree per rank with its top level. */
    private static List<Rank> galaxy(int np) {
        long tot = ics.particles().count();
        return ThreadCommunicator.map(np, c -> {
            Particles p = TestDistributions.subset(ics.particles(), TestDistributions.cStyle(ics, c.rank(), np),
                    Particles.maxPart(1.5, tot, np));
            DomainDecomposition d = new DomainDecomposition(c, params, tot);
            d.decompose(p);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
            Octree t = Octree.build(p, softening, p.count(), ALLOC_FACTOR, top);
            return new Rank(d, p, top, t);
        });
    }

    /** The synthetic set of the regression oracle (src/test/resources/tree/single_root_acc.txt). */
    private static Particles synthetic(int n) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(20261118L);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = 100.0 * (rnd.nextDouble() - 0.5);
                p.vel()[3 * i + k] = rnd.nextGaussian();
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 2));
        }
        // Close pairs inside the softening and a few coincident particles.
        for (int i = 0; i < 40; i += 2) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * (i + 1) + k] = p.pos()[3 * i + k] + 0.05 * (i + 1) * (k + 1) / 40.0;
            }
        }
        for (int i = 41; i < 45; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = p.pos()[3 * 40 + k];
            }
        }
        return p;
    }

    /** Barnes-Hut pass, then the relative criterion with oldAcc = |BH|, as the oracle was recorded. */
    private static double[][] recordedAccelerations(Octree t, Particles p, int n) {
        TreeWalk w = new TreeWalk(t, p, softening, params, 43007.1, false);
        double[][] acc = new double[n][6];
        double[] a = new double[3];
        for (int i = 0; i < n; i++) {
            w.evaluateRaw(i, a, true);
            System.arraycopy(a, 0, acc[i], 0, 3);
        }
        for (int i = 0; i < n; i++) {
            p.oldAcc()[i] = Math.sqrt(acc[i][0] * acc[i][0] + acc[i][1] * acc[i][1] + acc[i][2] * acc[i][2]);
        }
        for (int i = 0; i < n; i++) {
            w.evaluateRaw(i, a, false);
            System.arraycopy(a, 0, acc[i], 3, 3);
        }
        return acc;
    }

    private static void assertMatchesOracle(double[][] acc) throws Exception {
        List<String> lines = Files.readAllLines(TestResources.path("tree/single_root_acc.txt"));
        int i = 0;
        for (String line : lines) {
            if (line.startsWith("#")) {
                continue;
            }
            String[] f = line.trim().split("\\s+");
            assertEquals(6, f.length);
            for (int k = 0; k < 6; k++) {
                assertEquals(Double.doubleToRawLongBits(Double.parseDouble(f[k])),
                        Double.doubleToRawLongBits(acc[i][k]), "particle " + i + " component " + k);
            }
            i++;
        }
        assertEquals(acc.length, i);
    }

    @Test
    void singleLeafTopLevelMatchesRecordedWalk() throws Exception {
        int n = 2000;
        Particles p = synthetic(n);
        Octree t = Octree.build(p, softening, n, 1.5, TopLevel.single(p, n));
        assertEquals(1, t.numTopLeaves());
        assertEquals(t.rootNode(), t.domainNodeIndex()[0]);
        assertMatchesOracle(recordedAccelerations(t, p, n));

        // The four-argument build delegates to the same builder (fresh particles: coincident
        // insertions change gravCost).
        Particles q = synthetic(n);
        assertMatchesOracle(recordedAccelerations(Octree.build(q, softening, n, 1.5), q, n));
    }

    @Test
    void topNodesCoverEveryLeaf() {
        for (List<Rank> ranks : List.of(np1, np3)) {
            for (Rank r : ranks) {
                Octree t = r.t;
                TopLevel top = r.top;
                int base = t.firstNode();
                int nLeaves = r.d.topTree().numLeaves();
                assertEquals(nLeaves, t.numTopLeaves());
                assertEquals(nLeaves, top.numLeaves());
                if (ranks.size() == 3) {
                    assertTrue(top.myLast() - top.myStart() + 1 < nLeaves, "np=3 must have remote leaves");
                }
                Map<Integer, Integer> leafOfNode = leafNodes(t);
                assertEquals(nLeaves, leafOfNode.size(), "leaf nodes are not distinct");
                double[] c = new double[3];
                int remote = 0;
                for (int leaf = 0; leaf < nLeaves; leaf++) {
                    int no = t.domainNodeIndex()[leaf];
                    assertTrue(no >= base && no < base + t.numNodes(), "leaf " + leaf + " node " + no);
                    int k = no - base;
                    c[0] = t.cx()[k];
                    c[1] = t.cy()[k];
                    c[2] = t.cz()[k];
                    assertEquals(leaf, top.leafOf(c, 0), "centre of the node of leaf " + leaf);
                    if (!top.isLocal(leaf)) {
                        remote++;
                        // One pseudo particle, octant 0 of its own (otherwise empty) leaf node.
                        assertEquals(t.pseudoBase() + leaf, t.suns()[8 * k]);
                        for (int j = 1; j < 8; j++) {
                            assertEquals(-1, t.suns()[8 * k + j], "remote leaf " + leaf + " slot " + j);
                        }
                    }
                }
                int pseudos = 0;
                for (int k = 0; k < t.numNodes(); k++) {
                    for (int j = 0; j < 8; j++) {
                        if (t.suns()[8 * k + j] >= t.pseudoBase()) {
                            pseudos++;
                        }
                    }
                }
                assertEquals(remote, pseudos);
                assertEquals(nLeaves - (top.myLast() - top.myStart() + 1), remote);

                // Every local particle hangs from the node of its own (local) top leaf.
                for (int i = 0; i < r.p.count(); i++) {
                    int no = t.particleFather()[i];
                    while (!leafOfNode.containsKey(no)) {
                        no = t.father()[no - base];
                        assertTrue(no >= 0, "particle " + i + " is not below a top leaf");
                    }
                    int leaf = top.leafOf(r.p.pos(), i);
                    assertEquals(t.domainNodeIndex()[leaf], no, "particle " + i);
                    assertTrue(top.isLocal(leaf), "particle " + i + " in remote leaf " + leaf);
                }
            }
        }
    }

    @Test
    void walkVisitsEveryLocalParticleOnce() {
        for (List<Rank> ranks : List.of(np1, np3)) {
            for (Rank r : ranks) {
                Octree t = r.t;
                int n = r.p.count();
                int nLeaves = t.numTopLeaves();
                int[] seen = new int[n];
                int[] seenPseudo = new int[nLeaves];
                int no = t.rootNode();
                long steps = 0;
                while (no >= 0) {
                    assertTrue(++steps <= (long) n + t.numNodes() + nLeaves, "next chain does not terminate");
                    if (no < t.firstNode()) {
                        seen[no]++;
                        no = t.nextNode()[no];
                    } else if (no < t.pseudoBase()) {
                        no = t.next()[no - t.firstNode()];
                    } else {
                        seenPseudo[no - t.pseudoBase()]++;
                        no = t.nextNode()[no - t.maxNodes()];
                    }
                }
                for (int i = 0; i < n; i++) {
                    assertEquals(1, seen[i], "particle " + i);
                }
                for (int leaf = 0; leaf < nLeaves; leaf++) {
                    assertEquals(r.top.isLocal(leaf) ? 0 : 1, seenPseudo[leaf], "pseudo particle " + leaf);
                }
            }
        }
    }

    @Test
    void bitflagsMarkTopNodesAndLocalPaths() {
        for (List<Rank> ranks : List.of(np1, np3)) {
            for (Rank r : ranks) {
                Octree t = r.t;
                int base = t.firstNode();
                boolean[] top = new boolean[t.numNodes()];
                boolean[] local = new boolean[t.numNodes()];
                for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                    for (int no = t.domainNodeIndex()[leaf]; no >= 0; no = t.father()[no - base]) {
                        top[no - base] = true;
                        if (r.top.isLocal(leaf)) {
                            local[no - base] = true;
                        }
                    }
                }
                Soft soft = softRange(t, r.p);
                for (int k = 0; k < t.numNodes(); k++) {
                    int bf = t.bitflags()[k];
                    assertEquals(top[k], Octree.isTopNode(bf), "bit 0 of node " + k);
                    assertEquals(local[k], Octree.hasLocalLeaf(bf), "bit 1 of node " + k);
                    assertEquals(0, bf & ~63, "unexpected bits in node " + k);
                    if (soft.count[k] == 0) {
                        assertEquals(Octree.NO_SOFT_TYPE, Octree.maxSoftType(bf), "node " + k);
                        assertFalse(Octree.mixedSoftening(bf), "node " + k);
                    } else {
                        assertEquals(soft.max[k], softening.force(Octree.maxSoftType(bf)), 0.0, "node " + k);
                        assertEquals(soft.min[k] < soft.max[k], Octree.mixedSoftening(bf), "node " + k);
                    }
                }
                int root = t.bitflags()[0];
                assertTrue(Octree.isTopNode(root));
                assertTrue(Octree.hasLocalLeaf(root));
            }
        }
    }

    @Test
    void emptyAndRemoteLeavesHaveZeroMass() {
        for (List<Rank> ranks : List.of(np1, np3)) {
            for (Rank r : ranks) {
                Octree t = r.t;
                int base = t.firstNode();
                Soft soft = softRange(t, r.p);
                for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                    if (!r.top.isLocal(leaf)) {
                        assertEquals(0, soft.count[t.domainNodeIndex()[leaf] - base], "remote leaf " + leaf);
                    }
                }
                int empty = 0;
                for (int k = 0; k < t.numNodes(); k++) {
                    if (soft.count[k] > 0) {
                        assertTrue(t.mass()[k] > 0, "node " + k);
                        continue;
                    }
                    empty++;
                    assertEquals(0.0, t.mass()[k], 0.0, "node " + k);
                    assertEquals(Octree.NO_SOFT_TYPE, Octree.maxSoftType(t.bitflags()[k]), "node " + k);
                    assertEquals(t.cx()[k], t.sx()[k], 0.0, "node " + k);
                    assertEquals(t.cy()[k], t.sy()[k], 0.0, "node " + k);
                    assertEquals(t.cz()[k], t.sz()[k], 0.0, "node " + k);
                    assertEquals(0.0, t.vx()[k], 0.0, "node " + k);
                    assertEquals(0.0, t.vy()[k], 0.0, "node " + k);
                    assertEquals(0.0, t.vz()[k], 0.0, "node " + k);
                }
                if (ranks.size() == 3) {
                    assertTrue(empty > 0, "np=3 must have empty top nodes");
                }
            }
        }
    }

    @Test
    void maxNodesOverflowIsRankLocal() {
        Rank r = np1.get(0);
        RankLocalException e = assertThrows(RankLocalException.class,
                () -> Octree.build(r.p, softening, r.p.count(), 1e-4, r.top));
        assertTrue(e.getMessage().contains("of tree-nodes reached"), e.getMessage());

        Particles p = synthetic(2000); // capacity 2000: MaxNodes = 1
        assertThrows(RankLocalException.class, () -> Octree.build(p, softening, 10, 0.0005));
    }

    /** Leaf number of each top-leaf node index. */
    private static Map<Integer, Integer> leafNodes(Octree t) {
        Map<Integer, Integer> m = new HashMap<>();
        for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
            m.put(t.domainNodeIndex()[leaf], leaf);
        }
        return m;
    }

    /** Particle count and softening range below every node, from the father links. */
    private record Soft(int[] count, double[] min, double[] max) {}

    private static Soft softRange(Octree t, Particles p) {
        int base = t.firstNode();
        int[] count = new int[t.numNodes()];
        double[] min = new double[t.numNodes()];
        double[] max = new double[t.numNodes()];
        java.util.Arrays.fill(min, Double.MAX_VALUE);
        for (int i = 0; i < p.count(); i++) {
            double h = softening.force(p.type()[i]);
            for (int no = t.particleFather()[i]; no >= 0; no = t.father()[no - base]) {
                int k = no - base;
                count[k]++;
                min[k] = Math.min(min[k], h);
                max[k] = Math.max(max[k], h);
            }
        }
        return new Soft(count, min, max);
    }
}
