// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_update_node_recursive, force_update_hmax), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.SerialCommunicator;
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
import es.udc.gac.jgadget.timing.CpuTimers;
import java.time.Duration;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

class TreeHmaxTest {

    private static final double BOX = 100.0;
    private static final double ALLOC_FACTOR = 1.5;
    /** Value written to {@code hsml} of the non-gas slots: it must never reach a node. */
    private static final double POISON = 1.0e6;

    private static Softening softening() throws Exception {
        return Softening.create(ParameterFile.parse(TestResources.path("params/galaxy.param")));
    }

    /**
     * {@code n} particles in a box of side {@link #BOX}: the first {@code nGas} are gas (type 0),
     * the rest halo and disk. The gas store holds all {@code n} slots, so {@code hsml} exists for
     * the non-gas particles too and is set to {@link #POISON} there.
     */
    private static Particles particles(int n, int nGas) {
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, nGas);
        Random rnd = new Random(4242);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (i < nGas ? 0 : 1 + (i % 2));
            p.hsml()[i] = i < nGas ? 0 : POISON;
        }
        return p;
    }

    /** Random gas smoothing lengths in {@code [0.1, 1.1)}. */
    private static void randomHsml(Particles p, long seed) {
        Random rnd = new Random(seed);
        for (int i = 0; i < p.gasCount(); i++) {
            p.hsml()[i] = 0.1 + rnd.nextDouble();
        }
    }

    /**
     * Brute force: the largest {@code hsml} of the gas particles below each node, by walking the
     * ancestors of every gas particle; 0 for nodes without gas.
     */
    private static double[] bruteForceHmax(Octree t, Particles p) {
        double[] h = new double[t.numNodes()];
        int base = t.firstNode();
        for (int i = 0; i < p.gasCount(); i++) {
            for (int no = t.particleFather()[i]; no >= 0; no = t.father()[no - base]) {
                h[no - base] = Math.max(h[no - base], p.hsml()[i]);
            }
        }
        return h;
    }

    private static TreeSync serialSync(Octree t, CpuTimers timers) throws Exception {
        return new TreeSync(new SerialCommunicator(), t, t.topLevel(), softening(), timers);
    }

    @Test
    void singleRankHmaxEqualsMaxHsmlPerNode() throws Exception {
        // Build path: Hsml known at build time (force_update_node_recursive).
        Particles p = particles(600, 250);
        randomHsml(p, 1);
        Octree t = Octree.build(p, softening(), p.count(), ALLOC_FACTOR);
        double[] expected = bruteForceHmax(t, p);
        assertTrue(expected[0] > 0, "the root must hold gas");
        assertArrayEquals(expected, Arrays.copyOf(t.hmax(), t.numNodes()), "build: hmax per node");

        // Local pass: Hsml set after a build with Hsml = 0 (force_update_node_hmax_local).
        Particles q = particles(600, 250);
        Octree u = Octree.build(q, softening(), q.count(), ALLOC_FACTOR);
        assertEquals(0.0, u.hmax()[0], "no Hsml at build time");
        randomHsml(q, 2);
        serialSync(u, null).updateHmax(q);
        assertArrayEquals(bruteForceHmax(u, q), Arrays.copyOf(u.hmax(), u.numNodes()), "update: hmax per node");
    }

    @Test
    void hmaxOnlyRises() throws Exception {
        Particles p = particles(400, 200);
        randomHsml(p, 3);
        Octree t = Octree.build(p, softening(), p.count(), ALLOC_FACTOR);
        CpuTimers timers = new CpuTimers();
        TreeSync sync = serialSync(t, timers);

        // One particle grows beyond every node: it and all its ancestors take its Hsml.
        int k = 17;
        p.hsml()[k] = 50.0;
        sync.updateHmax(p);
        assertTrue(timers.get(CpuTimers.Category.PREDICT) > 0, "updateHmax is charged to PREDICT");
        for (int no = t.particleFather()[k]; no >= 0; no = t.father()[no - t.firstNode()]) {
            assertEquals(50.0, t.hmax()[no - t.firstNode()], "ancestor " + no + " of the grown particle");
        }
        double[] raised = Arrays.copyOf(t.hmax(), t.numNodes());

        // Every Hsml shrinks: nothing moves.
        for (int i = 0; i < p.gasCount(); i++) {
            p.hsml()[i] *= 1.0e-3;
        }
        sync.updateHmax(p);
        assertArrayEquals(raised, Arrays.copyOf(t.hmax(), t.numNodes()), "hmax must not decrease");
    }

    @Test
    void nonGasContributesNothing() throws Exception {
        Particles p = particles(500, 150);
        randomHsml(p, 4);
        Octree t = Octree.build(p, softening(), p.count(), ALLOC_FACTOR);
        serialSync(t, null).updateHmax(p);
        double gasMax = 0;
        for (int i = 0; i < p.gasCount(); i++) {
            gasMax = Math.max(gasMax, p.hsml()[i]);
        }
        assertEquals(gasMax, t.hmax()[0], "root hmax is the largest gas Hsml");
        for (int k = 0; k < t.numNodes(); k++) {
            assertTrue(t.hmax()[k] <= gasMax, "node " + k + " took the Hsml of a non-gas particle");
        }

        // No gas at all: every node stays at 0 although hsml is poisoned everywhere.
        Particles q = particles(500, 0);
        Octree u = Octree.build(q, softening(), q.count(), ALLOC_FACTOR);
        serialSync(u, null).updateHmax(q);
        for (int k = 0; k < u.numNodes(); k++) {
            assertEquals(0.0, u.hmax()[k], "node " + k + " of a tree without gas");
        }
    }

    /** One rank of the np=3 run: its top level, tree and local brute-force maxima after each update. */
    private record Rank(TopLevel top, Octree t, double[] local, double[] first, double[] second, int gas) {}

    /**
     * lcdm_gas decomposed over 3 ranks. Hsml is set after the build (so the rebuild does not know it)
     * and the global maximum lives on rank 1 only: after {@code updateHmax} every rank's root holds
     * it, every remote top leaf holds its owner's value and the local nodes hold the brute-force
     * maximum. A second update with smaller Hsml changes nothing.
     */
    @Test
    void afterUpdateRootHmaxIsGlobalMaxAtNp3() throws Exception {
        Parameters gp = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename, TestResources.path("params/outputs_lcdm_gas.txt").toString());
        Softening soft = Softening.create(gp);
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        double factor = gp.getDouble(Param.PartAllocFactor);
        final int np = 3;
        final double globalMax = 5000.0;
        Rank[] out = new Rank[np];
        ThreadCommunicator.run(np, Duration.ofSeconds(60), c -> {
            Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, c.rank(), np),
                    Particles.maxPart(factor, tot, np), Particles.maxPart(factor, totGas, np));
            DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
            d.decompose(p);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
            Octree t = Octree.build(p, soft, p.count(), ALLOC_FACTOR, top);
            TreeSync sync = new TreeSync(c, t, top, soft);
            sync.updatePseudoParticles();
            assertTrue(p.gasCount() > 0, "rank " + c.rank() + " owns gas");
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] = 1.0 + (p.id()[i] * 7919L % 997) * 0.01; // at most 10.96
            }
            if (c.rank() == 1) {
                p.hsml()[p.gasCount() / 2] = globalMax;
            }
            sync.updateHmax(p);
            double[] first = Arrays.copyOf(t.hmax(), t.numNodes());
            double[] local = bruteForceHmax(t, p);
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] *= 0.5;
            }
            sync.updateHmax(p);
            out[c.rank()] = new Rank(top, t, local, first, Arrays.copyOf(t.hmax(), t.numNodes()), p.gasCount());
        });

        assertEquals(totGas, (long) out[0].gas + out[1].gas + out[2].gas, "all the gas is on the ranks");
        for (int r = 0; r < np; r++) {
            Rank s = out[r];
            assertTrue(s.t.numTopLeaves() > np, "rank " + r + ": the top tree has remote leaves");
            Octree t = s.t;
            int base = t.firstNode();
            assertEquals(globalMax, s.first[0], "rank " + r + ": root hmax is the global max Hsml");
            assertArrayEquals(s.first, s.second, "rank " + r + ": smaller Hsml lowered a node");
            for (int k = 0; k < t.numNodes(); k++) {
                if (Octree.isTopNode(t.bitflags()[k])) {
                    assertTrue(s.first[k] >= s.local[k], "rank " + r + " top node " + k + " below local max");
                } else {
                    assertEquals(s.local[k], s.first[k], "rank " + r + " local node " + k);
                }
            }
            for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                int owner = s.top.task(leaf);
                Rank o = out[owner];
                double ownerValue = o.first[o.t.domainNodeIndex()[leaf] - o.t.firstNode()];
                assertEquals(o.local[o.t.domainNodeIndex()[leaf] - o.t.firstNode()], ownerValue,
                        "owner " + owner + " leaf " + leaf + " is not the max of its gas");
                assertEquals(ownerValue, s.first[t.domainNodeIndex()[leaf] - base],
                        "rank " + r + " leaf " + leaf + " differs from its owner " + owner);
            }
        }
    }

    private static Parameters lcdmParams() throws Exception {
        return ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename, TestResources.path("params/outputs_lcdm_gas.txt").toString());
    }

    /**
     * Every top node, interior ones included, holds the largest {@code hsml} of the gas below it over
     * all the ranks: the brute-force maximum of the gathered local data, not a lower bound.
     */
    @Test
    void interiorTopNodesEqualGlobalBruteForceAtNp3() throws Exception {
        Parameters gp = lcdmParams();
        Softening soft = Softening.create(gp);
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        double factor = gp.getDouble(Param.PartAllocFactor);
        final int np = 3;
        Octree[] trees = new Octree[np];
        double[][] local = new double[np][];
        ThreadCommunicator.run(np, Duration.ofSeconds(60), c -> {
            Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, c.rank(), np),
                    Particles.maxPart(factor, tot, np), Particles.maxPart(factor, totGas, np));
            DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
            d.decompose(p);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
            Octree t = Octree.build(p, soft, p.count(), ALLOC_FACTOR, top);
            TreeSync sync = new TreeSync(c, t, top, soft);
            sync.updatePseudoParticles();
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] = 1.0 + (p.id()[i] * 7919L % 997) * 0.01;
            }
            sync.updateHmax(p);
            trees[c.rank()] = t;
            local[c.rank()] = bruteForceHmax(t, p);
        });
        int checked = 0;
        for (int r = 0; r < np; r++) {
            Octree t = trees[r];
            for (int k = 0; k < t.numNodes(); k++) {
                if (!Octree.isTopNode(t.bitflags()[k])) {
                    continue;
                }
                double expected = 0;
                for (int o = 0; o < np; o++) {
                    expected = Math.max(expected, local[o][k]);
                }
                assertEquals(expected, t.hmax()[k], "rank " + r + " top node " + k);
                checked++;
            }
        }
        assertTrue(checked > np, "top nodes were checked");
    }

    /**
     * A rebuild forgets the hmax of the remote top leaves (they are not part of the local tree);
     * {@code updateHmax} restores them from their owners.
     */
    @Test
    void rebuildThenUpdateRestoresRemoteLeaves() throws Exception {
        Parameters gp = lcdmParams();
        Softening soft = Softening.create(gp);
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        double factor = gp.getDouble(Param.PartAllocFactor);
        final int np = 3;
        TopLevel[] tops = new TopLevel[np];
        Octree[] trees = new Octree[np];
        double[][] before = new double[np][];
        double[][] after = new double[np][];
        ThreadCommunicator.run(np, Duration.ofSeconds(60), c -> {
            Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, c.rank(), np),
                    Particles.maxPart(factor, tot, np), Particles.maxPart(factor, totGas, np));
            DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
            d.decompose(p);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] = 1.0 + (p.id()[i] * 7919L % 997) * 0.01;
            }
            Octree t = Octree.build(p, soft, p.count(), ALLOC_FACTOR, top);
            TreeSync sync = new TreeSync(c, t, top, soft);
            sync.updatePseudoParticles();
            sync.updateHmax(p);
            t.rebuild(p, p.count(), top);
            sync.updatePseudoParticles();
            before[c.rank()] = Arrays.copyOf(t.hmax(), t.numNodes());
            sync.updateHmax(p);
            after[c.rank()] = Arrays.copyOf(t.hmax(), t.numNodes());
            tops[c.rank()] = top;
            trees[c.rank()] = t;
        });
        int remote = 0;
        for (int r = 0; r < np; r++) {
            Octree t = trees[r];
            for (int leaf = 0; leaf < t.numTopLeaves(); leaf++) {
                int owner = tops[r].task(leaf);
                if (owner == r) {
                    continue;
                }
                remote++;
                int kr = t.domainNodeIndex()[leaf] - t.firstNode();
                int ko = trees[owner].domainNodeIndex()[leaf] - trees[owner].firstNode();
                assertEquals(0.0, before[r][kr], "rank " + r + " remote leaf " + leaf + " after the rebuild");
                assertEquals(after[owner][ko], after[r][kr], "rank " + r + " remote leaf " + leaf + " after update");
            }
        }
        assertTrue(remote > 0, "remote leaves were checked");
    }
}
