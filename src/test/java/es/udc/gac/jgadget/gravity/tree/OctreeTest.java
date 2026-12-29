// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Random;
import org.junit.jupiter.api.Test;

class OctreeTest {

    private static final double BOX = 100.0;

    private static Softening softening() throws Exception {
        return Softening.create(ParameterFile.parse(TestResources.path("params/galaxy.param")));
    }

    /** 500 halo and disk particles in a box of side {@link #BOX}, with distinct masses. */
    private static Particles randomParticles(int n) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(12345);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
                p.vel()[3 * i + k] = rnd.nextGaussian();
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 2));
        }
        return p;
    }

    /** Walks the {@code next} chain from the root and counts the visits of every particle. */
    private static int[] visits(Octree t, int numPart) {
        int[] seen = new int[numPart];
        int no = t.rootNode();
        int steps = 0;
        while (no >= 0) {
            assertTrue(++steps <= numPart + t.maxNodes() + 1, "next chain does not terminate");
            if (no < t.firstNode()) {
                seen[no]++;
                no = t.nextNode()[no];
            } else {
                no = t.next()[no - t.firstNode()];
            }
        }
        return seen;
    }

    @Test
    void momentsMatchDirectSums() throws Exception {
        int n = 500;
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, softening(), n, 0.8);

        double m = 0;
        double[] s = new double[3];
        double[] v = new double[3];
        for (int i = 0; i < n; i++) {
            m += p.mass()[i];
            for (int k = 0; k < 3; k++) {
                s[k] += p.mass()[i] * p.pos()[3 * i + k];
                v[k] += p.mass()[i] * p.vel()[3 * i + k];
            }
        }
        int r = t.rootNode() - t.firstNode();
        assertEquals(m, t.mass()[r], 1e-14 * m);
        assertEquals(s[0] / m, t.sx()[r], 1e-14 * BOX);
        assertEquals(s[1] / m, t.sy()[r], 1e-14 * BOX);
        assertEquals(s[2] / m, t.sz()[r], 1e-14 * BOX);
        assertEquals(v[0] / m, t.vx()[r], 1e-13);
        assertEquals(v[1] / m, t.vy()[r], 1e-13);
        assertEquals(v[2] / m, t.vz()[r], 1e-13);
        // Halo (type 1, softening 1.0) dominates disk (type 2, softening 0.4) at the root.
        assertEquals(1, Octree.maxSoftType(t.bitflags()[r]));
        assertTrue(Octree.mixedSoftening(t.bitflags()[r]));
    }

    @Test
    void everyParticleReachedOnce() throws Exception {
        int n = 500;
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, softening(), n, 0.8);
        int[] seen = visits(t, n);
        for (int i = 0; i < n; i++) {
            assertEquals(1, seen[i], "particle " + i);
        }
    }

    @Test
    void coincidentParticlesDoNotHang() throws Exception {
        int n = 10;
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        for (int i = 0; i < n; i++) {
            p.pos()[3 * i] = i < 5 ? 0.0 : 1e-9;
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
        }
        Octree t = Octree.build(p, softening(), n, 1.0);
        assertTrue(t.numNodes() <= t.maxNodes());
        int[] seen = visits(t, n);
        for (int i = 0; i < n; i++) {
            assertEquals(1, seen[i], "particle " + i);
        }
        assertEquals(10.0, t.mass()[t.rootNode() - t.firstNode()], 0.0);
    }

    @Test
    void lenAndCenterBoundParticles() throws Exception {
        int n = 500;
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, softening(), n, 0.8);
        assertAncestorsContain(t, p, n, 1e-12);
    }

    @Test
    void updateLenEnlargesNodesOfMovedParticles() throws Exception {
        int n = 500;
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, softening(), n, 0.8);
        p.pos()[0] += 3 * BOX;
        p.pos()[3 * 7 + 2] -= 0.3;
        t.updateLen(p, n);
        // force_update_len only enlarges a father when it is short by more than 1e-6 relative.
        assertAncestorsContain(t, p, n, 1e-6);
    }

    @Test
    void exhaustedNodesThrowWithGadgetMessage() throws Exception {
        int n = 10;
        Particles p = randomParticles(n);
        RankLocalException e = assertThrows(RankLocalException.class,
                () -> Octree.build(p, softening(), n, 0.1));
        assertTrue(e.getMessage().contains("maximum number 1 of tree-nodes reached"), e.getMessage());
    }

    private static void assertAncestorsContain(Octree t, Particles p, int n, double tol) {
        int base = t.firstNode();
        for (int i = 0; i < n; i++) {
            int no = t.particleFather()[i];
            assertTrue(no >= base, "particle " + i + " has no father");
            while (no >= 0) {
                int k = no - base;
                double half = 0.5 * t.len()[k] * (1 + tol);
                assertTrue(Math.abs(p.pos()[3 * i] - t.cx()[k]) <= half, "x of " + i + " in node " + no);
                assertTrue(Math.abs(p.pos()[3 * i + 1] - t.cy()[k]) <= half, "y of " + i + " in node " + no);
                assertTrue(Math.abs(p.pos()[3 * i + 2] - t.cz()[k]) <= half, "z of " + i + " in node " + no);
                no = t.father()[k];
            }
        }
    }
}
