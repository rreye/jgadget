// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class PmRegionTest {

    private static final double REL = 1e-12;

    /** Builds the local particles of {@code rank}: global particle {@code i} goes to rank {@code i % size}. */
    private static Particles local(Communicator c, double[][] all) {
        int n = 0;
        for (int i = 0; i < all.length; i++) {
            if (i % c.size() == c.rank()) {
                n++;
            }
        }
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        int k = 0;
        for (int i = 0; i < all.length; i++) {
            if (i % c.size() == c.rank()) {
                System.arraycopy(all[i], 0, p.pos(), 3 * k, 3);
                k++;
            }
        }
        return p;
    }

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, REL * Math.abs(expected));
    }

    private static void assertRel(double expected, double[] actual) {
        for (double v : actual) {
            assertRel(expected, v);
        }
    }

    private static void checkHandComputed(PmRegion r) {
        assertEquals(16, r.grid());
        assertRel(-1.0, r.xmintot());
        assertRel(11.0, r.xmaxtot());
        assertRel(64.032, r.totalMeshSize());
        assertRel(-9.006001, r.corner());
        assertRel(19.007999, r.upperCorner());
        assertRel(5.0025, r.asmth());
        assertRel(22.51125, r.rcut());
        assertTrue(r.describe().contains("ext=12  totmeshsize=64.032  meshsize=4.002"), r.describe());
    }

    @Test
    void handComputedRegion() {
        double[][] pts = {{0, 0, 0}, {10, 10, 10}};
        for (int np : new int[] {1, 3}) {
            ThreadCommunicator.run(np, c -> checkHandComputed(PmRegion.init(c, local(c, pts), 16, 1.2)));
        }
    }

    @Test
    void describeMatchesC() {
        double[][] pts = {{0, 0, 0}, {10, 10, 10}};
        String d = ThreadCommunicator.map(1, c -> PmRegion.init(c, local(c, pts), 16, 1.2).describe()).get(0);
        assertEquals("\nAllowed region for isolated PM mesh (coarse):\n"
                + "(-1|-1|-1)  -> (11|11|11)   ext=12  totmeshsize=64.032  meshsize=4.002\n\n", d);
    }

    @Test
    void constants() {
        assertEquals(1.25, PmRegion.ASMTH);
        assertEquals(4.5, PmRegion.RCUT);
    }

    private static double[][] random(int n) {
        Random rng = new Random(12345);
        double[][] pts = new double[n][3];
        for (double[] p : pts) {
            p[0] = 100 * rng.nextDouble() - 30;
            p[1] = 80 * rng.nextDouble() + 5;
            p[2] = 60 * rng.nextDouble() - 70;
        }
        return pts;
    }

    private static double[] flat(PmRegion r) {
        double[] v = new double[3 + 3 + 3 + 3 + 4];
        System.arraycopy(r.xmintot(), 0, v, 0, 3);
        System.arraycopy(r.xmaxtot(), 0, v, 3, 3);
        System.arraycopy(r.corner(), 0, v, 6, 3);
        System.arraycopy(r.upperCorner(), 0, v, 9, 3);
        v[12] = r.totalMeshSize();
        v[13] = r.asmth();
        v[14] = r.rcut();
        v[15] = r.grid();
        return v;
    }

    private static void assertBitwise(double[] expected, double[] actual) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Double.doubleToRawLongBits(expected[i]), Double.doubleToRawLongBits(actual[i]),
                    "element " + i);
        }
    }

    @Test
    void sameRegionAtEveryNp() {
        double[][] pts = random(200);
        double[] ref = null;
        for (int np : new int[] {1, 2, 3, 8}) {
            List<double[]> res = ThreadCommunicator.map(np, c -> flat(PmRegion.init(c, local(c, pts), 32, 1.2)));
            for (double[] r : res) {
                if (ref == null) {
                    ref = r;
                }
                assertBitwise(ref, r);
            }
        }
    }

    @Test
    void withoutEnlargeRegionDoesNotMultiply() {
        double[][] pts = {{0, 0, 0}, {10, 4, 2}};
        ThreadCommunicator.run(2, c -> {
            PmRegion r = PmRegion.init(c, local(c, pts), 16, 0.0);
            assertRel(10.0, r.xmaxtot()[0] - r.xmintot()[0]);
            assertRel(10.0 * 2.001 * 16 / 6, r.totalMeshSize());
            assertTrue(r.describe().contains("ext=10  "), r.describe());
            assertArrayEquals(new double[] {0, -3, -4}, r.xmintot(), 1e-12);
        });
    }

    @Test
    void rankWithoutParticlesParticipates() {
        double[][] pts = {{0, 0, 0}, {10, 10, 10}};
        ThreadCommunicator.run(4, c -> {
            Particles p = local(c, pts);
            assertEquals(c.rank() < 2 ? 1 : 0, p.count());
            checkHandComputed(PmRegion.init(c, p, 16, 1.2));
        });
    }

    private static void assertRejectedEverywhere(int np, double[][] pts) {
        List<String> msgs = ThreadCommunicator.map(np, c -> {
            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> PmRegion.init(c, local(c, pts), 16, 1.2));
            return e.getMessage();
        });
        assertEquals(np, msgs.size());
        for (String m : msgs) {
            assertTrue(m.contains("PM mesh"), m);
        }
    }

    @Test
    void degenerateExtentRejected() {
        for (int np : new int[] {1, 3}) {
            assertRejectedEverywhere(np, new double[][] {{1, 2, 3}});
            assertRejectedEverywhere(np, new double[][] {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}});
            assertRejectedEverywhere(np, new double[][] {});
        }
    }

    @Test
    void resultsAreCopies() {
        double[][] pts = {{0, 0, 0}, {10, 10, 10}};
        ThreadCommunicator.run(1, c -> {
            PmRegion r = PmRegion.init(c, local(c, pts), 16, 1.2);
            r.xmintot()[0] = 99;
            r.corner()[1] = 99;
            checkHandComputed(r);
        });
    }
}
