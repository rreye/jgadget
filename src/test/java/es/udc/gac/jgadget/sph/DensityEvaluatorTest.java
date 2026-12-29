// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (density.c: density_evaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.particles.Particles;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class DensityEvaluatorTest {

    private static Softening softening;

    @BeforeAll
    static void load() throws Exception {
        softening = Softening.create(ParameterFile.parse(TestResources.path("params/galaxy.param")));
    }

    private static Particles make(double[][] pos, double[] mass, double[][] vel, int[] type) {
        int n = pos.length;
        Particles p = Particles.allocate(n, n);
        int gas = 0;
        for (int t : type) {
            if (t == 0) {
                gas++;
            }
        }
        p.setCounts(n, gas);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
                p.velPred()[3 * i + k] = vel[i][k];
            }
            p.mass()[i] = mass[i];
            p.id()[i] = i + 1;
            p.type()[i] = (byte) type[i];
        }
        return p;
    }

    private static DensityEvaluator evaluator(Particles p) {
        Octree t = Octree.build(p, softening, p.count(), 1.5, TopLevel.single(p, p.count()));
        return new DensityEvaluator(t, p, new NeighbourSearch(t, p));
    }

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, Math.abs(expected) * 1e-15);
    }

    @Test
    void threeParticlesMatchHandArithmetic() {
        double[][] pos = {{0, 0, 0}, {0.3, 0, 0}, {0, 0.8, 0}};
        double[] m = {1, 2, 3};
        double[][] vel = {{0, 0, 0}, {1, 2, 0}, {0, 1, 3}};
        Particles p = make(pos, m, vel, new int[] {0, 0, 0});
        DensityEvaluator ev = evaluator(p);
        DensityEvaluator.Sums s = new DensityEvaluator.Sums();
        ev.evaluate(0, 0, 0, 0, 0, 0, 1.0, null, s);

        // h = 1: hinv = hinv3 = hinv4 = 1.
        // self (r=0, u=0):   wk = K1,                 dwk = 0
        // j=1 (r=0.3):       wk = K1 + K2*(-0.7)*0.09, dwk = 0.3*(K3*0.3 - K4)
        // j=2 (r=0.8, u>.5): wk = K5*0.2^3,            dwk = K6*0.2^2
        // rho = 1*wk0 + 2*wk1 + 3*wk2; ngb = NORM*(wk0+wk1+wk2)/1
        // dhsml = -sum m*(3*wk + u*dwk)
        // pair j: dx = -pos_j, dv = -velPred_j, fac = m*dwk/r;
        //   div -= fac*(dx.dv); rot = fac*(dz*dvy-dy*dvz, dx*dvz-dz*dvx, dy*dvx-dx*dvy)
        double k1 = 2.546479089470, k2 = 15.278874536822, k3 = 45.836623610466;
        double k4 = 30.557749073644, k5 = 5.092958178941, k6 = -15.278874536822;
        double norm = 4.188790204786;
        double wk0 = k1;
        double wk1 = k1 + k2 * (0.3 - 1) * 0.3 * 0.3;
        double dwk1 = 0.3 * (k3 * 0.3 - k4);
        double wk2 = k5 * (1.0 - 0.8) * (1.0 - 0.8) * (1.0 - 0.8);
        double dwk2 = k6 * (1.0 - 0.8) * (1.0 - 0.8);
        double rho = 1 * wk0 + 2 * wk1 + 3 * wk2;
        double ngb = norm * wk0 + norm * wk1 + norm * wk2;
        double dh = -1 * (3 * wk0 + 0.0) + -2 * (3 * wk1 + 0.3 * dwk1) + -3 * (3 * wk2 + 0.8 * dwk2);
        double f1 = 2 * dwk1 / 0.3;
        double f2 = 3 * dwk2 / 0.8;
        // j=1: dx=(-0.3,0,0), dv=(-1,-2,0); j=2: dx=(0,-0.8,0), dv=(0,-1,-3)
        double div = -f1 * ((-0.3) * (-1)) - f2 * ((-0.8) * (-1));
        double r0 = f1 * (0 * -2 - 0 * 0) + f2 * (0 * -1 - (-0.8) * -3);
        double r1 = f1 * ((-0.3) * 0 - 0 * -1) + f2 * (0 * -3 - 0 * 0);
        double r2 = f1 * (0 * -1 - (-0.3) * (-2)) + f2 * ((-0.8) * 0 - 0 * -1);
        assertRel(rho, s.rho);
        assertRel(ngb, s.ngb);
        assertRel(dh, s.dhsml);
        assertRel(div, s.div);
        assertRel(r0, s.rot0);
        assertEquals(r1, s.rot1, 1e-15);
        assertRel(r2, s.rot2);
        assertTrue(s.div != 0 && s.rot0 != 0 && s.rot2 != 0);
    }

    @Test
    void coincidentParticlesGiveFiniteResultsAndNoDivRot() {
        // The tree cannot hold two particles at one position (as in C), so the coincident pair is a tree
        // particle and an imported target at the same point (r = 0 exactly); the second particle is out of range.
        double[][] pos = {{0.5, 0.5, 0.5}, {0.9, 0.9, 0.9}};
        double[][] vel = {{-1, 5, 7}, {0, 0, 0}};
        Particles p = make(pos, new double[] {2, 3}, vel, new int[] {0, 0});
        DensityEvaluator.Sums s = new DensityEvaluator.Sums();
        evaluator(p).evaluate(0.5, 0.5, 0.5, 1, 2, 3, 0.5, null, s);
        double wk = 2.546479089470 / (0.5 * 0.5 * 0.5);
        assertRel(2 * wk, s.rho);
        assertTrue(Double.isFinite(s.rho) && Double.isFinite(s.dhsml) && Double.isFinite(s.ngb));
        assertEquals(0.0, s.div);
        assertEquals(0.0, s.rot0);
        assertEquals(0.0, s.rot1);
        assertEquals(0.0, s.rot2);
    }

    @Test
    void importedEqualsLocalForSameData() {
        java.util.Random rnd = new java.util.Random(5);
        int n = 200;
        double[][] pos = new double[n][3];
        double[][] vel = new double[n][3];
        double[] m = new double[n];
        int[] type = new int[n];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                pos[i][k] = rnd.nextDouble();
                vel[i][k] = rnd.nextDouble() - 0.5;
            }
            m[i] = 0.5 + rnd.nextDouble();
        }
        Particles p = make(pos, m, vel, type);
        DensityEvaluator ev = evaluator(p);
        int t = 17;
        double h = 0.2;
        DensityEvaluator.Sums a = new DensityEvaluator.Sums();
        ev.evaluate(pos[t][0], pos[t][1], pos[t][2], vel[t][0], vel[t][1], vel[t][2], h, new boolean[1], a);

        byte[] buf = new byte[DensityCodec.REQUEST_BYTES];
        DensityCodec.packRequest(pos[t], vel[t], h, t, buf, 0);
        DensityCodec.Request rq = new DensityCodec.Request();
        DensityCodec.unpackRequest(buf, 0, rq);
        DensityEvaluator.Sums b = new DensityEvaluator.Sums();
        ev.evaluate(rq.pos[0], rq.pos[1], rq.pos[2], rq.vel[0], rq.vel[1], rq.vel[2], rq.hsml, null, b);
        assertTrue(a.rho > 0);
        assertEquals(a.rho, b.rho);
        assertEquals(a.div, b.div);
        assertEquals(a.rot0, b.rot0);
        assertEquals(a.rot1, b.rot1);
        assertEquals(a.rot2, b.rot2);
        assertEquals(a.dhsml, b.dhsml);
        assertEquals(a.ngb, b.ngb);
    }

    @Test
    void periodicPairEqualsShiftedPair() {
        for (int axis = 0; axis < 3; axis++) {
            // across the boundary of a box of 100 (dx = +-98 before the wrap) and the same pair in its middle
            DensityEvaluator periodic = pairEvaluator(axis, 99, 1, 100);
            DensityEvaluator shifted = pairEvaluator(axis, 49, 51, 0);
            for (int target = 0; target < 2; target++) {
                DensityEvaluator.Sums a = pairSums(periodic, axis, target, 99, 1);
                DensityEvaluator.Sums b = pairSums(shifted, axis, target, 49, 51);
                double[] expected = {b.rho, b.ngb, b.dhsml, b.div, b.rot0, b.rot1, b.rot2};
                double[] actual = {a.rho, a.ngb, a.dhsml, a.div, a.rot0, a.rot1, a.rot2};
                for (int k = 0; k < expected.length; k++) {
                    assertTrue(expected[k] != 0, "reference " + k);
                    assertEquals(expected[k], actual[k], Math.abs(expected[k]) * 1e-13,
                            "axis " + axis + " target " + target + " sum " + k);
                }
            }
        }
    }

    private static final double[][] PAIR_VEL = {{1, 0.25, 0.125}, {-1, -0.5, 0.75}};

    /** The pair's vector with the components rotated so that the first one lies along {@code axis}. */
    private static double[] rotated(int axis, double x, double y, double z) {
        double[] v = new double[3];
        v[axis] = x;
        v[(axis + 1) % 3] = y;
        v[(axis + 2) % 3] = z;
        return v;
    }

    private static double[][] pairPositions(int axis, double x0, double x1) {
        return new double[][] {rotated(axis, x0, 10, 10), rotated(axis, x1, 10.5, 9.75)};
    }

    private static double[] pairVelocity(int axis, int i) {
        return rotated(axis, PAIR_VEL[i][0], PAIR_VEL[i][1], PAIR_VEL[i][2]);
    }

    private static DensityEvaluator pairEvaluator(int axis, double x0, double x1, double box) {
        Particles p = make(pairPositions(axis, x0, x1), new double[] {1, 2},
                new double[][] {pairVelocity(axis, 0), pairVelocity(axis, 1)}, new int[] {0, 0});
        Octree t = Octree.build(p, softening, p.count(), 1.5, TopLevel.single(p, p.count()));
        return new DensityEvaluator(t, p, new NeighbourSearch(t, p, box), box);
    }

    private static DensityEvaluator.Sums pairSums(DensityEvaluator ev, int axis, int i, double x0, double x1) {
        double[] pos = pairPositions(axis, x0, x1)[i];
        double[] vel = pairVelocity(axis, i);
        DensityEvaluator.Sums s = new DensityEvaluator.Sums();
        ev.evaluate(pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], 4.0, null, s);
        return s;
    }

    @Test
    void nonGasInTreeIsIgnored() {
        double[][] pos = {{0, 0, 0}, {0.1, 0, 0}, {0, 0.1, 0}};
        double[][] vel = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
        Particles both = make(pos, new double[] {1, 2, 3}, vel, new int[] {0, 0, 1});
        Particles gasOnly = make(new double[][] {pos[0], pos[1]}, new double[] {1, 2},
                new double[][] {vel[0], vel[1]}, new int[] {0, 0});
        DensityEvaluator.Sums a = new DensityEvaluator.Sums();
        DensityEvaluator.Sums b = new DensityEvaluator.Sums();
        evaluator(both).evaluate(0, 0, 0, 0, 0, 0, 1.0, null, a);
        evaluator(gasOnly).evaluate(0, 0, 0, 0, 0, 0, 1.0, null, b);
        assertEquals(b.rho, a.rho);
        assertEquals(b.ngb, a.ngb);
        assertEquals(b.dhsml, a.dhsml);
        assertEquals(b.div, a.div);
        assertEquals(b.rot2, a.rot2);
    }
}
