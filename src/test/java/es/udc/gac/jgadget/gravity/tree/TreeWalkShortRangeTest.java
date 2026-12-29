// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.pm.ShortRangeTable;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Random;
import org.junit.jupiter.api.Test;

class TreeWalkShortRangeTest {

    private static final double BOX = 100.0;
    private static final int NTAB = ShortRangeTable.NTAB;
    private static final float[] TABLE = ShortRangeTable.force();

    /** galaxy.param (halo 1.0, disk 0.4, bulge 0.7: three unequal softenings) with the given theta. */
    private static Parameters params(double theta) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.ErrTolTheta, Double.toString(theta))
                .withOverride(Param.SofteningBulge, "0.7")
                .withOverride(Param.SofteningBulgeMaxPhys, "0.7");
    }

    /** {@code n} particles of types 1, 2 and 3 in a box of side {@link #BOX}, with close pairs. */
    private static Particles randomParticles(int n) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(8765);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 3));
        }
        // A few pairs inside each other's softening, to exercise the three kernel branches.
        for (int i = 0; i < 30; i += 2) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * (i + 1) + k] = p.pos()[3 * i + k] + 0.8 * (i + 1) / 30.0 * (k + 1);
            }
        }
        return p;
    }

    private static double splineFac(double mass, double r, double h) {
        if (r >= h) {
            return mass / (r * r * r);
        }
        double hInv = 1.0 / h;
        double h3Inv = hInv * hInv * hInv;
        double u = r * hInv;
        if (u < 0.5) {
            return mass * h3Inv * (10.666666666667 + u * u * (32.0 * u - 38.4));
        }
        return mass * h3Inv * (21.333333333333 - 48.0 * u + 38.4 * u * u
                - 10.666666666667 * u * u * u - 0.066666666667 / (u * u * u));
    }

    private static double asmthfac(double asmth) {
        return 0.5 / asmth * (NTAB / 3.0);
    }

    private static double dist(Particles p, int i, int j) {
        double[] pos = p.pos();
        double dx = pos[3 * j] - pos[3 * i];
        double dy = pos[3 * j + 1] - pos[3 * i + 1];
        double dz = pos[3 * j + 2] - pos[3 * i + 2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    /**
     * Direct short-range sum on particle {@code i} (G-free) over the particles {@code j != i} with
     * {@code r <= rmax} and a table index below NTAB; {@code out[3]} is the bound
     * {@code sum m table / r^2} of the particles with {@code r > rmax} and a valid index.
     */
    private static double[] directShortRange(Particles p, Softening s, int n, int i, double asmth, double rmax) {
        double[] out = new double[4];
        double[] pos = p.pos();
        double fac0 = asmthfac(asmth);
        for (int j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            double dx = pos[3 * j] - pos[3 * i];
            double dy = pos[3 * j + 1] - pos[3 * i + 1];
            double dz = pos[3 * j + 2] - pos[3 * i + 2];
            double r = Math.sqrt(dx * dx + dy * dy + dz * dz);
            int tab = (int) (fac0 * r);
            if (tab >= NTAB) {
                continue;
            }
            double h = Math.max(s.force(p.type()[i]), s.force(p.type()[j]));
            double fac = splineFac(p.mass()[j], r, h) * TABLE[tab];
            if (r > rmax) {
                out[3] += p.mass()[j] * TABLE[tab] / (r * r);
                continue;
            }
            out[0] += dx * fac;
            out[1] += dy * fac;
            out[2] += dz * fac;
        }
        return out;
    }

    private static double norm(double x, double y, double z) {
        return Math.sqrt(x * x + y * y + z * z);
    }

    @Test
    void noSplitEqualsTreeWalkBitForBit() throws Exception {
        assertEquals(1.0f, TABLE[0], "precondition: the first table entry is exactly 1");
        int n = 300;
        Parameters par = params(0.5);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalk ref = new TreeWalk(t, p, s, par, 1.0, false);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(1e30, 1e30);

        // A realistic OldAcc for the relative criterion: the G-free Barnes-Hut acceleration.
        double[] acc = new double[3];
        for (int i = 0; i < n; i++) {
            ref.evaluateRaw(i, acc, true);
            p.oldAcc()[i] = norm(acc[0], acc[1], acc[2]);
        }

        double[] a = new double[3];
        double[] b = new double[3];
        for (boolean bh : new boolean[] {true, false}) {
            for (int i = 0; i < n; i++) {
                double ca = ref.evaluateLocal(i, a, bh, null);
                double cb = w.evaluateLocal(i, b, bh, null);
                assertEquals(ca, cb, 0.0, "cost, bh=" + bh + " particle " + i);
                for (int k = 0; k < 3; k++) {
                    assertEquals(Double.doubleToRawLongBits(a[k]), Double.doubleToRawLongBits(b[k]),
                            "bh=" + bh + " particle " + i + " component " + k);
                }
            }
        }
    }

    @Test
    void prunedSumIsBoundedByTheOmittedParticles() throws Exception {
        int n = 300;
        double asmth = 4.0;
        double rcut = 18.0; // below the table edge 6 asmth = 24: a band rcut < r < 24 is reachable
        Parameters par = params(0.0);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(asmth, rcut);

        double fac0 = asmthfac(asmth);
        double[] acc = new double[3];
        int prunedTargets = 0;
        for (int i = 0; i < n; i++) {
            double cost = w.evaluateLocal(i, acc, true, null);
            double[] ref = directShortRange(p, s, n, i, asmth, rcut);
            double diff = norm(acc[0] - ref[0], acc[1] - ref[1], acc[2] - ref[2]);
            double scale = norm(ref[0], ref[1], ref[2]) + ref[3];
            assertTrue(diff <= ref[3] + 1e-12 * scale,
                    "particle " + i + ": difference " + diff + " exceeds the omitted " + ref[3]);

            int inTable = 0; // particles (self included) with a valid table index
            int inside = 0; // of them, those with r <= rcut, never pruned
            for (int j = 0; j < n; j++) {
                double r = dist(p, i, j);
                if ((int) (fac0 * r) < NTAB) {
                    inTable++;
                    if (r <= rcut) {
                        inside++;
                    }
                }
            }
            assertTrue(cost >= inside && cost <= inTable, "particle " + i + " cost " + cost);
            if (cost < inTable) {
                prunedTargets++;
            }
        }
        assertTrue(prunedTargets > 0, "the walk must discard some node beyond rcut");
    }

    @Test
    void beyondTableRangeContributesNothing() throws Exception {
        double asmth = 2.0;
        Parameters par = params(0.0);
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(3, 0);
        p.setCounts(3, 0);
        // Particle 1 just beyond the table edge 6 asmth (index 1000 with NTAB / 3.0, 999 with
        // NTAB / 3); particle 2 just inside it.
        p.pos()[3] = 6 * asmth * (1 + 5e-4);
        p.pos()[7] = -6 * asmth * (1 - 5e-4);
        for (int i = 0; i < 3; i++) {
            p.mass()[i] = 1.0;
            p.type()[i] = 1;
        }
        assertEquals(NTAB, (int) (asmthfac(asmth) * p.pos()[3]));
        Octree t = Octree.build(p, s, 3, 1.5);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(asmth, 1e30);

        double[] acc = new double[3];
        double cost = w.evaluateLocal(0, acc, true, null);
        assertEquals(2.0, cost, 0.0, "self and the particle inside the table");
        assertEquals(0.0, acc[0], 0.0, "the particle beyond the table adds nothing");
        assertEquals(0.0, acc[2], 0.0);
        double r2 = p.pos()[7];
        double expected = splineFac(1.0, -r2, s.force(1)) * TABLE[(int) (asmthfac(asmth) * -r2)] * r2;
        assertEquals(expected, acc[1], 1e-14 * Math.abs(expected));
    }

    @Test
    void costCountsOnlyUsedInteractions() throws Exception {
        int n = 300;
        double asmth = 3.0; // table edge at r = 18
        Parameters par = params(0.0);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(asmth, 1e30); // nothing pruned: every particle is reached

        double fac0 = asmthfac(asmth);
        double[] acc = new double[3];
        for (int i = 0; i < n; i++) {
            double cost = w.evaluateLocal(i, acc, true, null);
            int used = 0;
            for (int j = 0; j < n; j++) {
                if ((int) (fac0 * dist(p, i, j)) < NTAB) {
                    used++;
                }
            }
            assertTrue(used < n, "some particle must lie beyond the table");
            assertEquals(used, cost, 0.0, "particle " + i);
            double[] ref = directShortRange(p, s, n, i, asmth, Double.POSITIVE_INFINITY);
            double diff = norm(acc[0] - ref[0], acc[1] - ref[1], acc[2] - ref[2]);
            assertTrue(diff <= 1e-12 * norm(ref[0], ref[1], ref[2]), "particle " + i + " diff " + diff);
        }
    }

    @Test
    void importedMatchesLocal() throws Exception {
        int n = 300;
        Parameters par = params(0.5);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(4.0, 18.0);

        double[] acc = new double[3];
        for (int i = 0; i < n; i++) {
            w.evaluateLocal(i, acc, true, null);
            p.oldAcc()[i] = norm(acc[0], acc[1], acc[2]);
        }
        double[] a = new double[3];
        double[] b = new double[3];
        for (boolean bh : new boolean[] {true, false}) {
            for (int i = 0; i < n; i++) {
                double ca = w.evaluateLocal(i, a, bh, null);
                double cb = w.evaluateImported(p.pos()[3 * i], p.pos()[3 * i + 1], p.pos()[3 * i + 2],
                        p.type()[i], p.oldAcc()[i], b, bh);
                assertEquals(ca, cb, 0.0, "cost, bh=" + bh + " particle " + i);
                for (int k = 0; k < 3; k++) {
                    assertEquals(Double.doubleToRawLongBits(a[k]), Double.doubleToRawLongBits(b[k]),
                            "bh=" + bh + " particle " + i + " component " + k);
                }
            }
        }
    }

    /** Without {@code setSplit} the walk would be silently Newtonian: both modes fail fast instead. */
    @Test
    void evaluationBeforeSetSplitFails() throws Exception {
        int n = 300;
        Parameters par = params(0.5);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        double[] acc = new double[3];
        IllegalStateException e = assertThrows(IllegalStateException.class,
                () -> w.evaluateLocal(0, acc, true, null));
        assertTrue(e.getMessage().contains("setSplit"), e.getMessage());
        assertThrows(IllegalStateException.class, () -> w.evaluateImported(0, 0, 0, 1, 0, acc, true));
        w.setSplit(4.0, 18.0);
        w.evaluateLocal(0, acc, true, null);
        assertTrue(norm(acc[0], acc[1], acc[2]) > 0);
    }

    /** {@link #params} with periodic boundaries in a box of side {@link #BOX}. */
    private static Parameters periodicParams(double theta) throws Exception {
        return params(theta).withOverride(Param.PeriodicBoundariesOn, "1")
                .withOverride(Param.BoxSize, Double.toString(BOX));
    }

    /**
     * Type 1 particles on a line parallel to {@code axis} (the other coordinates are 50), at the
     * given coordinates; {@code mirror} reflects them to {@code BOX - x}.
     */
    private static Particles line(int axis, boolean mirror, double[] x, double[] m) {
        Particles p = Particles.allocate(x.length, 0);
        p.setCounts(x.length, 0);
        for (int i = 0; i < x.length; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = 50.0;
            }
            p.pos()[3 * i + axis] = mirror ? BOX - x[i] : x[i];
            p.mass()[i] = m[i];
            p.id()[i] = i + 1;
            p.type()[i] = 1;
        }
        return p;
    }

    /** Acceleration and cost ({@code out[3]}) on particle 0 with Barnes-Hut. */
    private static double[] walkFirst(Particles p, Parameters par, double asmth, double rcut) {
        Softening s = Softening.create(par);
        Octree t = Octree.build(p, s, p.pos().length / 3, 100);
        TreeWalkShortRange w = new TreeWalkShortRange(t, p, s, par, 1.0, TABLE);
        w.setSplit(asmth, rcut);
        double[] out = new double[4];
        double[] acc = new double[3];
        out[3] = w.evaluateLocal(0, acc, true, null);
        System.arraycopy(acc, 0, out, 0, 3);
        return out;
    }

    @Test
    void attractsThroughBoundary() throws Exception {
        for (int axis = 0; axis < 3; axis++) {
            for (boolean mirror : new boolean[] {false, true}) {
                double[] m = {1.0, 1.0};
                double[] a = walkFirst(line(axis, mirror, new double[] {1, 99}, m), periodicParams(0.0), 1e30, 1e30);
                // The same source placed at its image, without periodicity.
                Particles image = line(axis, mirror, new double[] {1, -1}, m);
                double[] b = walkFirst(image, params(0.0), 1e30, 1e30);
                String at = "axis " + axis + " mirror " + mirror;
                assertTrue(mirror ? a[axis] > 0 : a[axis] < 0, at + " acc " + a[axis]);
                for (int k = 0; k < 4; k++) {
                    assertEquals(Double.doubleToRawLongBits(b[k]), Double.doubleToRawLongBits(a[k]), at + " " + k);
                }
            }
        }
    }

    /**
     * The sources near 98 are within {@code rcut} of the target through the boundary, but the heavy
     * one at 88 puts the centre of mass of their node beyond it, so the node reaches the cube test.
     */
    @Test
    void doesNotCullNodeAcrossBoundary() throws Exception {
        double asmth = 0.8; // table edge 4.8 < rcut: whatever may be culled contributes nothing
        double rcut = 5.0;
        double[] x = {1, 98, 98.3, 98.6, 98.9, 88};
        double[] m = {1, 1, 1, 1, 1, 1000};
        for (int axis = 0; axis < 3; axis++) {
            for (boolean mirror : new boolean[] {false, true}) {
                Parameters par = periodicParams(1e-10);
                Particles p = line(axis, mirror, x, m);
                double[] a = walkFirst(p, par, asmth, rcut);
                double h = Softening.create(par).force(1);
                double expected = 0;
                for (int j = 1; j < x.length; j++) {
                    double d = p.pos()[3 * j + axis] - p.pos()[axis];
                    d -= BOX * Math.rint(d / BOX);
                    int tab = (int) (asmthfac(asmth) * Math.abs(d));
                    if (tab < NTAB) {
                        expected += d * splineFac(m[j], Math.abs(d), h) * TABLE[tab];
                    }
                }
                assertTrue(expected != 0, "precondition: some source is in range");
                assertEquals(expected, a[axis], 1e-12 * Math.abs(expected), "axis " + axis + " mirror " + mirror);
            }
        }
    }

    /** A tight pair seen through the boundary is used as one node, at its nearest image. */
    @Test
    void acceptedNodeIsSeenThroughBoundary() throws Exception {
        double[] x = {5, 99, 99.001};
        for (int axis = 0; axis < 3; axis++) {
            for (boolean mirror : new boolean[] {false, true}) {
                Particles p = line(axis, mirror, x, new double[] {1, 1, 1});
                double[] a = walkFirst(p, periodicParams(0.5), 1e30, 1e30);
                String at = "axis " + axis + " mirror " + mirror;
                assertEquals(2.0, a[3], 0.0, "self and the node, " + at);
                double sign = mirror ? 1 : -1;
                double expected = sign * (1 / (6.0 * 6.0) + 1 / (5.999 * 5.999));
                assertEquals(expected, a[axis], 1e-6 * Math.abs(expected), at);
            }
        }
    }
}
