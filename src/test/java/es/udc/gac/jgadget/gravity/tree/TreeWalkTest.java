// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

class TreeWalkTest {

    private static final double BOX = 100.0;

    /** galaxy.param (halo softening 1.0, disk 0.4) with the given opening parameters. */
    private static Parameters params(double theta, int criterion) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.ErrTolTheta, Double.toString(theta))
                .withOverride(Param.TypeOfOpeningCriterion, Integer.toString(criterion));
    }

    /** {@code n} halo and disk particles in a box of side {@link #BOX}, with distinct masses. */
    private static Particles randomParticles(int n) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(4321);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 2));
        }
        return p;
    }

    /** Spline-softened force factor with the constants of force_treeevaluate. */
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

    /** Direct sum on particle {@code i}, softening = maximum of the pair, times {@code g}. */
    private static double[] directSum(Particles p, Softening s, int n, int i, double g) {
        double[] acc = new double[3];
        double[] pos = p.pos();
        for (int j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            double dx = pos[3 * j] - pos[3 * i];
            double dy = pos[3 * j + 1] - pos[3 * i + 1];
            double dz = pos[3 * j + 2] - pos[3 * i + 2];
            double r = Math.sqrt(dx * dx + dy * dy + dz * dz);
            double h = Math.max(s.force(p.type()[i]), s.force(p.type()[j]));
            double fac = splineFac(p.mass()[j], r, h);
            acc[0] += dx * fac;
            acc[1] += dy * fac;
            acc[2] += dz * fac;
        }
        for (int k = 0; k < 3; k++) {
            acc[k] *= g;
        }
        return acc;
    }

    private static double norm(double[] a) {
        return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    }

    private static double relError(double[] a, double[] ref) {
        double[] d = {a[0] - ref[0], a[1] - ref[1], a[2] - ref[2]};
        return norm(d) / norm(ref);
    }

    @Test
    void twoBodyForce() throws Exception {
        Parameters par = params(0.5, 0)
                .withOverride(Param.SofteningHalo, "0.01")
                .withOverride(Param.SofteningDisk, "0.01");
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        p.pos()[0] = 1.0;
        p.pos()[3] = 1.0;
        p.pos()[4] = 3.0;
        p.mass()[0] = 1.0;
        p.mass()[1] = 1.0;
        p.type()[0] = 1;
        p.type()[1] = 1;
        Octree t = Octree.build(p, s, 2, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        double[] acc = new double[3];
        w.evaluate(0, acc, true);
        assertEquals(1.0 / 9, norm(acc), 1e-12 / 9);
        assertEquals(0.0, acc[0], 0.0);
        assertTrue(acc[1] > 0, "particle 0 is pulled towards +y");
        assertEquals(0.0, acc[2], 0.0);

        w.evaluate(1, acc, true);
        assertEquals(1.0 / 9, norm(acc), 1e-12 / 9);
        assertTrue(acc[1] < 0, "particle 1 is pulled towards -y");
    }

    @Test
    void thetaZeroEqualsDirectSum() throws Exception {
        int n = 300;
        double g = 43007.1;
        Parameters par = params(0.0, 0);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        // Put a few pairs inside each other's softening to exercise the three kernel branches.
        for (int i = 0; i < 20; i += 2) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * (i + 1) + k] = p.pos()[3 * i + k] + 0.8 * (i + 1) / 20.0 * (k + 1);
            }
        }
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, g, false);

        double[] acc = new double[3];
        for (int i = 0; i < n; i++) {
            double cost = w.evaluate(i, acc, true);
            assertEquals(n, cost, 0.0, "every particle, itself included, is an interaction");
            double[] ref = directSum(p, s, n, i, g);
            assertEquals(0.0, relError(acc, ref), 1e-12, "particle " + i);
        }
    }

    @Test
    void defaultThetaWithinTolerance() throws Exception {
        int n = 1000;
        Parameters par = params(0.5, 0);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        double[] acc = new double[3];
        double[] err = new double[n];
        double totalCost = 0;
        for (int i = 0; i < n; i++) {
            totalCost += w.evaluate(i, acc, true);
            err[i] = relError(acc, directSum(p, s, n, i, 1.0));
        }
        Arrays.sort(err);
        assertTrue(err[n / 2] < 5e-3, "median relative error " + err[n / 2]);
        assertTrue(err[(int) (0.99 * n)] < 5e-2, "99th percentile " + err[(int) (0.99 * n)]);
        assertTrue(totalCost < 0.5 * n * n, "the tree must use nodes: mean cost " + totalCost / n);
    }

    @Test
    void relativeCriterionUsesOldAcc() throws Exception {
        int n = 1000;
        Parameters par = params(0.5, 1);
        Softening s = Softening.create(par);
        Particles p = randomParticles(n);
        Octree t = Octree.build(p, s, n, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        // First pass with Barnes-Hut gives the realistic (G-free) old acceleration.
        double[] acc = new double[3];
        double[] realistic = new double[n];
        for (int i = 0; i < n; i++) {
            w.evaluateRaw(i, acc, true);
            realistic[i] = norm(acc);
        }

        double costZero = 0;
        double costRealistic = 0;
        for (int i = 0; i < n; i++) {
            p.oldAcc()[i] = 0.0;
            costZero += w.evaluate(i, acc, false);
            p.oldAcc()[i] = realistic[i];
            costRealistic += w.evaluate(i, acc, false);
            double[] ref = directSum(p, s, n, i, 1.0);
            assertTrue(relError(acc, ref) < 5e-2, "relative criterion error, particle " + i);
        }
        assertEquals((double) n * n, costZero, 0.0, "oldAcc = 0 opens every massive node");
        // A huge oldAcc never opens by mass: only the "inside the cell" test opens the root.
        p.oldAcc()[0] = 1e300;
        assertTrue(w.evaluate(0, acc, false) > 1, "a cell containing the target is opened");
        assertTrue(costRealistic < 0.5 * costZero,
                "realistic oldAcc must open fewer nodes: " + costRealistic + " vs " + costZero);
    }

    @Test
    void unequalSofteningsUseMaxOfPair() throws Exception {
        Parameters par = params(0.5, 0);
        Softening s = Softening.create(par); // halo 1.0, disk 0.4: force softenings 2.8 and 1.12
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        p.pos()[0] = 0.25;
        p.pos()[3] = -0.25;
        p.mass()[0] = 1.0;
        p.mass()[1] = 1.0;
        p.type()[0] = 1;
        p.type()[1] = 2;
        Octree t = Octree.build(p, s, 2, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        double expected = 0.5 * splineFac(1.0, 0.5, 2.8);
        assertTrue(Math.abs(expected - 0.5 * splineFac(1.0, 0.5, 1.12)) > 0.1 * expected);
        double[] acc = new double[3];
        for (int target = 0; target < 2; target++) {
            double cost = w.evaluate(target, acc, true);
            assertEquals(2.0, cost, 0.0);
            assertEquals(expected, norm(acc), 1e-12 * expected, "particle " + target);
            assertEquals(0.0, acc[1], 0.0);
            assertEquals(0.0, acc[2], 0.0);
        }
    }

    @Test
    void mixedSofteningNodeIsOpenedInsideSoftening() throws Exception {
        // ErrTolTheta = 10: Barnes-Hut alone would use the root as a monopole.
        Parameters par = params(10.0, 0);
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(3, 0);
        p.setCounts(3, 0);
        double[] xyz = {0, 0, 0, 2.0, 0.5, 0.5, 2.2, 0.6, 0.6};
        System.arraycopy(xyz, 0, p.pos(), 0, xyz.length);
        p.mass()[0] = 1.0;
        p.mass()[1] = 1.0;
        p.mass()[2] = 2.0;
        p.type()[0] = 2;
        p.type()[1] = 1;
        p.type()[2] = 2;
        Octree t = Octree.build(p, s, 3, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        // Every node holds a halo (2.8) and a disk particle and lies within 2.8 of the target,
        // so all of them are opened and the result is the direct sum.
        double[] acc = new double[3];
        assertEquals(3.0, w.evaluate(0, acc, true), 0.0);
        assertEquals(0.0, relError(acc, directSum(p, s, 3, 0, 1.0)), 1e-12);
    }

    @Test
    void singleParticleHasZeroForce() throws Exception {
        Parameters par = params(0.5, 0);
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(4, 0);
        p.setCounts(1, 0);
        p.pos()[0] = 2.0;
        p.pos()[1] = -1.0;
        p.pos()[2] = 0.5;
        p.mass()[0] = 3.0;
        p.type()[0] = 1;
        Octree t = Octree.build(p, s, 1, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);

        double[] acc = {Double.NaN, Double.NaN, Double.NaN};
        for (boolean bh : new boolean[] {true, false}) {
            double cost = w.evaluate(0, acc, bh);
            assertEquals(0.0, acc[0], 0.0);
            assertEquals(0.0, acc[1], 0.0);
            assertEquals(0.0, acc[2], 0.0);
            // As force_treeevaluate: the zero-size root is used as a node at r = 0 (self term).
            assertEquals(1.0, cost, 0.0);
        }
    }

    @Test
    void emptyTreeHasZeroForce() throws Exception {
        Parameters par = params(0.5, 0);
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(4, 0);
        p.setCounts(0, 0);
        Octree t = Octree.build(p, s, 0, 1.5);
        TreeWalk w = new TreeWalk(t, p, s, par, 1.0, false);
        double[] acc = {Double.NaN, Double.NaN, Double.NaN};
        assertEquals(0.0, w.evaluate(0, acc, true), 0.0);
        assertEquals(0.0, norm(acc), 0.0);
    }
}
