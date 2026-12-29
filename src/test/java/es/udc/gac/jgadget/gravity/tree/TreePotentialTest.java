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

class TreePotentialTest {

    private static final double BOX = 100.0;

    /** galaxy.param (halo softening 1.0, disk 0.4) with the given opening parameters. */
    private static Parameters params(double theta, int criterion) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.ErrTolTheta, Double.toString(theta))
                .withOverride(Param.TypeOfOpeningCriterion, Integer.toString(criterion));
    }

    /** Spline-softened potential of a mass at distance r, with the constants of C's potential walk. */
    private static double splinePot(double mass, double r, double h) {
        if (r >= h) {
            return -mass / r;
        }
        double hInv = 1.0 / h;
        double u = r * hInv;
        double wp;
        if (u < 0.5) {
            wp = -2.8 + u * u * (5.333333333333 + u * u * (6.4 * u - 9.6));
        } else {
            wp = -3.2 + 0.066666666667 / u
                    + u * u * (10.666666666667 + u * (-16.0 + u * (9.6 - 2.133333333333 * u)));
        }
        return mass * hInv * wp;
    }

    @Test
    void twoBodyPotential() throws Exception {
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
        TreePotential tp = new TreePotential(t, p, s, par, 1.0);

        assertEquals(-1.0 / 3, tp.evaluate(0, true), 1e-12);
        assertEquals(-1.0 / 3, tp.evaluate(1, true), 1e-12);
    }

    /** A distant group is one node: its mass at its center of mass, which is not the center of the cell. */
    @Test
    void acceptedNodeIsAPointMassAtItsCenterOfMass() throws Exception {
        for (int criterion = 0; criterion <= 1; criterion++) {
            Parameters par = params(0.5, criterion)
                    .withOverride(Param.SofteningHalo, "0.01")
                    .withOverride(Param.SofteningDisk, "0.01");
            Softening s = Softening.create(par);
            double[][] pos = {{0, 1, 3}, {50, 50.9, 50.2}, {51, 50, 50.5}, {50.3, 50.1, 51}};
            double[] mass = {1, 1, 2, 3};
            Particles p = Particles.allocate(4, 0);
            p.setCounts(4, 0);
            double m = 0;
            double[] cm = new double[3];
            double direct = 0;
            for (int i = 0; i < 4; i++) {
                System.arraycopy(pos[i], 0, p.pos(), 3 * i, 3);
                p.mass()[i] = mass[i];
                p.type()[i] = 1;
                if (i > 0) {
                    m += mass[i];
                    for (int k = 0; k < 3; k++) {
                        cm[k] += mass[i] * pos[i][k];
                    }
                    direct -= mass[i] / distance(pos[i], pos[0]);
                }
            }
            for (int k = 0; k < 3; k++) {
                cm[k] /= m;
            }
            p.oldAcc()[0] = 1; // the relative criterion accepts the node with any acceleration of this order
            Octree t = Octree.build(p, s, 4, 4);
            TreePotential tp = new TreePotential(t, p, s, par, 1.0);

            double whole = -m / distance(cm, pos[0]);
            // the walk adds the potential of the particle on itself, -100 here, and evaluate takes it away
            assertEquals(whole, tp.evaluate(0, criterion == 0), 1e-13, "criterion " + criterion);
            assertTrue(Math.abs(direct - whole) > 1e-8, "the node and its particles must differ");
        }
    }

    /** Both opening criteria, against a recursion over the daughters that decides on its own which nodes to open. */
    @Test
    void walkEqualsARecursiveSum() throws Exception {
        int n = 300;
        for (int criterion = 0; criterion <= 1; criterion++) {
            Parameters par = params(0.7, criterion)
                    .withOverride(Param.ErrTolForceAcc, "1")
                    .withOverride(Param.SofteningHalo, "1e-6")
                    .withOverride(Param.SofteningDisk, "1e-6");
            Softening s = Softening.create(par);
            Particles p = Particles.allocate(n, 0);
            p.setCounts(n, 0);
            Random rnd = new Random(4321);
            for (int i = 0; i < n; i++) {
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] = BOX * Math.pow(rnd.nextDouble(), k + 1); // a different distribution in each axis
                }
                p.mass()[i] = 0.5 + rnd.nextDouble();
                p.type()[i] = 1;
                p.oldAcc()[i] = Math.pow(10, i % 7 - 4); // from opening nearly all to accepting all but the nodes around
            }
            Octree t = Octree.build(p, s, n, 1.5);
            TreePotential tp = new TreePotential(t, p, s, par, 1.0);
            for (int i = 0; i < n; i++) {
                double ref = recursiveSum(t, p, i, t.rootNode(), criterion == 0);
                assertEquals(0.0, (tp.evaluate(i, criterion == 0) - ref) / ref, 1e-8, "criterion " + criterion + " particle " + i);
            }
        }
    }

    private static double recursiveSum(Octree t, Particles p, int target, int no, boolean barnesHut) {
        double[] x = Arrays.copyOfRange(p.pos(), 3 * target, 3 * target + 3);
        if (no < t.firstNode()) {
            return no == target ? 0 : -p.mass()[no] / distance(x, Arrays.copyOfRange(p.pos(), 3 * no, 3 * no + 3));
        }
        int k = no - t.firstNode();
        double[] s = {t.sx()[k], t.sy()[k], t.sz()[k]};
        double[] c = {t.cx()[k], t.cy()[k], t.cz()[k]};
        double len = t.len()[k];
        double m = t.mass()[k];
        double r = distance(x, s);
        boolean inside = true;
        for (int j = 0; j < 3; j++) {
            inside &= Math.abs(c[j] - x[j]) < 0.60 * len;
        }
        if (barnesHut ? r > 0 && len / r <= 0.7 : !inside && m * len * len <= Math.pow(r, 4) * p.oldAcc()[target]) {
            return -m / r;
        }
        double sum = 0;
        for (int j = 0; j < 8; j++) {
            int daughter = t.suns()[8 * k + j];
            sum += daughter < 0 ? 0 : recursiveSum(t, p, target, daughter, barnesHut);
        }
        return sum;
    }

    private static double distance(double[] a, double[] b) {
        return Math.sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])
                + (a[2] - b[2]) * (a[2] - b[2]));
    }

    @Test
    void thetaZeroEqualsDirectSum() throws Exception {
        int n = 200;
        double g = 43007.1;
        Parameters par = params(0.0, 0);
        Softening s = Softening.create(par);
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(8765);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 2));
        }
        // Put a few pairs inside each other's softening to exercise the three kernel branches.
        for (int i = 0; i < 20; i += 2) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * (i + 1) + k] = p.pos()[3 * i + k] + 0.8 * (i + 1) / 20.0 * (k + 1);
            }
        }
        Octree t = Octree.build(p, s, n, 1.5);
        TreePotential tp = new TreePotential(t, p, s, par, g);

        double[] pos = p.pos();
        for (int i = 0; i < n; i++) {
            double ref = 0;
            for (int j = 0; j < n; j++) {
                if (j == i) {
                    continue;
                }
                double dx = pos[3 * j] - pos[3 * i];
                double dy = pos[3 * j + 1] - pos[3 * i + 1];
                double dz = pos[3 * j + 2] - pos[3 * i + 2];
                double r = Math.sqrt(dx * dx + dy * dy + dz * dz);
                double h = Math.max(s.force(p.type()[i]), s.force(p.type()[j]));
                ref += splinePot(p.mass()[j], r, h);
            }
            ref *= g;
            assertEquals(0.0, (tp.evaluate(i, true) - ref) / ref, 1e-12, "particle " + i);
        }
    }
}
