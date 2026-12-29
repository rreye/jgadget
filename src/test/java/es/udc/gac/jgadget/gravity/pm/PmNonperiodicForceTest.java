// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.Random;
import org.junit.jupiter.api.Test;

class PmNonperiodicForceTest {

    private static final int PM_GRID = 16;
    private static final Duration TIMEOUT = Duration.ofSeconds(10);

    /** Builds the local particles of {@code rank}: global particle {@code i} goes to rank {@code i % size}. */
    private static Particles local(Communicator c, double[][] pos, double[] mass) {
        int n = 0;
        for (int i = 0; i < pos.length; i++) {
            if (i % c.size() == c.rank()) {
                n++;
            }
        }
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        int k = 0;
        for (int i = 0; i < pos.length; i++) {
            if (i % c.size() == c.rank()) {
                System.arraycopy(pos[i], 0, p.pos(), 3 * k, 3);
                p.mass()[k] = mass[i];
                k++;
            }
        }
        return p;
    }

    /** Copies the local {@code gravPM} of {@code p} into the global array {@code out} (3 per particle). */
    private static void scatter(Communicator c, Particles p, double[] out) {
        int k = 0;
        for (int i = 0; 3 * i < out.length; i++) {
            if (i % c.size() == c.rank()) {
                System.arraycopy(p.gravPM(), 3 * k, out, 3 * i, 3);
                k++;
            }
        }
    }

    /**
     * Runs one PM force computation on {@code np} ranks, with the region placed on the particles,
     * and returns the global {@code gravPM} (3 per particle, in global order).
     */
    private static double[] pmForce(int np, int pmGrid, double[][] pos, double[] mass, double g) {
        double[] out = new double[3 * pos.length];
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, pmGrid);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, pm.grid(), 0);
            assertEquals(0, pm.force(r, p, g));
            synchronized (out) {
                scatter(c, p, out);
            }
        });
        return out;
    }

    /** Short-range fraction {@code f(u) = erfc(u) + 2u/sqrt(pi) exp(-u^2)} of the TreePM split. */
    private static double shortFraction(double u) {
        return Erfc.erfc(u) + 2 * u / Math.sqrt(Math.PI) * Math.exp(-u * u);
    }

    /** Asmth of the region fixed by the corners (-10,-10,-10) and (10,10,10) on the mesh of PM_GRID. */
    private static double asmth() {
        double[][] pos = {{-10, -10, -10}, {10, 10, 10}};
        return ThreadCommunicator.map(1, c -> {
            PmRegion r = PmRegion.init(c, local(c, pos, new double[2]), 2 * PM_GRID, 0);
            return r.asmth();
        }).get(0);
    }

    /** PM acceleration of a massless probe at (r, 0, 0) due to a unit mass at the origin (G = 1). */
    private static double[] probe(double r) {
        double[][] pos = {{-10, -10, -10}, {10, 10, 10}, {0, 0, 0}, {r, 0, 0}};
        double[] mass = {0, 0, 1, 0};
        double[] acc = pmForce(1, PM_GRID, pos, mass, 1.0);
        return new double[] {acc[9], acc[10], acc[11]};
    }

    @Test
    void pointMassMatchesLongRangeFraction() {
        double asmth = asmth();
        for (double m : new double[] {2, 4}) {
            double r = m * asmth;
            double[] a = probe(r);
            double u = r / (2 * asmth);
            double expected = -1.0 / (r * r) * (1 - shortFraction(u));
            // The force points to the source (negative x) and is along x.
            assertTrue(a[0] < 0, "ax = " + a[0]);
            assertTrue(Math.abs(a[1]) < 1e-3 * Math.abs(a[0]), "ay = " + a[1]);
            assertTrue(Math.abs(a[2]) < 1e-3 * Math.abs(a[0]), "az = " + a[2]);
            double rel = Math.abs(a[0] / expected - 1);
            double tol = m == 2 ? TOL_2 : TOL_4;
            assertTrue(rel <= tol, "r = " + m + " asmth: relative error " + rel + " > " + tol);
            // Regression pin, self-referential: the values this port gives (np = 1, deterministic),
            // recorded as a reference. The physical check above cannot see a 1%
            // change of the stencil weights (mutation of 4/3 by 1.01 moves ax by about +1.3%, inside
            // the 3x window and towards the analytic value), so this pin is what catches it.
            double pinned = m == 2 ? PIN_2 : PIN_4;
            assertEquals(pinned, a[0], 1e-12 * Math.abs(pinned), "r = " + m + " asmth: regression pin");
        }
    }

    /**
     * Tolerance of the PM force at r = 2 asmth: 3x the measured relative error 2.151e-2
     * (ax = -0.02023018457 against -0.02067483550; pmGrid 16, GRID 32).
     */
    private static final double TOL_2 = 6.5e-2;

    /**
     * Tolerance of the PM force at r = 4 asmth: 3x the measured relative error 5.743e-3
     * (ax = -0.01146549885 against -0.01153172375; pmGrid 16, GRID 32).
     */
    private static final double TOL_4 = 1.73e-2;

    /** ax at r = 2 asmth given by this port (regression pin, see pointMassMatchesLongRangeFraction). */
    private static final double PIN_2 = -0.020230184568734287;

    /** ax at r = 4 asmth given by this port (regression pin, see pointMassMatchesLongRangeFraction). */
    private static final double PIN_4 = -0.011465498854033532;

    @Test
    void sumWithShortRangeIsNewton() {
        double asmth = asmth();
        float[] table = ShortRangeTable.force();
        double asmthfac = 0.5 / asmth * (ShortRangeTable.NTAB / 3.0);
        for (double m : new double[] {2, 4}) {
            double r = m * asmth;
            double u = r / (2 * asmth);
            double tab = table[(int) (asmthfac * r)];
            assertEquals(shortFraction(u), tab, 1e-2, "table at u = " + u);
            double newton = -1.0 / (r * r);
            double[] a = probe(r);
            double tol = (m == 2 ? TOL_2 : TOL_4) * (1 - shortFraction(u)) + 1e-2;
            assertEquals(1.0, a[0] / newton + tab, tol, "PM + short range at r = " + m + " asmth");
        }
    }

    private static double[][] randomPositions(int n, long seed) {
        Random rnd = new Random(seed);
        double[][] pos = new double[n][3];
        for (double[] x : pos) {
            for (int j = 0; j < 3; j++) {
                x[j] = -10 + 20 * rnd.nextDouble();
            }
        }
        // Pin the extremes at -10 and 10: with an arbitrary bounding box the symmetrized region of
        // pm_init_regionsize can miss the extreme particle by one ulp (seed 11 does: x_min - xmintot =
        // -1.8e-15), and force() then returns 1, as Gadget-2 does.
        pos[0] = new double[] {-10, -10, -10};
        pos[1] = new double[] {10, 10, 10};
        return pos;
    }

    private static double[] randomMasses(int n, long seed) {
        Random rnd = new Random(seed);
        double[] m = new double[n];
        for (int i = 0; i < n; i++) {
            m[i] = 0.5 + rnd.nextDouble();
        }
        return m;
    }

    /** Largest {@code |a - ref|} over the largest {@code |ref|}. */
    private static double relToMax(double[] ref, double[] a) {
        double max = 0;
        double diff = 0;
        for (int i = 0; i < ref.length; i++) {
            max = Math.max(max, Math.abs(ref[i]));
            diff = Math.max(diff, Math.abs(a[i] - ref[i]));
        }
        assertTrue(max > 0);
        return diff / max;
    }

    @Test
    void npInvariance() {
        double[][] pos = randomPositions(200, 42);
        double[] mass = randomMasses(200, 43);
        double[] ref = pmForce(1, PM_GRID, pos, mass, 1.0);
        for (int np : new int[] {2, 3, 4, 8}) {
            double rel = relToMax(ref, pmForce(np, PM_GRID, pos, mass, 1.0));
            // Measured: 1.259e-15, 1.311e-15, 1.154e-15 and 1.573e-15 at np = 2, 3, 4 and 8 (the
            // summation order of the density exchange changes with np, as in C).
            assertTrue(rel <= 1e-10, "np = " + np + ": " + rel);
        }
    }

    @Test
    void emptyRanksParticipate() {
        double[][] pos = {{-3, 1, 2}, {4, -2, 5}};
        double[] mass = {1.0, 2.0};
        assertTimeoutPreemptively(TIMEOUT, () -> {
            double[] ref = pmForce(1, PM_GRID, pos, mass, 1.0);
            double rel8 = relToMax(ref, pmForce(8, PM_GRID, pos, mass, 1.0));
            // Measured: 0 (the two patches go to their slabs in the same order at any np).
            assertTrue(rel8 <= 1e-10);
            // GRID = 16 < np = 40: 24 ranks own no slab and 38 hold no particle.
            double[] ref8 = pmForce(1, 8, pos, mass, 1.0);
            double rel40 = relToMax(ref8, pmForce(40, 8, pos, mass, 1.0));
            // Measured: 0.
            assertTrue(rel40 <= 1e-10);
        });
    }

    @Test
    void outsideOneRankReturnsOneEverywhere() {
        double[][] pos = randomPositions(30, 7);
        double[] mass = randomMasses(30, 8);
        ThreadCommunicator.run(3, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, PM_GRID);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, pm.grid(), 0);
            if (c.rank() == 1) {
                p.pos()[3 * 2 + 1] = r.xmaxtot()[1] + 1e-6;
            }
            for (int i = 0; i < 3 * p.count(); i++) {
                p.gravPM()[i] = i + 0.25;
            }
            double[] before = p.gravPM().clone();
            assertEquals(1, pm.force(r, p, 1.0));
            assertArrayEquals(before, p.gravPM());
        });
    }

    @Test
    void boundaryParticleIsInside() {
        double[][] pos = {{-10, -10, -10}, {10, 10, 10}, {1, 2, 3}};
        double[] mass = {1, 1, 1};
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, PM_GRID);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, pm.grid(), 0);
            // the (-10,-10,-10) particle lies exactly on xmintot, so both boundaries are covered
            assertArrayEquals(new double[] {-10, -10, -10}, r.xmintot());
            System.arraycopy(r.xmaxtot(), 0, p.pos(), 3, 3);
            assertEquals(0, pm.force(r, p, 1.0));
            for (int j = 0; j < 3; j++) {
                assertTrue(Double.isFinite(p.gravPM()[3 + j]));
            }
            assertTrue(p.gravPM()[3] < 0, "pulled back to the other particles");
        });
    }

    @Test
    void accumulates() {
        double[][] pos = randomPositions(50, 11);
        double[] mass = randomMasses(50, 12);
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, PM_GRID);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, pm.grid(), 0);
            assertEquals(0, pm.force(r, p, 1.0));
            double[] once = p.gravPM().clone();
            assertEquals(0, pm.force(r, p, 1.0));
            for (int i = 0; i < 3 * p.count(); i++) {
                assertEquals(2 * once[i], p.gravPM()[i], 1e-12 * Math.abs(once[i]));
            }
        });
    }

    @Test
    void localPatchOutOfRangeThrows() {
        // No region placed for the solver's own GRID can trigger the check: a particle inside
        // [xmintot, xmaxtot] has slab >= floor(2.0005) = 2. A region placed for 2 * GRID halves the
        // slab indices: the particle at xmintot gets slab floor(2.0005 / 2) = 1 < 2. force() refuses such
        // a region up front, so this goes through forceUnchecked() (same body, no grid guard).
        double[][] pos = {{-10, -10, -10}, {10, 10, 10}};
        double[] mass = {1, 1};
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(1, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, PM_GRID);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, 2 * pm.grid(), 0);
            pm.forceUnchecked(r, p, 1.0);
        }));
        Throwable cause = e.getCause();
        assertTrue(cause instanceof RankLocalException, String.valueOf(cause));
        assertTrue(cause.getMessage().contains("131231"), cause.getMessage());
    }

    @Test
    void regionOfAnotherGridIsRejected() {
        double[][] pos = {{-10, -10, -10}, {10, 10, 10}};
        double[] mass = {1, 1};
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(1, TIMEOUT, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, PM_GRID);
            Particles p = local(c, pos, mass);
            PmRegion r = PmRegion.init(c, p, 2 * pm.grid(), 0);
            pm.force(r, p, 1.0);
        }));
        Throwable cause = e.getCause();
        assertTrue(cause instanceof IllegalArgumentException, String.valueOf(cause));
        assertTrue(cause.getMessage().contains("GRID = " + 2 * (2 * PM_GRID)), cause.getMessage());
    }
}
