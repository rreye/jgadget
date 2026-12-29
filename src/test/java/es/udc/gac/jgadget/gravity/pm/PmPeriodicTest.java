// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.time.Duration;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

class PmPeriodicTest {

    private static final int PM_GRID = 16;
    private static final double BOX = 100;
    private static final int N = 48;
    private static final Duration TIMEOUT = Duration.ofSeconds(20);

    /** Assignment of the global particles to the ranks. */
    @FunctionalInterface
    private interface Owner {
        int of(int i, int size);
    }

    /** Patches of about the whole box; from np = 3 on, the last rank has no particle. */
    private static final Owner ROUND_ROBIN = (i, size) -> i % (size > 2 ? size - 1 : size);

    /** Blocks of consecutive particles (thin patches in x when sorted by x); rank 0 is empty if np = 3 or more. */
    private static final Owner BLOCKS = (i, size) -> size > 2 ? 1 + i * (size - 1) / N : i * size / N;

    private static Particles local(Communicator c, double[][] pos, double[] mass, Owner owner) {
        int[] mine = IntStream.range(0, pos.length)
                .filter(i -> owner.of(i, c.size()) == c.rank()).toArray();
        Particles p = Particles.allocate(mine.length, 0);
        p.setCounts(mine.length, 0);
        for (int k = 0; k < mine.length; k++) {
            System.arraycopy(pos[mine[k]], 0, p.pos(), 3 * k, 3);
            p.mass()[k] = mass[mine[k]];
        }
        return p;
    }

    /** Global {@code gravPM} (3 per particle, in global order) of one force computation with G = 1. */
    private static double[] pmForce(int np, int pmGrid, double[][] pos, double[] mass, Owner owner,
            boolean deconvolve) {
        double[] out = new double[3 * pos.length];
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            Particles p = local(c, pos, mass, owner);
            PmPeriodic.create(c, pmGrid, BOX, deconvolve).force(p, 1.0);
            synchronized (out) {
                int k = 0;
                for (int i = 0; i < pos.length; i++) {
                    if (owner.of(i, c.size()) == c.rank()) {
                        System.arraycopy(p.gravPM(), 3 * k++, out, 3 * i, 3);
                    }
                }
            }
        });
        return out;
    }

    private static double[] pmForce(int np, int pmGrid, double[][] pos, double[] mass) {
        return pmForce(np, pmGrid, pos, mass, ROUND_ROBIN, true);
    }

    /** Random positions sorted by x; the first and last ones lie in the first and last cell of every axis. */
    private static double[][] positions() {
        Random rnd = new Random(42);
        double[][] pos = new double[N][3];
        for (double[] x : pos) {
            for (int j = 0; j < 3; j++) {
                x[j] = BOX * rnd.nextDouble();
            }
        }
        pos[0] = new double[] {0.5, 1, 1.5};
        pos[1] = new double[] {99.5, 99, 98.5};
        Arrays.sort(pos, (a, b) -> Double.compare(a[0], b[0]));
        return pos;
    }

    private static double[] masses() {
        Random rnd = new Random(43);
        double[] m = new double[N];
        for (int i = 0; i < N; i++) {
            m[i] = 0.5 + rnd.nextDouble();
        }
        return m;
    }

    /** Asserts that the largest {@code |a - ref|} is at most {@code tol} times the largest {@code |ref|}. */
    private static void assertClose(double[] ref, double[] a, double tol, String what) {
        double max = 0;
        double diff = 0;
        assertEquals(ref.length, a.length);
        for (int i = 0; i < ref.length; i++) {
            assertTrue(Double.isFinite(a[i]), what + ": not finite at " + i);
            max = Math.max(max, Math.abs(ref[i]));
            diff = Math.max(diff, Math.abs(a[i] - ref[i]));
        }
        assertTrue(max > 0, what);
        assertTrue(diff <= tol * max, what + ": relative difference " + diff / max);
    }

    @Test
    void splitScaleMatchesC() {
        PmPeriodic pm = PmPeriodic.create(new SerialCommunicator(), 128, 50000);
        assertEquals(488.28125, pm.asmth());
        assertEquals(2197.265625, pm.rcut());
    }

    @Test
    void invariantUnderWholeCellShift() {
        double[][] pos = positions();
        double[][] shifted = new double[N][3];
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < 3; j++) {
                shifted[i][j] = (pos[i][j] + 5 * BOX / PM_GRID) % BOX;
            }
        }
        double[] mass = masses();
        double[] ref = pmForce(1, PM_GRID, pos, mass);
        for (int np : new int[] {1, 3}) {
            assertClose(ref, pmForce(np, PM_GRID, shifted, mass), 1e-12, "np = " + np);
        }
    }

    @Test
    void conservesMomentum() {
        double[] mass = masses();
        double[] acc = pmForce(1, PM_GRID, positions(), mass);
        for (int j = 0; j < 3; j++) {
            double sum = 0;
            double abs = 0;
            for (int i = 0; i < N; i++) {
                sum += mass[i] * acc[3 * i + j];
                abs += Math.abs(mass[i] * acc[3 * i + j]);
            }
            assertTrue(abs > 0);
            assertTrue(Math.abs(sum) <= 1e-12 * abs, "component " + j + ": " + sum + " of " + abs);
        }
    }

    @Test
    void attractsThroughBoundary() {
        for (int j = 0; j < 3; j++) {
            double[][] pos = {{50, 50, 50}, {50, 50, 50}};
            pos[0][j] = 3;
            pos[1][j] = 97;
            for (int np : new int[] {1, 2}) {
                double[] acc = pmForce(np, PM_GRID, pos, new double[] {1, 1});
                assertTrue(acc[j] < 0, "axis " + j + ": " + acc[j]);
                assertTrue(acc[3 + j] > 0, "axis " + j + ": " + acc[3 + j]);
            }
        }
    }

    @Test
    void sameForcesForAnyRankCount() {
        double[][] pos = positions();
        double[] mass = masses();
        // The mesh of 8 cells is the smallest one: the patch plus its 6-cell buffer wraps around it.
        for (int pmGrid : new int[] {PM_GRID, 8}) {
            double[] ref = pmForce(1, pmGrid, pos, mass);
            for (int np : new int[] {2, 3, 5, 8, 17}) {
                String what = "PMGRID = " + pmGrid + ", np = " + np;
                assertClose(ref, pmForce(np, pmGrid, pos, mass, ROUND_ROBIN, true), 1e-12, what + ", round robin");
                assertClose(ref, pmForce(np, pmGrid, pos, mass, BLOCKS, true), 1e-12, what + ", blocks");
            }
        }
    }

    /**
     * Two particles on mesh points see no CIC smoothing, so the force on the massless one is the 4-point
     * difference of the potential summed directly over all the modes. This fixes the prefactor, the
     * Gaussian cut-off, the deconvolution and the weights of the difference.
     */
    @Test
    void matchesDirectModeSum() {
        double cell = BOX / PM_GRID;
        int[] d = {3, -2, 1};
        double[][] pos = {{2 * cell, 5 * cell, 15 * cell}, {5 * cell, 3 * cell, 0}};
        for (boolean deconvolve : new boolean[] {true, false}) {
            double[] acc = pmForce(1, PM_GRID, pos, new double[] {1, 0}, ROUND_ROBIN, deconvolve);
            double[] expected = new double[3];
            for (int j = 0; j < 3; j++) {
                double[] phi = new double[5];
                for (int s = -2; s <= 2; s++) {
                    int[] e = d.clone();
                    e[j] += s;
                    phi[s + 2] = potential(e, deconvolve);
                }
                expected[j] = -(8 * (phi[3] - phi[1]) - (phi[4] - phi[0])) / (12 * cell);
            }
            assertClose(expected, Arrays.copyOfRange(acc, 3, 6), 1e-12, "deconvolve = " + deconvolve);
        }
    }

    /** Potential, {@code d} cells away, of a unit mass on a mesh point: solution of the Poisson equation by modes. */
    private static double potential(int[] d, boolean deconvolve) {
        double asmth = 1.25 * BOX / PM_GRID;
        double sum = 0;
        for (int a = -PM_GRID / 2; a < PM_GRID / 2; a++) {
            for (int b = -PM_GRID / 2; b < PM_GRID / 2; b++) {
                for (int c = -PM_GRID / 2; c < PM_GRID / 2; c++) {
                    if (a == 0 && b == 0 && c == 0) {
                        continue;
                    }
                    double k2 = (a * a + b * b + c * c) * Math.pow(2 * Math.PI / BOX, 2);
                    double w = deconvolve ? Math.pow(sinc(a) * sinc(b) * sinc(c), -4) : 1;
                    sum += -4 * Math.PI / k2 * Math.exp(-k2 * asmth * asmth) * w
                            * Math.cos(2 * Math.PI * (a * d[0] + b * d[1] + c * d[2]) / PM_GRID);
                }
            }
        }
        return sum / (BOX * BOX * BOX);
    }

    private static double sinc(int k) {
        double x = Math.PI * k / PM_GRID;
        return k == 0 ? 1 : Math.sin(x) / x;
    }

    /** The tables give the bits of the expressions of pmforce_periodic, written as in C, for every index. */
    @Test
    void tablesHoldTheDirectExpressions() {
        for (int grid : new int[] {8, 64, 256}) {
            double[] sinc = PmPeriodic.sincTable(grid);
            assertEquals(grid, sinc.length);
            for (int i = 0; i < grid; i++) {
                double k = i > grid / 2 ? i - grid : i;
                double f = 1;
                if (k != 0) {
                    f = (Math.PI * k) / grid;
                    f = StrictMath.sin(f) / f;
                }
                assertEquals(Double.doubleToRawLongBits(f), Double.doubleToRawLongBits(sinc[i]),
                        "sinc " + i + " of " + grid);
            }

            double asmth2 = 2 * Math.PI * PmRegion.ASMTH / grid;
            asmth2 *= asmth2;
            double[] smoothing = PmPeriodic.smoothingTable(grid, asmth2);
            assertEquals(3 * (grid / 2) * (grid / 2) + 1, smoothing.length);
            assertEquals(0, smoothing[0]);
            for (int i = 1; i < smoothing.length; i++) {
                double k2 = i;
                assertEquals(Double.doubleToRawLongBits(-StrictMath.exp(-k2 * asmth2) / k2),
                        Double.doubleToRawLongBits(smoothing[i]), "smoothing " + i + " of " + grid);
            }
        }
    }

    @Test
    void acceptsParticleOnUpperEdge() {
        double[][] pos = positions();
        double[] mass = masses();
        pos[7] = new double[] {0, 0, 0};
        double[] ref = pmForce(1, PM_GRID, pos, mass);
        pos[7] = new double[] {BOX, BOX, BOX};
        assertClose(ref, pmForce(1, PM_GRID, pos, mass), 1e-12, "np = 1");
        assertClose(ref, pmForce(3, PM_GRID, pos, mass), 1e-12, "np = 3");
    }

    @Test
    void addsToGravPm() {
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            Particles p = local(c, positions(), masses(), ROUND_ROBIN);
            PmPeriodic pm = PmPeriodic.create(c, PM_GRID, BOX);
            pm.force(p, 1.0);
            double[] twice = Arrays.stream(p.gravPM()).map(a -> 2 * a).toArray();
            pm.force(p, 1.0);
            assertArrayEquals(twice, p.gravPM());
        });
    }

    @Test
    void rejectsParticleOutsideBox() {
        for (double x : new double[] {-1, 100.5, Double.NaN}) {
            double[][] pos = {{50, 50, 50}, {x, 20, 30}};
            CommException e = assertThrows(CommException.class,
                    () -> pmForce(2, PM_GRID, pos, new double[] {1, 1}));
            assertTrue(e.getCause() instanceof RankLocalException, String.valueOf(e.getCause()));
            assertTrue(e.getCause().getMessage().contains("(" + x + ", 20.0, 30.0)"), e.getCause().getMessage());
        }
    }

    @Test
    void rejectsInvalidSetup() {
        Communicator c = new SerialCommunicator();
        for (int pmGrid : new int[] {0, 4, 24}) {
            assertThrows(IllegalArgumentException.class, () -> PmPeriodic.create(c, pmGrid, BOX));
        }
        for (double box : new double[] {0, -1, Double.NaN, Double.POSITIVE_INFINITY}) {
            assertThrows(IllegalArgumentException.class, () -> PmPeriodic.create(c, PM_GRID, box));
        }
    }
}
