// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class LongRangeTest {

    private static final int PM_GRID = 16;
    private static final Duration TIMEOUT = Duration.ofSeconds(10);
    private static final int NP = 3;

    /** The particles of {@code rank}: global particle {@code i} goes to rank {@code i % size}; corners at +-10. */
    private static Particles local(Communicator c, double mass) {
        int total = 20;
        Random rnd = new Random(7);
        double[][] pos = new double[total][3];
        for (int i = 0; i < total; i++) {
            for (int j = 0; j < 3; j++) {
                pos[i][j] = -10 + 20 * rnd.nextDouble();
            }
        }
        pos[0] = new double[] {-10, -10, -10};
        pos[1] = new double[] {10, 10, 10};
        int n = 0;
        for (int i = 0; i < total; i++) {
            if (i % c.size() == c.rank()) {
                n++;
            }
        }
        Particles p = Particles.allocate(n + 1, 0);
        p.setCounts(n, 0);
        int k = 0;
        for (int i = 0; i < total; i++) {
            if (i % c.size() == c.rank()) {
                System.arraycopy(pos[i], 0, p.pos(), 3 * k, 3);
                p.mass()[k] = mass;
                k++;
            }
        }
        return p;
    }

    private static LongRange longRange(Communicator c, Particles p, boolean comoving) {
        return new LongRange(c, p, PM_GRID, 0, 1.0, 0.7, 0.3, 0.6, comoving);
    }

    @Test
    void zeroesStaleGravPM() {
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            lr.initRegion();
            lr.force();
            double[] first = Arrays.copyOf(p.gravPM(), 3 * p.count());
            Arrays.fill(p.gravPM(), 1.0e30);
            lr.force();
            for (int i = 0; i < 3 * p.count(); i++) {
                assertEquals(first[i], p.gravPM()[i], "component " + i);
            }
            // Slots past count() are not particles and stay untouched.
            assertEquals(1.0e30, p.gravPM()[3 * p.count()]);
        });
    }

    @Test
    void comovingTermIsExact() {
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            double h = 0.7;
            double om0 = 0.3;
            double oml = 0.6;
            // Massless particles: the PM force is zero, only the cosmological term is left.
            Particles p = local(c, 0.0);
            LongRange lr = new LongRange(c, p, PM_GRID, 0, 1.0, h, om0, oml, true);
            lr.initRegion();
            Arrays.fill(p.gravPM(), 5.0);
            lr.force();
            double fac = 0.5 * h * h * om0;
            for (int i = 0; i < 3 * p.count(); i++) {
                assertEquals(fac * p.pos()[i], p.gravPM()[i], "comoving component " + i);
            }

            Particles q = local(c, 0.0);
            LongRange lq = new LongRange(c, q, PM_GRID, 0, 1.0, h, om0, oml, false);
            lq.initRegion();
            lq.force();
            double facL = oml * h * h;
            for (int i = 0; i < 3 * q.count(); i++) {
                assertEquals(facL * q.pos()[i], q.gravPM()[i], "lambda component " + i);
            }
        });
    }

    @Test
    void retriesWithNewRegionWhenOutside() {
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            PmRegion old = lr.initRegion();
            if (c.rank() == 1) {
                // Global particle 1, the (10,10,10) corner, goes to x = 15: outside the old region on one rank
                // only. The new x extent [-10, 15] is exact in floating point, so that no particle is left 1 ulp
                // outside the new region (an effect of the C algorithm without ENLARGEREGION).
                p.pos()[0] = 15;
            }
            lr.force();
            PmRegion now = lr.region();
            assertTrue(now != old);
            assertTrue(now.xmaxtot()[0] >= 15 && now.xmintot()[0] <= -10, "region " + now.describe());
            for (int i = 0; i < 3 * p.count(); i++) {
                assertTrue(Double.isFinite(p.gravPM()[i]), "component " + i);
            }
            for (int i = 0; i < p.count(); i++) {
                for (int j = 0; j < 3; j++) {
                    double x = p.pos()[3 * i + j];
                    assertTrue(x >= now.xmintot()[j] && x <= now.xmaxtot()[j]);
                }
            }
        });
    }

    /** The outcome of {@link #moveOutAndForce}, per rank. */
    private record Outcome(List<String> heard, String region, double[] gravPM) {}

    /**
     * Places the region on {@link #local} particles, moves global particle 1 (the +10 corner, on rank 1) to x = 15,
     * outside the old region, and calls {@code force()}.
     */
    private static List<Outcome> moveOutAndForce(boolean listener) {
        return ThreadCommunicator.map(NP, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            List<String> heard = new ArrayList<>();
            if (listener) {
                lr.setRegionListener(heard::add);
            }
            lr.initRegion();
            assertEquals(0, heard.size(), "initRegion must not tell the listener");
            if (c.rank() == 1) {
                p.pos()[0] = 15;
            }
            lr.force();
            return new Outcome(heard, lr.region().describe(), Arrays.copyOf(p.gravPM(), 3 * p.count()));
        });
    }

    /**
     * A particle that leaves the mesh between two {@code force()} calls makes the retry place the region anew, and
     * the listener of every rank receives the description of that new region, exactly once; the placement of the
     * start-up ({@code initRegion}) tells it nothing. The listener changes nothing in the force: {@code gravPM} is
     * bit for bit that of a run without a listener.
     */
    @Test
    void retryPrintsTheRegionAgain() {
        List<Outcome> with = moveOutAndForce(true);
        List<Outcome> without = moveOutAndForce(false);
        for (int r = 0; r < NP; r++) {
            List<String> heard = with.get(r).heard();
            assertEquals(1, heard.size(), "one retry on rank " + r);
            assertEquals(with.get(r).region(), heard.get(0));
            assertTrue(heard.get(0).contains("Allowed region for isolated PM mesh (coarse):"), heard.get(0));
            assertEquals(without.get(r).region(), heard.get(0));
            double[] a = with.get(r).gravPM();
            double[] b = without.get(r).gravPM();
            assertEquals(b.length, a.length);
            for (int i = 0; i < a.length; i++) {
                assertEquals(Double.doubleToRawLongBits(b[i]), Double.doubleToRawLongBits(a[i]),
                        "rank " + r + " component " + i);
            }
        }
    }

    /** Without a retry the listener hears nothing, over several calls. */
    @Test
    void noRetryPrintsNothing() {
        int[] heard = new int[NP];
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            lr.setRegionListener(text -> heard[c.rank()]++);
            lr.initRegion();
            lr.force();
            lr.force();
        });
        for (int r = 0; r < NP; r++) {
            assertEquals(0, heard[r], "rank " + r);
        }
    }

    @Test
    void secondFailureThrows() {
        RankLocalException[] seen = new RankLocalException[NP];
        int[] calls = new int[NP];
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = new LongRange(c, p, PM_GRID, 0, 1.0, 0.7, 0.3, 0.6, false, (r, pp, g) -> {
                calls[c.rank()]++;
                return 1;
            });
            lr.initRegion();
            try {
                lr.force();
            } catch (RankLocalException e) {
                seen[c.rank()] = e;
            }
        });
        for (int r = 0; r < NP; r++) {
            assertNotNull(seen[r], "rank " + r);
            assertTrue(seen[r].getMessage().contains("68687"), seen[r].getMessage());
            assertEquals(2, calls[r], "the force is tried exactly twice on rank " + r);
        }
    }

    /** Particles of {@code rank} inside the periodic box {@code [0, box]}: global particle {@code i} by rank. */
    private static Particles inBox(Communicator c, double box) {
        Particles p = local(c, 1.0);
        for (int k = 0; k < 3 * p.count(); k++) {
            p.pos()[k] = (p.pos()[k] + 10) / 20 * box;
        }
        return p;
    }

    /** {@code long_range_force} with {@code PERIODIC}: only the mesh force, over zeros, no cosmological term. */
    @Test
    void periodicForceHasNoCosmologicalTerm() {
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            double box = 100;
            double g = 43.0;
            Particles expected = inBox(c, box);
            PmPeriodic.create(c, PM_GRID, box).force(expected, g);

            Particles p = inBox(c, box);
            LongRange lr = LongRange.periodic(c, p, PM_GRID, box, g);
            Arrays.fill(p.gravPM(), 1.0e30);
            lr.force(); // no initRegion() needed
            for (int i = 0; i < 3 * p.count(); i++) {
                assertEquals(expected.gravPM()[i], p.gravPM()[i], "component " + i);
                assertTrue(p.gravPM()[i] != 0, "component " + i);
            }
            assertEquals(1.0e30, p.gravPM()[3 * p.count()]);
        });
    }

    @Test
    void periodicSplitScales() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = LongRange.periodic(c, p, 128, 50000, 1.0);
            assertTrue(lr.periodic());
            assertEquals(488.28125, lr.asmth());
            assertEquals(2197.265625, lr.rcut());
            assertThrows(IllegalStateException.class, lr::initRegion);
            assertThrows(IllegalStateException.class, lr::region);
        });
    }

    @Test
    void isolatedSplitScalesFollowTheRegion() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            assertFalse(lr.periodic());
            assertThrows(IllegalStateException.class, lr::asmth);
            assertThrows(IllegalStateException.class, lr::rcut);
            lr.initRegion();
            double before = lr.asmth();
            assertEquals(lr.region().asmth(), before);
            assertEquals(lr.region().rcut(), lr.rcut());
            p.pos()[0] = 40; // outside: force() places the mesh anew
            lr.force();
            assertTrue(lr.asmth() > before);
            assertEquals(lr.region().asmth(), lr.asmth());
            assertEquals(lr.region().rcut(), lr.rcut());
        });
    }

    @Test
    void usesPmGridTwice() {
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            PmRegion r = lr.initRegion();
            assertEquals(2 * PM_GRID, r.grid());
            assertEquals(2 * PM_GRID, lr.region().grid());
        });
    }

    @Test
    void rejectsBadPmGrid() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            for (int bad : new int[] {0, 4, 6, 12, 24, -8}) {
                assertThrows(IllegalArgumentException.class,
                        () -> new LongRange(c, p, bad, 0, 1.0, 0.7, 0.3, 0.6, false), "pmGrid " + bad);
            }
        });
    }

    @Test
    void forceBeforeInitRegionThrows() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            LongRange lr = longRange(c, local(c, 1.0), false);
            assertThrows(IllegalStateException.class, lr::force);
            assertThrows(IllegalStateException.class, lr::region);
        });
    }

    /** A restored region is the saved one, not the one the present particles would give, and so is the force. */
    @Test
    void restoredRegionIsNotPlacedAnew() {
        ThreadCommunicator.run(NP, TIMEOUT, c -> {
            Particles p = local(c, 1.0);
            LongRange lr = longRange(c, p, false);
            PmRegion region = lr.initRegion();
            for (int k = 0; k < 3 * p.count(); k++) {
                p.pos()[k] *= 0.7;
            }
            lr.force();
            double[] want = Arrays.copyOf(p.gravPM(), 3 * p.count());

            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            assertDoesNotThrow(() -> region.writeState(new DataOutputStream(bytes)));
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
            PmRegion read = assertDoesNotThrow(() -> PmRegion.readState(in));
            assertEquals(0, assertDoesNotThrow(in::available));
            // describe() prints meshInner and rounds the rest
            assertEquals(region.describe(), read.describe());
            assertEquals(region.grid(), read.grid());
            assertEquals(region.totalMeshSize(), read.totalMeshSize());
            assertEquals(region.asmth(), read.asmth());
            assertEquals(region.rcut(), read.rcut());
            assertArrayEquals(region.xmintot(), read.xmintot());
            assertArrayEquals(region.xmaxtot(), read.xmaxtot());
            assertArrayEquals(region.corner(), read.corner());
            assertArrayEquals(region.upperCorner(), read.upperCorner());

            LongRange resumed = longRange(c, p, false);
            resumed.restoreRegion(read);
            resumed.force();
            assertArrayEquals(want, Arrays.copyOf(p.gravPM(), 3 * p.count()));
            resumed.initRegion();
            assertTrue(resumed.asmth() < read.asmth(), "precondition: the present particles give another region");

            LongRange otherMesh = new LongRange(c, p, 2 * PM_GRID, 0, 1.0, 0.7, 0.3, 0.6, false);
            assertThrows(IllegalArgumentException.class, () -> otherMesh.restoreRegion(read));
            LongRange periodic = LongRange.periodic(c, p, PM_GRID, 20, 1.0);
            assertThrows(IllegalStateException.class, () -> periodic.restoreRegion(read));
        });
    }
}
