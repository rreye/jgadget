// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import org.junit.jupiter.api.Test;

class PmStepsTest {

    private static final double H = 0.100000001545942;

    /** Newtonian [0, 1]: the timebase interval is exactly 2^-28, so every product below is exact. */
    private static final Timeline NEWTON = Timeline.create(false, 0.0, 1.0);
    private static final Timeline COMOVING = Timeline.create(true, 0.1, 1.0);

    private static PmSteps newtonian() {
        return new PmSteps(NEWTON, null);
    }

    /** A PM step state with {@code beg = 0} and {@code end = step} (a power of two). */
    private static PmSteps newtonianWithEnd(int step) {
        PmSteps pm = newtonian();
        pm.advance(0, step * NEWTON.timebaseInterval());
        assertEquals(0, pm.begStep());
        assertEquals(step, pm.endStep());
        return pm;
    }

    @Test
    void startsAtZero() {
        PmSteps pm = newtonian();
        assertEquals(0, pm.begStep());
        assertEquals(0, pm.endStep());
        assertTrue(pm.isPmStep(0));
        assertFalse(pm.isPmStep(1));
        assertFalse(pm.clampedLast());
    }

    @Test
    void clampOnlyAtOrAboveEnd() {
        PmSteps pm = newtonianWithEnd(8);
        assertEquals(5, pm.clamp(5));
        assertFalse(pm.clampedLast());
        assertEquals(8, pm.clamp(8));
        assertFalse(pm.clampedLast());
        assertEquals(8, pm.clamp(11));
        assertTrue(pm.clampedLast());
        // the flag describes the last call only
        assertEquals(5, pm.clamp(5));
        assertFalse(pm.clampedLast());
        assertTrue(pm.isPmStep(8));
        assertFalse(pm.isPmStep(7));
    }

    @Test
    void advanceGrowsOnlyIfAligned() {
        double want = 32 * NEWTON.timebaseInterval();
        PmSteps pm = newtonianWithEnd(8);
        // end = 8, 16, 24: (TIMEBASE - end) % 32 != 0, so the step stays 8 although 32 is allowed
        for (int end : new int[] {8, 16, 24}) {
            assertTrue((TIMEBASE - end) % 32 != 0);
            pm.advance(end, want);
            assertEquals(end, pm.begStep());
            assertEquals(end + 8, pm.endStep());
        }
        // end = 32 is aligned: the step grows to the allowed power of two
        assertEquals(0, (TIMEBASE - 32) % 32);
        pm.advance(32, want);
        assertEquals(32, pm.begStep());
        assertEquals(64, pm.endStep());
    }

    @Test
    void advanceShrinksWithoutAlignmentCheck() {
        PmSteps pm = newtonianWithEnd(64);
        pm.advance(64, 8.5 * NEWTON.timebaseInterval());
        assertEquals(64, pm.begStep());
        assertEquals(72, pm.endStep());
    }

    @Test
    void advanceIsZeroAtTimebase() {
        PmSteps pm = newtonian();
        pm.advance(0, TIMEBASE * NEWTON.timebaseInterval());
        assertEquals(TIMEBASE, pm.endStep());

        // The last PM step: the kick goes from the middle of the step to its end, and the step is 0.
        double last = pm.advance(TIMEBASE, 1.0);
        assertEquals(TIMEBASE, pm.begStep());
        assertEquals(TIMEBASE, pm.endStep());
        assertEquals((TIMEBASE - TIMEBASE / 2) * NEWTON.timebaseInterval(), last);

        // A further call has nothing left: no NaN, a zero kick
        double none = pm.advance(TIMEBASE, 1.0);
        assertEquals(TIMEBASE, pm.endStep());
        assertEquals(0.0, none);
    }

    @Test
    void advanceKickFactor() {
        double dti = NEWTON.timebaseInterval();
        PmSteps pm = newtonian();
        // tstart = 0, step = 8, tend = 0 + 8 / 2
        assertEquals((4 - 0) * dti, pm.advance(0, 8 * dti));
        // tstart = (0 + 8) / 2 = 4, step = 8 (not aligned to grow), tend = 8 + 4
        assertEquals((12 - 4) * dti, pm.advance(8, 64 * dti));
        // tstart = (8 + 16) / 2 = 12, tend = 16 + 4
        assertEquals((20 - 12) * dti, pm.advance(16, 8 * dti));

        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, H), COMOVING, GAMMA);
        PmSteps pc = new PmSteps(COMOVING, tables);
        double dtc = COMOVING.timebaseInterval();
        int step = 1024;
        assertEquals(tables.gravKickFactor(0, step / 2), pc.advance(0, 1500 * dtc));
        assertEquals(step, pc.endStep());
        // second step: tstart = step / 2, tend = step + step / 2 (the displacement bound 1500 * dtc keeps 1024)
        assertEquals(tables.gravKickFactor(step / 2, step + step / 2), pc.advance(step, 1500 * dtc));
        assertEquals(step, pc.begStep());
        assertEquals(2 * step, pc.endStep());
    }

    @Test
    void gravKickPmMatchesIoC() {
        double dti = NEWTON.timebaseInterval();
        PmSteps pm = newtonianWithEnd(8);
        // io.c: (Ti_Current - (beg + end) / 2) * Timebase_interval
        assertEquals((6 - 4) * dti, pm.gravKickPm(6));
        assertEquals((8 - 4) * dti, pm.gravKickPm(8));
        assertEquals(0.0, pm.gravKickPm(4));

        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, H), COMOVING, GAMMA);
        PmSteps pc = new PmSteps(COMOVING, tables);
        // a long step, so that the first cells of the table (a C quirk) do not matter
        pc.advance(0, 1.5 * (TIMEBASE / 4) * COMOVING.timebaseInterval());
        int end = pc.endStep();
        assertEquals(TIMEBASE / 4, end);
        int ti = 3 * end / 4;
        double expected = tables.gravKickFactor(0, ti) - tables.gravKickFactor(0, end / 2);
        assertEquals(expected, pc.gravKickPm(ti));
        // Einstein-de Sitter: the kick factor is 2/H (sqrt(a1) - sqrt(a0)), up to the table interpolation
        double a0 = COMOVING.time(end / 2);
        double a1 = COMOVING.time(ti);
        assertEquals(2 / H * (Math.sqrt(a1) - Math.sqrt(a0)), pc.gravKickPm(ti), 1e-4 * Math.abs(expected));
    }

    @Test
    void stateRoundTrip() throws Exception {
        PmSteps pm = new PmSteps(Timeline.create(false, 0, 1), null);
        pm.advance(0, 0.3);
        pm.advance(pm.endStep(), 0.1);
        assertTrue(pm.begStep() > 0 && pm.endStep() > pm.begStep());
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        pm.writeState(new DataOutputStream(bytes));
        PmSteps q = new PmSteps(Timeline.create(false, 0, 1), null);
        q.restore(PmSteps.State.read(new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()))));
        assertEquals(pm.begStep(), q.begStep());
        assertEquals(pm.endStep(), q.endStep());
    }
}
