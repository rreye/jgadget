// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.cosmology;

import static es.udc.gac.jgadget.units.PhysicalConstants.DRIFT_TABLE_LENGTH;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class DriftKickTablesTest {

    private static final double H = 0.100000001545942;
    private static final Cosmology EDS = new Cosmology(1.0, 0.0, H);
    private static final Timeline TL = Timeline.create(true, 0.1, 1.0);

    private static void assertRel(double expected, double actual, double tol) {
        assertEquals(expected, actual, Math.abs(expected) * tol);
    }

    @Test
    void einsteinDeSitterDrift() {
        DriftKickTables t = DriftKickTables.create(EDS, TL, GAMMA);
        int ti0 = TIMEBASE / 4;
        int ti1 = TIMEBASE;
        double a0 = TL.time(ti0);
        double a1 = TL.time(ti1);
        double expected = 2 / H * (Math.pow(a0, -0.5) - Math.pow(a1, -0.5));
        assertRel(expected, t.driftFactor(ti0, ti1), 1e-6);
    }

    @Test
    void einsteinDeSitterGravKick() {
        DriftKickTables t = DriftKickTables.create(EDS, TL, GAMMA);
        int ti0 = TIMEBASE / 4;
        int ti1 = TIMEBASE;
        double a0 = TL.time(ti0);
        double a1 = TL.time(ti1);
        double expected = 2 / H * (Math.sqrt(a1) - Math.sqrt(a0));
        assertRel(expected, t.gravKickFactor(ti0, ti1), 1e-6);
    }

    @Test
    void hydroKickEqualsDriftForGamma53InEdS() {
        DriftKickTables t = DriftKickTables.create(EDS, TL, 5.0 / 3);
        int ti0 = TIMEBASE / 8;
        int ti1 = TIMEBASE / 2;
        assertRel(t.driftFactor(ti0, ti1), t.hydroKickFactor(ti0, ti1), 1e-9);
    }

    @Test
    void firstCellsUseCQuirk() {
        DriftKickTables t = DriftKickTables.create(EDS, TL, GAMMA);
        // For u < 2 the C code returns u * Table[0] (it tests i1 <= 1 instead of i1 < 1).
        int tiA = (int) (1.5 * TIMEBASE / DRIFT_TABLE_LENGTH);
        int tiB = (int) (0.4 * TIMEBASE / DRIFT_TABLE_LENGTH);
        double uA = uOf(tiA);
        double uB = uOf(tiB);
        // linear in u (tolerance allows for the log(a)-logTimeBegin cancellation, as in C), with Table[0] = integral over the first table cell
        assertEquals(uA / uB, t.driftFactor(0, tiA) / t.driftFactor(0, tiB), 1e-10 * uA / uB);
        double a1 = Math.exp(Math.log(0.1) + Math.log(10.0) / DRIFT_TABLE_LENGTH);
        double table0 = 2 / H * (Math.pow(0.1, -0.5) - Math.pow(a1, -0.5));
        assertRel(uA * table0, t.driftFactor(0, tiA), 1e-6);
    }

    private static double uOf(int ti) {
        return (TL.timebaseInterval() * ti) / (Math.log(1.0) - Math.log(0.1)) * DRIFT_TABLE_LENGTH;
    }

    @Test
    void newtonianRejected() {
        assertThrows(IllegalStateException.class,
                () -> DriftKickTables.create(EDS, Timeline.create(false, 0.1, 1.0), GAMMA));
    }
}
