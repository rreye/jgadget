// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (driftfac.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.cosmology;

import static es.udc.gac.jgadget.units.PhysicalConstants.DRIFT_TABLE_LENGTH;

import es.udc.gac.jgadget.numeric.QagIntegrator;
import java.util.function.DoubleUnaryOperator;

/** Lookup tables of the cosmological drift and kick prefactors (comoving integration only). */
public final class DriftKickTables {

    private static final int WORKSIZE = 100000;

    private final double logTimeBegin;
    private final double logTimeMax;
    private final double timebaseInterval;
    private final double[] driftTable;
    private final double[] gravKickTable;
    private final double[] hydroKickTable;

    private DriftKickTables(double logTimeBegin, double logTimeMax, double timebaseInterval,
            double[] drift, double[] gravKick, double[] hydroKick) {
        this.logTimeBegin = logTimeBegin;
        this.logTimeMax = logTimeMax;
        this.timebaseInterval = timebaseInterval;
        this.driftTable = drift;
        this.gravKickTable = gravKick;
        this.hydroKickTable = hydroKick;
    }

    /** Equivalent of {@code init_drift_table}; {@code gamma} is the adiabatic index (GAMMA_MINUS1 = gamma - 1). */
    public static DriftKickTables create(Cosmology c, Timeline timeline, double gamma) {
        if (!timeline.comoving()) {
            throw new IllegalStateException("drift/kick tables are only used for comoving integration");
        }
        double logBegin = Math.log(timeline.timeBegin());
        double logMax = Math.log(timeline.timeMax());
        double gammaMinus1 = gamma - 1;

        DoubleUnaryOperator driftInteg = a -> 1 / (c.hubbleA(a) * a * a * a);
        DoubleUnaryOperator gravInteg = a -> 1 / (c.hubbleA(a) * a * a);
        DoubleUnaryOperator hydroInteg = a -> 1 / (c.hubbleA(a) * Math.pow(a, 3 * gammaMinus1) * a);

        double[] drift = new double[DRIFT_TABLE_LENGTH];
        double[] grav = new double[DRIFT_TABLE_LENGTH];
        double[] hydro = new double[DRIFT_TABLE_LENGTH];
        for (int i = 0; i < DRIFT_TABLE_LENGTH; i++) {
            double lower = Math.exp(logBegin);
            double upper = Math.exp(logBegin + ((logMax - logBegin) / DRIFT_TABLE_LENGTH) * (i + 1));
            drift[i] = QagIntegrator.integrate(driftInteg, lower, upper, 0, 1.0e-8, WORKSIZE);
            grav[i] = QagIntegrator.integrate(gravInteg, lower, upper, 0, 1.0e-8, WORKSIZE);
            hydro[i] = QagIntegrator.integrate(hydroInteg, lower, upper, 0, 1.0e-8, WORKSIZE);
        }
        return new DriftKickTables(logBegin, logMax, timeline.timebaseInterval(), drift, grav, hydro);
    }

    public double driftFactor(int ti0, int ti1) {
        return factor(driftTable, ti0, ti1);
    }

    public double gravKickFactor(int ti0, int ti1) {
        return factor(gravKickTable, ti0, ti1);
    }

    public double hydroKickFactor(int ti0, int ti1) {
        return factor(hydroKickTable, ti0, ti1);
    }

    /** Common body of get_drift_factor / get_gravkick_factor / get_hydrokick_factor. */
    private double factor(double[] table, int time0, int time1) {
        double a1 = logTimeBegin + time0 * timebaseInterval;
        double a2 = logTimeBegin + time1 * timebaseInterval;
        return interpolate(table, a2) - interpolate(table, a1);
    }

    private double interpolate(double[] table, double a) {
        double u = (a - logTimeBegin) / (logTimeMax - logTimeBegin) * DRIFT_TABLE_LENGTH;
        int i = (int) u;
        if (i >= DRIFT_TABLE_LENGTH) {
            i = DRIFT_TABLE_LENGTH - 1;
        }
        // Reproduced exactly from Gadget-2: the condition is "i <= 1", although the correct
        // one would be "i < 1". For 1 <= u < 2 the result is therefore u * table[0].
        if (i <= 1) {
            return u * table[0];
        }
        return table[i - 1] + (table[i] - table[i - 1]) * (u - i);
    }
}
