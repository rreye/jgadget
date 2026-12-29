// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (gravtree.c, set_softenings), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;

/**
 * Per-type gravitational softening lengths ({@code All.SofteningTable} and
 * {@code All.ForceSoftening}). In comoving integrations the physical softening is bounded by the
 * {@code Softening*MaxPhys} values, so the table must be refreshed whenever the time changes.
 */
public final class Softening {

    private static final int NTYPES = 6;

    /** Parameter tags indexed by particle type (gas, halo, disk, bulge, stars, boundary). */
    private static final Param[] SOFTENING = {
        Param.SofteningGas, Param.SofteningHalo, Param.SofteningDisk,
        Param.SofteningBulge, Param.SofteningStars, Param.SofteningBndry
    };
    private static final Param[] MAX_PHYS = {
        Param.SofteningGasMaxPhys, Param.SofteningHaloMaxPhys, Param.SofteningDiskMaxPhys,
        Param.SofteningBulgeMaxPhys, Param.SofteningStarsMaxPhys, Param.SofteningBndryMaxPhys
    };

    private final double[] softening = new double[NTYPES];
    private final double[] maxPhys = new double[NTYPES];
    private final double[] table = new double[NTYPES];
    private final double[] force = new double[NTYPES];

    private Softening(Parameters params) {
        for (int t = 0; t < NTYPES; t++) {
            softening[t] = params.getDouble(SOFTENING[t]);
            maxPhys[t] = params.getDouble(MAX_PHYS[t]);
        }
    }

    /** Reads the softening parameters and fills the table for the non-comoving case. */
    public static Softening create(Parameters params) {
        Softening s = new Softening(params);
        s.update(0.0, false);
        return s;
    }

    /**
     * Recomputes the tables ({@code set_softenings}).
     *
     * @param time the current scale factor (ignored unless {@code comoving})
     * @param comoving whether {@code ComovingIntegrationOn} is set
     */
    public void update(double time, boolean comoving) {
        for (int t = 0; t < NTYPES; t++) {
            if (comoving && softening[t] * time > maxPhys[t]) {
                table[t] = maxPhys[t] / time;
            } else {
                table[t] = softening[t];
            }
            force[t] = 2.8 * table[t];
        }
    }

    /**
     * {@code All.MinGasHsml}: {@code MinGasHsmlFractional * ForceSoftening[0]} (set_softenings), with the
     * force softening of the current table.
     */
    public double minGasHsml(Parameters params) {
        return params.getDouble(Param.MinGasHsmlFractional) * force[0];
    }

    /** Comoving softening length of the given particle type ({@code SofteningTable}). */
    public double table(int type) {
        return table[type];
    }

    /** Force softening of the given type, {@code 2.8 * table(type)} ({@code ForceSoftening}). */
    public double force(int type) {
        return force[type];
    }
}
