// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.units;

/** Physical and numerical constants of Gadget-2, in cgs units where applicable. */
public final class PhysicalConstants {

    private PhysicalConstants() {
    }

    /** Gravitational constant (cgs). */
    public static final double GRAVITY = 6.672e-8;
    /** Hubble constant in h/sec. */
    public static final double HUBBLE = 3.2407789e-18;
    public static final double BOLTZMANN = 1.3806e-16;
    public static final double PROTONMASS = 1.6726e-24;
    public static final double SOLAR_MASS = 1.989e33;
    public static final double SEC_PER_MEGAYEAR = 3.155e13;
    /** Mass fraction of hydrogen. */
    public static final double HYDROGEN_MASSFRAC = 0.76;
    /** Adiabatic index of the simulated gas. */
    public static final double GAMMA = 5.0 / 3;
    public static final double GAMMA_MINUS1 = GAMMA - 1;
    /** The simulated timespan is mapped onto the integer interval [0, TIMEBASE]. */
    public static final int TIMEBASE = 1 << 28;
    /** Length of the lookup tables of drift and kick factors. */
    public static final int DRIFT_TABLE_LENGTH = 1000;
    /** Maximum number of entries in the list of snapshot output times. */
    public static final int MAXLEN_OUTPUTLIST = 500;
}
