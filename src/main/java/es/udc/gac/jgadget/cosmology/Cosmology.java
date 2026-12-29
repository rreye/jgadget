// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (driftfac.c, hubble_a), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.cosmology;

/** Background cosmology: density parameters and the Hubble constant in internal units. */
public record Cosmology(double omega0, double omegaLambda, double hubble) {

    /** The Hubble function H(a). */
    public double hubbleA(double a) {
        double h = omega0 / (a * a * a) + (1 - omega0 - omegaLambda) / (a * a) + omegaLambda;
        return hubble * Math.sqrt(h);
    }
}
