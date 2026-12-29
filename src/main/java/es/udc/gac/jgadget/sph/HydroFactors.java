// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (hydra.c: hydro_force), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;

import es.udc.gac.jgadget.cosmology.Cosmology;

/**
 * The comoving factors of the SPH force (hydra.c:78-97) at one time: {@code hubble_a2}, {@code fac_mu} and
 * {@code fac_vsic_fix}, all 1 without comoving integration. {@code fac_egy}, {@code a3inv} and {@code atime}
 * are computed by C but unused in hydra.c, so they are left out.
 *
 * @param comoving whether {@code vdotr2 = vdotr + hubble_a2 * r2} ({@code ComovingIntegrationOn})
 */
public record HydroFactors(double hubbleA2, double facMu, double facVsicFix, boolean comoving) {

    /**
     * The factors at {@code time} (the scale factor when comoving).
     *
     * @param cosmology the background; may be null when {@code comoving} is false
     */
    public static HydroFactors at(double time, boolean comoving, Cosmology cosmology) {
        if (!comoving) {
            return new HydroFactors(1.0, 1.0, 1.0, false);
        }
        final double hubbleA = cosmology.hubbleA(time);
        final double hubbleA2 = time * time * hubbleA;
        final double facMu = Math.pow(time, 3 * (GAMMA - 1) / 2) / time;
        final double facVsicFix = hubbleA * Math.pow(time, 3 * GAMMA_MINUS1);
        return new HydroFactors(hubbleA2, facMu, facVsicFix, true);
    }
}
