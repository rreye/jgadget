// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (begrun.c, set_units), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.units;

import static es.udc.gac.jgadget.units.PhysicalConstants.BOLTZMANN;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static es.udc.gac.jgadget.units.PhysicalConstants.GRAVITY;
import static es.udc.gac.jgadget.units.PhysicalConstants.HUBBLE;
import static es.udc.gac.jgadget.units.PhysicalConstants.HYDROGEN_MASSFRAC;
import static es.udc.gac.jgadget.units.PhysicalConstants.PROTONMASS;
import static es.udc.gac.jgadget.units.PhysicalConstants.SEC_PER_MEGAYEAR;

import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;

/** The internal unit system derived from the parameter file ({@code set_units}). */
public record Units(
        double unitLengthInCm,
        double unitMassInG,
        double unitVelocityInCmPerS,
        double unitTimeInS,
        double unitTimeInMegayears,
        double g,
        double unitDensityInCgs,
        double unitPressureInCgs,
        double unitCoolingRateInCgs,
        double unitEnergyInCgs,
        double hubble,
        double minEgySpec) {

    public static Units from(Parameters p) {
        double length = p.getDouble(Param.UnitLength_in_cm);
        double mass = p.getDouble(Param.UnitMass_in_g);
        double velocity = p.getDouble(Param.UnitVelocity_in_cm_per_s);

        double time = length / velocity;
        double megayears = time / SEC_PER_MEGAYEAR;

        double gInternal = p.getDouble(Param.GravityConstantInternal);
        double g = gInternal == 0
                ? GRAVITY / Math.pow(length, 3) * mass * Math.pow(time, 2)
                : gInternal;

        double density = mass / Math.pow(length, 3);
        double pressure = mass / length / Math.pow(time, 2);
        double coolingRate = pressure / time;
        double energy = mass * Math.pow(length, 2) / Math.pow(time, 2);

        double hubble = HUBBLE * time;

        // note: neutral gas is assumed here, as in Gadget-2
        double meanweight = 4.0 / (1 + 3 * HYDROGEN_MASSFRAC);
        double minEgy = 1 / meanweight * (1.0 / GAMMA_MINUS1) * (BOLTZMANN / PROTONMASS)
                * p.getDouble(Param.MinGasTemp);
        minEgy *= mass / energy;

        return new Units(length, mass, velocity, time, megayears, g, density, pressure,
                coolingRate, energy, hubble, minEgy);
    }
}
