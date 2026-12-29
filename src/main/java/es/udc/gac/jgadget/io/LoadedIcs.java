// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import es.udc.gac.jgadget.particles.Particles;

/**
 * Result of {@link IcLoader#load}.
 *
 * @param header     header of the first file (with {@code npartTotal} fixed up when {@code numFiles<=1})
 * @param particles  the particles, gas first
 * @param massTable  the header mass table (0 means masses came from the MASS block)
 * @param totNumPart total number of particles over all files
 * @param totNumGas  total number of gas particles over all files
 * @param fromSnapshot whether the files were read as a snapshot to start from (RestartFlag 2), so that the gas
 *                   has its density and smoothing length; {@code false} for initial conditions (RestartFlag 0)
 */
public record LoadedIcs(GadgetHeader header, Particles particles, double[] massTable, long totNumPart,
        long totNumGas, boolean fromSnapshot) {

    /** Initial conditions ({@code fromSnapshot} is {@code false}). */
    public LoadedIcs(GadgetHeader header, Particles particles, double[] massTable, long totNumPart,
            long totNumGas) {
        this(header, particles, massTable, totNumPart, totNumGas, false);
    }
}
