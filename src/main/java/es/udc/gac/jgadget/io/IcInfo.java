// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * What a run keeps of its initial conditions once the particles are loaded: all that the outputs need from them. A
 * run resumed from restart files has these values without reading any initial conditions.
 *
 * @param massTable           {@code All.MassTable} (6 entries; 0 means the masses are in the MASS block); not copied
 * @param flagEntropyInsteadU {@code header.flag_entropy_instead_u}, written to the snapshot headers. C's
 *                            {@code restart.c} does not save it, so it is 0 in a resumed run
 * @param totNumPart          {@code All.TotNumPart}, the number of particles over all ranks
 * @param totNumGas           {@code All.TotN_gas}, the number of gas particles over all ranks
 */
public record IcInfo(double[] massTable, int flagEntropyInsteadU, long totNumPart, long totNumGas) {

    /** The values of freshly loaded initial conditions. */
    public static IcInfo of(LoadedIcs ics) {
        return new IcInfo(ics.massTable(), ics.header().flagEntropyInsteadU, ics.totNumPart(), ics.totNumGas());
    }

    /** Writes everything but {@code flagEntropyInsteadU}. */
    public void writeState(DataOutput out) throws IOException {
        StateIo.writeDoubles(out, massTable, 6);
        out.writeLong(totNumPart);
        out.writeLong(totNumGas);
    }

    /**
     * Reads what {@link #writeState} wrote; {@code flagEntropyInsteadU} is 0, as in C.
     *
     * @throws IOException also if the totals are impossible
     */
    public static IcInfo readState(DataInput in) throws IOException {
        double[] massTable = new double[6];
        StateIo.readDoubles(in, massTable, 6);
        long totNumPart = in.readLong();
        long totNumGas = in.readLong();
        if (totNumPart < 1 || totNumGas < 0 || totNumGas > totNumPart) {
            throw new IOException("damaged totals: " + totNumPart + " particles, " + totNumGas + " of them gas");
        }
        return new IcInfo(massTable, 0, totNumPart, totNumGas);
    }
}
