// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h, struct io_header), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import java.nio.ByteBuffer;

/**
 * The 256-byte header of a Gadget snapshot file ({@code struct io_header}). Mutable data holder.
 *
 * <p>{@link #npartTotal} already combines the on-disk {@code npartTotal} (unsigned 32 bit) with
 * {@code npartTotalHighWord}: {@code total = low + (high << 32)}.
 */
public final class GadgetHeader {

    /** Size of the header in bytes. */
    public static final int SIZE = 256;

    public int[] npart = new int[6];
    public double[] mass = new double[6];
    public double time;
    public double redshift;
    public int flagSfr;
    public int flagFeedback;
    public long[] npartTotal = new long[6];
    public int flagCooling;
    public int numFiles;
    public double boxSize;
    public double omega0;
    public double omegaLambda;
    public double hubbleParam;
    public int flagStellarAge;
    public int flagMetals;
    public int flagEntropyInsteadU;

    /** Reads a header at the buffer's position, using the buffer's byte order; advances by {@link #SIZE}. */
    public static GadgetHeader read(ByteBuffer b) {
        int start = b.position();
        GadgetHeader h = new GadgetHeader();
        for (int i = 0; i < 6; i++) {
            h.npart[i] = b.getInt();
        }
        for (int i = 0; i < 6; i++) {
            h.mass[i] = b.getDouble();
        }
        h.time = b.getDouble();
        h.redshift = b.getDouble();
        h.flagSfr = b.getInt();
        h.flagFeedback = b.getInt();
        long[] low = new long[6];
        for (int i = 0; i < 6; i++) {
            low[i] = b.getInt() & 0xFFFFFFFFL;
        }
        h.flagCooling = b.getInt();
        h.numFiles = b.getInt();
        h.boxSize = b.getDouble();
        h.omega0 = b.getDouble();
        h.omegaLambda = b.getDouble();
        h.hubbleParam = b.getDouble();
        h.flagStellarAge = b.getInt();
        h.flagMetals = b.getInt();
        for (int i = 0; i < 6; i++) {
            h.npartTotal[i] = low[i] + ((long) b.getInt() << 32);
        }
        h.flagEntropyInsteadU = b.getInt();
        b.position(start + SIZE); // skip the 60 bytes of padding
        return h;
    }

    /** Writes the header at the buffer's position, using its byte order; the padding is zero. */
    public void write(ByteBuffer b) {
        int start = b.position();
        for (int i = 0; i < 6; i++) {
            b.putInt(npart[i]);
        }
        for (int i = 0; i < 6; i++) {
            b.putDouble(mass[i]);
        }
        b.putDouble(time);
        b.putDouble(redshift);
        b.putInt(flagSfr);
        b.putInt(flagFeedback);
        for (int i = 0; i < 6; i++) {
            b.putInt((int) npartTotal[i]);
        }
        b.putInt(flagCooling);
        b.putInt(numFiles);
        b.putDouble(boxSize);
        b.putDouble(omega0);
        b.putDouble(omegaLambda);
        b.putDouble(hubbleParam);
        b.putInt(flagStellarAge);
        b.putInt(flagMetals);
        for (int i = 0; i < 6; i++) {
            b.putInt((int) (npartTotal[i] >>> 32));
        }
        b.putInt(flagEntropyInsteadU);
        while (b.position() < start + SIZE) {
            b.put((byte) 0);
        }
    }
}
