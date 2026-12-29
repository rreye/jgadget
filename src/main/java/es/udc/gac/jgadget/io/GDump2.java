// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c, as patched for jgadget to write GDUMP2), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import es.udc.gac.jgadget.particles.Particles;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Writer of {@code GDUMP2} validation dumps ({@code docs/formats/gdump2.md}): the SPH state of the local gas
 * particles in double precision, as stored in the simulation. A patched Gadget-2, used in the development of jgadget,
 * wrote the same format.
 */
public final class GDump2 {

    /** Number of double fields per gas particle (the header's 19 counts the ID too). */
    public static final int N_FIELDS = 18;
    private static final String NAMES = "id density hsml entropy dtentropy pressure hax hay haz divvel curlvel dhsml"
            + " numngb maxsigvel vpx vpy vpz left right";
    private static final int RECORD_BYTES = 8 + 8 * N_FIELDS;
    private static final int BUFFER_RECORDS = 4096;

    private GDump2() {
    }

    /**
     * Writes the dump of one task, {@code <dir>/<name>.<task>}: an ASCII header line
     * {@code GDUMP2 <step> <time %.17g> 19 <names>}, a little-endian {@code long} count (the local gas count), then
     * per local gas particle, in local order, its ID as an unsigned {@code long} and the 18 doubles {@code Density,
     * Hsml, Entropy, DtEntropy, Pressure, HydroAccel[3], DivVel, CurlVel, DhsmlDensityFactor, NumNgb, MaxSignalVel,
     * VelPred[3], Left, Right}.
     *
     * @param name {@code gdump2_init} (C writes it at the end of {@code init()}, step -1) or {@code gdump2_<step>}
     * @param task the rank that writes the file ({@code ThisTask}), its name suffix
     * @param step {@code All.NumCurrentTiStep}, or -1 for the start-up dump
     * @param time {@code All.Time}, printed with {@code %.17g}
     */
    public static void write(Path dir, String name, int task, int step, double time, Particles p)
            throws IOException {
        if (task < 0) {
            throw new IllegalArgumentException("task must be >= 0, got " + task);
        }
        Path file = dir.resolve(name + "." + task);
        String header = "GDUMP2 " + step + " " + GDump.formatTime(time) + " 19 " + NAMES + "\n";
        ByteBuffer buf = ByteBuffer.allocate(BUFFER_RECORDS * RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        final int nGas = p.gasCount();
        final int[] id = p.id();
        final double[] hydroAccel = p.hydroAccel();
        final double[] velPred = p.velPred();
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING)) {
            buf.put(header.getBytes(StandardCharsets.US_ASCII)); // a short line: fits in the buffer
            buf.putLong(nGas);
            for (int i = 0; i < nGas; i++) {
                if (buf.remaining() < RECORD_BYTES) {
                    drain(ch, buf);
                }
                buf.putLong(Integer.toUnsignedLong(id[i]));
                buf.putDouble(p.density()[i]);
                buf.putDouble(p.hsml()[i]);
                buf.putDouble(p.entropy()[i]);
                buf.putDouble(p.dtEntropy()[i]);
                buf.putDouble(p.pressure()[i]);
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(hydroAccel[3 * i + k]);
                }
                buf.putDouble(p.divVel()[i]);
                buf.putDouble(p.curlVel()[i]);
                buf.putDouble(p.dhsmlDensityFactor()[i]);
                buf.putDouble(p.numNgb()[i]);
                buf.putDouble(p.maxSignalVel()[i]);
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(velPred[3 * i + k]);
                }
                buf.putDouble(p.left()[i]);
                buf.putDouble(p.right()[i]);
            }
            drain(ch, buf);
        }
    }

    private static void drain(FileChannel ch, ByteBuffer buf) throws IOException {
        buf.flip();
        while (buf.hasRemaining()) {
            ch.write(buf);
        }
        buf.clear();
    }
}
