// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c, as patched for jgadget to write GDUMP1), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import es.udc.gac.jgadget.particles.Particles;
import java.io.IOException;
import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Set;
import java.util.TreeSet;

/**
 * Writer of {@code GDUMP1} validation dumps ({@code docs/formats/gdump1.md}): the type, position,
 * velocity and tree acceleration of every particle in double precision, as stored in the
 * simulation (no prediction or unit conversion), plus the PM acceleration ({@link Particles#gravPM()}, zero until
 * a PM force is computed).
 */
public final class GDump {

    /** Number of double fields per particle. */
    public static final int N_FIELDS = 13;
    private static final String NAMES = "type posx posy posz velx vely velz accx accy accz pmx pmy pmz";
    private static final int RECORD_BYTES = 8 + 8 * N_FIELDS;
    private static final int BUFFER_RECORDS = 8192;

    private GDump() {
    }

    /**
     * Writes the dump of one task, {@code <prefix>.<task>}: every task writes its own local
     * particles, and the {@code pygadget} reader merges the files of all the tasks by ID. The
     * prefix is {@code <OutputDir>gdump_<step>}, the name the {@code pygadget} reader takes.
     *
     * @param task the rank that writes the file ({@code ThisTask}), its name suffix
     * @param step {@code All.NumCurrentTiStep}
     * @param time {@code All.Time}, printed with {@code %.17g}
     */
    public static void write(Path prefix, int task, int step, double time, Particles p, int numPart)
            throws IOException {
        if (task < 0) {
            throw new IllegalArgumentException("task must be >= 0, got " + task);
        }
        Path file = prefix.resolveSibling(prefix.getFileName() + "." + task);
        String header = "GDUMP1 " + step + " " + formatTime(time) + " " + N_FIELDS + " " + NAMES + "\n";
        ByteBuffer buf = ByteBuffer.allocate(BUFFER_RECORDS * RECORD_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING)) {
            buf.put(header.getBytes(StandardCharsets.US_ASCII)); // a short line: fits in the buffer
            buf.putLong(numPart);
            final double[] pos = p.pos();
            final double[] vel = p.vel();
            final double[] acc = p.gravAccel();
            final double[] pm = p.gravPM();
            final int[] id = p.id();
            final byte[] type = p.type();
            for (int i = 0; i < numPart; i++) {
                if (buf.remaining() < RECORD_BYTES) {
                    drain(ch, buf);
                }
                buf.putLong(Integer.toUnsignedLong(id[i]));
                buf.putDouble(type[i]);
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(pos[3 * i + k]);
                }
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(vel[3 * i + k]);
                }
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(acc[3 * i + k]);
                }
                for (int k = 0; k < 3; k++) {
                    buf.putDouble(pm[3 * i + k]);
                }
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

    /**
     * Parses the comma-separated list of steps to dump ({@code GADGET2_DUMP_STEPS} in the patched C,
     * {@code JGADGET_DUMP_STEPS} in Java). {@code null} or blank gives the empty set. Blanks
     * around the numbers are ignored and empty entries are skipped.
     *
     * @throws IllegalArgumentException if an entry is not an integer (C's {@code atoi} would read
     *     it as step 0)
     */
    public static Set<Integer> parseSteps(String value) {
        Set<Integer> steps = new TreeSet<>();
        if (value == null) {
            return steps;
        }
        for (String tok : value.split(",")) {
            String t = tok.trim();
            if (t.isEmpty()) {
                continue;
            }
            try {
                steps.add(Integer.parseInt(t));
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("invalid step '" + t + "' in the dump step list '" + value + "'");
            }
        }
        return steps;
    }

    /** Formats {@code x} like C's {@code printf("%.17g")}, from its exact binary value. */
    static String formatTime(double x) {
        if (x == 0) {
            return (1 / x < 0) ? "-0" : "0";
        }
        if (Double.isNaN(x) || Double.isInfinite(x)) {
            return Double.isNaN(x) ? "nan" : (x > 0 ? "inf" : "-inf");
        }
        final int precision = 17;
        BigDecimal r = new BigDecimal(x).round(new MathContext(precision, RoundingMode.HALF_EVEN));
        int exp = r.precision() - r.scale() - 1;
        if (exp < -4 || exp >= precision) {
            String digits = r.unscaledValue().abs().toString();
            String mant = digits.substring(0, 1)
                    + (digits.length() > 1 ? "." + digits.substring(1) : "");
            mant = stripZeros(mant);
            String e = Integer.toString(Math.abs(exp));
            return (x < 0 ? "-" : "") + mant + "e" + (exp < 0 ? "-" : "+") + (e.length() < 2 ? "0" + e : e);
        }
        return stripZeros(r.setScale(Math.max(0, precision - 1 - exp), RoundingMode.UNNECESSARY).toPlainString());
    }

    private static String stripZeros(String s) {
        if (s.indexOf('.') < 0) {
            return s;
        }
        s = s.replaceFirst("0+$", "");
        return s.endsWith(".") ? s.substring(0, s.length() - 1) : s;
    }
}
