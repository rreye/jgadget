// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (io.c: savepositions, write_file, fill_write_buffer), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import es.udc.gac.jgadget.particles.Particles;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Locale;

/**
 * Writes Gadget snapshot files in format 1 or 2 (always little-endian, float32 blocks).
 * {@link #writeFile} writes one file from a complete header (the collective
 * {@link SnapshotOutput#write(es.udc.gac.jgadget.comm.Communicator, es.udc.gac.jgadget.config.Parameters,
 * Particles, IcInfo, int, int, double, es.udc.gac.jgadget.cosmology.DriftKickTables,
 * es.udc.gac.jgadget.cosmology.Timeline)} uses it on each writer task); {@link #write} is the serial writer.
 *
 * <p>Differences from io.c in the serial {@link #write}: the particles, taken in type order (gas first, then types 1..5, each in
 * particle order), are cut into {@code F} contiguous ranges of {@code N/F} particles (the first
 * {@code N%F} files one more), mirroring io.c where a file holds the contiguous data of a group of
 * tasks. Reading the files back in order therefore reproduces the sequence. The caller's header is never modified (a copy gets
 * {@code npart}, {@code npartTotal} and {@code numFiles}); HDF5 (format 3) is not supported.
 * As in C, floating-point blocks are float32 whatever the compute precision.
 */
public final class SnapshotWriter {

    private static final int CHUNK_BYTES = 1 << 20;

    private SnapshotWriter() {
    }

    /**
     * As {@link #write(String, String, int, int, int, GadgetHeader, Particles)} with the files in the directory
     * {@code outputDir} ({@code <outputDir>/<fileBase>_%03d}).
     */
    public static void write(Path outputDir, String fileBase, int number, int numFiles, int format,
            GadgetHeader header, Particles p) throws IOException {
        String dir = outputDir.toString();
        write(dir.isEmpty() || dir.endsWith("/") ? dir : dir + "/", fileBase, number, numFiles, format, header, p);
    }

    /**
     * Writes snapshot number {@code number} as {@code <outputDir><fileBase>_%03d} (string concatenation, as
     * C's {@code OutputDir}), with {@code .%d} appended when {@code numFiles>1}. {@code header} is written as
     * given, except for the fields the writer owns: {@code npart}, {@code npartTotal} (with its high word) and
     * {@code numFiles}. The caller sets {@code boxSize} (copied from the BoxSize parameter in io.c).
     */
    public static void write(String outputDir, String fileBase, int number, int numFiles, int format,
            GadgetHeader header, Particles p) throws IOException {
        if (numFiles < 1) {
            throw new IllegalArgumentException("numFiles must be >= 1, got " + numFiles);
        }
        checkFormat(format);
        int[][] byType = indicesByType(p);
        long[] total = new long[6];
        for (int t = 0; t < 6; t++) {
            total[t] = byType[t].length;
        }
        long all = 0;
        for (long n : total) {
            all += n;
        }
        long done = 0; // particles of the type-ordered sequence already assigned to earlier files
        for (int f = 0; f < numFiles; f++) {
            long count = all / numFiles + (f < all % numFiles ? 1 : 0);
            int[][] part = new int[6][];
            GadgetHeader h = copy(header);
            long typeStart = 0; // position of the first particle of type t in the sequence
            for (int t = 0; t < 6; t++) {
                int n = byType[t].length;
                int from = (int) Math.max(0, Math.min(n, done - typeStart));
                int to = (int) Math.max(0, Math.min(n, done + count - typeStart));
                part[t] = java.util.Arrays.copyOfRange(byType[t], from, to);
                h.npart[t] = to - from;
                h.npartTotal[t] = total[t];
                typeStart += n;
            }
            done += count;
            h.numFiles = numFiles;
            writeFile(fileName(outputDir, fileBase, number, numFiles, f), format, h, part, p);
        }
    }

    /**
     * Writes one snapshot file with the header exactly as given (it must already hold {@code npart},
     * {@code npartTotal} and {@code numFiles}) and the particles of {@code p} in file order: all of type 0,
     * then type 1, ..., each type in the order the particles appear in {@code p}. This is what the writer
     * task of {@code write_file} does for its group once it has the group's data.
     *
     * @throws IllegalArgumentException if {@code format} is not 1 or 2, or if {@code h.npart} differs from
     *                                  the per-type counts of {@code p} (nothing is written then)
     */
    public static void writeFile(Path file, int format, GadgetHeader h, Particles p) throws IOException {
        checkFormat(format);
        int[][] byType = indicesByType(p);
        for (int t = 0; t < 6; t++) {
            if (h.npart[t] != byType[t].length) {
                throw new IllegalArgumentException("header npart[" + t + "]=" + h.npart[t] + " but the particles hold "
                        + byType[t].length + " of type " + t);
            }
        }
        writeFile(file, format, h, byType, p);
    }

    /** Rejects snapshot formats other than 1 and 2 (shared by the serial and the collective writers). */
    static void checkFormat(int format) {
        if (format != 1 && format != 2) {
            throw new IllegalArgumentException("unsupported snapshot format " + format + " (only 1 and 2)");
        }
    }

    /**
     * The path of file {@code fileNr} of snapshot {@code number}: {@code <outputDir><fileBase>_%03d}, with
     * {@code .<fileNr>} appended when {@code numFiles>1} (io.c:99-101, {@code sprintf("%s%s_%03d", ...)}: the
     * output directory is a string prefix, which Gadget-2 ends with '/' when reading the parameters). The single
     * place that decides snapshot file names.
     */
    static Path fileName(String outputDir, String fileBase, int number, int numFiles, int fileNr) {
        String base = String.format(Locale.ROOT, "%s%s_%03d", outputDir, fileBase, number);
        return Path.of(numFiles > 1 ? base + "." + fileNr : base);
    }

    /** Particle indices of each type, in particle order. */
    static int[][] indicesByType(Particles p) {
        int[] n = new int[6];
        for (int i = 0; i < p.count(); i++) {
            n[p.type()[i]]++;
        }
        int[][] idx = new int[6][];
        for (int t = 0; t < 6; t++) {
            idx[t] = new int[n[t]];
            n[t] = 0;
        }
        for (int i = 0; i < p.count(); i++) {
            int t = p.type()[i];
            idx[t][n[t]++] = i;
        }
        return idx;
    }

    private static GadgetHeader copy(GadgetHeader h) {
        ByteBuffer b = ByteBuffer.allocate(GadgetHeader.SIZE);
        h.write(b);
        b.flip();
        return GadgetHeader.read(b);
    }

    private static void writeFile(Path file, int format, GadgetHeader h, int[][] part, Particles p)
            throws IOException {
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING)) {
            ByteBuffer hb = ByteBuffer.allocate(GadgetHeader.SIZE).order(ByteOrder.LITTLE_ENDIAN);
            h.write(hb);
            hb.flip();
            if (format == 2) {
                labelRecord(ch, "HEAD", GadgetHeader.SIZE);
            }
            record(ch, hb);
            for (Block blk : Block.values()) {
                long n = blk.count(h);
                if (n == 0) {
                    continue;
                }
                if (format == 2) {
                    labelRecord(ch, blk.label(), n * blk.bytesPerParticle());
                }
                writeBlock(ch, blk, h, part, p, n);
            }
        }
    }

    /** Format-2 label record: [8]["LABEL"][next block size + 8][8]. */
    private static void labelRecord(FileChannel ch, String label, long payloadBytes) throws IOException {
        ByteBuffer b = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(8).put(label.getBytes(StandardCharsets.US_ASCII)).putInt((int) payloadBytes + 8).putInt(8);
        b.flip();
        write(ch, b);
    }

    /** A complete record around a ready payload: [size][payload][size]. */
    private static void record(FileChannel ch, ByteBuffer payload) throws IOException {
        ByteBuffer m = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(payload.remaining());
        m.flip();
        write(ch, m);
        write(ch, payload);
        m.rewind();
        write(ch, m);
    }

    private static void writeBlock(FileChannel ch, Block blk, GadgetHeader h, int[][] part, Particles p,
            long n) throws IOException {
        ByteBuffer m = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt((int) (n * blk.bytesPerParticle()));
        m.flip();
        write(ch, m);
        ByteBuffer buf = ByteBuffer.allocate(CHUNK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int t = 0; t < 6; t++) {
            if (!blk.carries(h, t)) {
                continue;
            }
            for (int i : part[t]) {
                if (buf.remaining() < blk.bytesPerParticle()) {
                    flush(ch, buf);
                }
                put(buf, blk, p, i);
            }
        }
        flush(ch, buf);
        m.rewind();
        write(ch, m);
    }

    /** fill_write_buffer: one particle's values for the block, as float32 (ids as int32). */
    private static void put(ByteBuffer buf, Block blk, Particles p, int i) {
        switch (blk) {
            case POS -> putVec(buf, p.pos(), i);
            case VEL -> putVec(buf, p.vel(), i);
            case ID -> buf.putInt(p.id()[i]);
            case MASS -> buf.putFloat((float) p.mass()[i]);
            case U -> buf.putFloat((float) p.entropy()[i]);
            case RHO -> buf.putFloat((float) p.density()[i]);
            case HSML -> buf.putFloat((float) p.hsml()[i]);
        }
    }

    private static void putVec(ByteBuffer buf, double[] a, int i) {
        for (int c = 0; c < 3; c++) {
            buf.putFloat((float) a[3 * i + c]);
        }
    }

    private static void flush(FileChannel ch, ByteBuffer buf) throws IOException {
        buf.flip();
        write(ch, buf);
        buf.clear();
    }

    private static void write(FileChannel ch, ByteBuffer b) throws IOException {
        while (b.hasRemaining()) {
            ch.write(b);
        }
    }
}
