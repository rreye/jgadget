// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (read_ic.c: read_file, io.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.EnumMap;
import java.util.Map;

/**
 * One Gadget snapshot / initial-conditions file in format 1 (plain Fortran-style records) or
 * format 2 (each block preceded by an 8-byte label record). Opening validates the whole file
 * structure (start and end marker of every record); data is read on demand.
 *
 * <p>Presence of blocks: POS, VEL and ID must be present when some type has particles; MASS must be
 * present when some type has {@code npart>0 && mass==0} and then holds only those types; U must be
 * present when there is gas. RHO and HSML are optional (initial conditions normally omit them).
 */
public final class SnapshotFile {

    private final Path path;
    private final ByteOrder order;
    private final GadgetHeader header;
    /** File offset of the first data byte of each block present, and its length in bytes. */
    private final Map<Block, long[]> blocks = new EnumMap<>(Block.class);

    private SnapshotFile(Path path, ByteOrder order, GadgetHeader header) {
        this.path = path;
        this.order = order;
        this.header = header;
    }

    /** Opens and validates a file; {@code format} is 1 or 2. */
    public static SnapshotFile open(Path path, int format) throws IOException {
        if (format != 1 && format != 2) {
            throw new GadgetFormatException("unsupported file format " + format + " (only 1 and 2)");
        }
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            int first = format == 1 ? GadgetHeader.SIZE : 8;
            ByteBuffer b = ByteBuffer.allocate(4);
            if (!readFully(ch, b, 0)) {
                throw new GadgetFormatException(path + ": file too short for a first marker");
            }
            ByteOrder order;
            if (b.order(ByteOrder.LITTLE_ENDIAN).getInt(0) == first) {
                order = ByteOrder.LITTLE_ENDIAN;
            } else if (b.order(ByteOrder.BIG_ENDIAN).getInt(0) == first) {
                order = ByteOrder.BIG_ENDIAN;
            } else {
                throw new GadgetFormatException(path + ": incorrect header format: first marker is neither "
                        + first + " nor its byte-swapped value (is ICFormat " + format + " right?)");
            }
            long pos = 0;
            if (format == 2) {
                pos = 16; // "HEAD" label record: marker, label, next-block size, marker
            }
            long[] rec = record(ch, order, pos, size, "HEADER", path);
            if (rec[1] != GadgetHeader.SIZE) {
                throw new GadgetFormatException(path + ": incorrect header format: record size " + rec[1]);
            }
            ByteBuffer hb = ByteBuffer.allocate(GadgetHeader.SIZE).order(order);
            readFully(ch, hb, rec[0]);
            SnapshotFile f = new SnapshotFile(path, order, GadgetHeader.read(hb));
            long end = rec[0] + rec[1] + 4;
            if (format == 1) {
                f.indexFormat1(ch, end, size);
            } else {
                f.indexFormat2(ch, end, size);
            }
            f.checkRequired();
            return f;
        }
    }

    private void indexFormat1(FileChannel ch, long pos, long size) throws IOException {
        for (Block blk : Block.values()) {
            long n = blk.count(header);
            boolean optional = blk == Block.RHO || blk == Block.HSML;
            if (n == 0 || (optional && pos >= size)) {
                continue;
            }
            long[] rec = record(ch, order, pos, size, blk.name(), path);
            expectSize(blk, rec[1], n);
            blocks.put(blk, new long[] {rec[0], rec[1]});
            pos = rec[0] + rec[1] + 4;
        }
    }

    private void indexFormat2(FileChannel ch, long pos, long size) throws IOException {
        while (pos < size) {
            ByteBuffer lb = ByteBuffer.allocate(16).order(order);
            if (size - pos < 16 || !readFully(ch, lb, pos)) {
                throw new GadgetFormatException(path + ": truncated block label record at offset " + pos);
            }
            String label = new String(lb.array(), 4, 4, java.nio.charset.StandardCharsets.US_ASCII);
            int m1 = lb.getInt(0);
            int next = lb.getInt(8);
            int m2 = lb.getInt(12);
            String name = label.trim();
            if (m1 != 8 || m2 != 8) {
                throw new GadgetFormatException(
                        path + ": bad label record markers (" + m1 + ", " + m2 + ") before block " + name);
            }
            long[] rec = record(ch, order, pos + 16, size, name, path);
            if (next - 8 != rec[1]) {
                throw new GadgetFormatException(path + ": block " + name + ": label says " + next
                        + " bytes but the record holds " + rec[1] + " + 8");
            }
            Block blk = byLabel(label);
            if (blk != null && !blocks.containsKey(blk)) {
                expectSize(blk, rec[1], blk.count(header));
                blocks.put(blk, new long[] {rec[0], rec[1]});
            }
            pos = rec[0] + rec[1] + 4;
        }
    }

    private void checkRequired() throws GadgetFormatException {
        for (Block blk : Block.values()) {
            boolean optional = blk == Block.RHO || blk == Block.HSML;
            if (!optional && blk.count(header) > 0 && !blocks.containsKey(blk)) {
                throw new GadgetFormatException(path + ": required block " + blk.name() + " is missing");
            }
        }
    }

    private void expectSize(Block blk, long bytes, long n) throws GadgetFormatException {
        if (bytes != n * blk.bytesPerParticle()) {
            throw new GadgetFormatException(path + ": block " + blk.name() + " has " + bytes
                    + " bytes, expected " + n * blk.bytesPerParticle() + " for " + n + " particles");
        }
    }

    private static Block byLabel(String label) {
        for (Block b : Block.values()) {
            if (b.label().equals(label)) {
                return b;
            }
        }
        return null;
    }

    /**
     * Validates the record starting at {@code pos} (start marker, payload, end marker).
     *
     * @return {payload offset, payload length}
     */
    private static long[] record(FileChannel ch, ByteOrder order, long pos, long size, String name, Path path)
            throws IOException {
        ByteBuffer m = ByteBuffer.allocate(4).order(order);
        if (size - pos < 8 || !readFully(ch, m, pos)) {
            throw new GadgetFormatException(path + ": block " + name + ": file truncated at offset " + pos);
        }
        int len = m.getInt(0);
        if (len < 0 || pos + 8L + len > size) {
            throw new GadgetFormatException(path + ": block " + name + ": record of " + len
                    + " bytes at offset " + pos + " exceeds the file size (truncated or corrupt)");
        }
        m.clear();
        readFully(ch, m, pos + 4L + len);
        int end = m.getInt(0);
        if (end != len) {
            throw new GadgetFormatException(path + ": block " + name + ": start marker " + len
                    + " does not match end marker " + end);
        }
        return new long[] {pos + 4, len};
    }

    private static boolean readFully(FileChannel ch, ByteBuffer b, long pos) throws IOException {
        long p = pos;
        while (b.hasRemaining()) {
            int r = ch.read(b, p);
            if (r < 0) {
                return false;
            }
            p += r;
        }
        b.flip();
        return true;
    }

    public GadgetHeader header() {
        return header;
    }

    public ByteOrder order() {
        return order;
    }

    /** Whether the block is stored in the file. */
    public boolean has(Block b) {
        return blocks.containsKey(b);
    }

    /**
     * Reads a float block (all values, in file order: types ascending, particle-major, components
     * interleaved). For MASS only the types without a header mass are included.
     */
    public float[] readFloats(Block b) throws IOException {
        if (b == Block.ID) {
            throw new IllegalArgumentException("ID is an integer block: use readIds()");
        }
        long[] loc = locate(b);
        float[] out = new float[(int) (loc[1] / 4)];
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(order);
            for (int done = 0; done < out.length;) {
                int n = Math.min(out.length - done, buf.capacity() / 4);
                buf.clear().limit(4 * n);
                if (!readFully(ch, buf, loc[0] + 4L * done)) {
                    throw new GadgetFormatException(path + ": block " + b.name() + " ended early");
                }
                buf.asFloatBuffer().get(out, done, n);
                done += n;
            }
        }
        return out;
    }

    /** Reads the ID block (32-bit integers). */
    public int[] readIds() throws IOException {
        long[] loc = locate(Block.ID);
        int[] out = new int[(int) (loc[1] / 4)];
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(order);
            for (int done = 0; done < out.length;) {
                int n = Math.min(out.length - done, buf.capacity() / 4);
                buf.clear().limit(4 * n);
                if (!readFully(ch, buf, loc[0] + 4L * done)) {
                    throw new GadgetFormatException(path + ": block ID ended early");
                }
                buf.asIntBuffer().get(out, done, n);
                done += n;
            }
        }
        return out;
    }

    private long[] locate(Block b) throws GadgetFormatException {
        long[] loc = blocks.get(b);
        if (loc == null) {
            throw new GadgetFormatException(path + ": block " + b.name() + " is not present");
        }
        return loc;
    }
}
