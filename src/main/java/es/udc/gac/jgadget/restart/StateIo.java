// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (restart.c: byten), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.restart;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * The first {@code n} elements of an array to and from a restart file, in blocks. Big endian, as {@link DataOutput}.
 * Doubles keep their bits exactly, those of a NaN included ({@link DataOutput#writeDouble} does not promise that).
 */
public final class StateIo {

    private static final int BLOCK_BYTES = 1 << 16;

    private StateIo() {
    }

    public static void writeDoubles(DataOutput out, double[] a, int n) throws IOException {
        ByteBuffer block = block(n, Double.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Double.BYTES);
            block.asDoubleBuffer().put(a, at, k);
            out.write(block.array(), 0, k * Double.BYTES);
            at += k;
        }
    }

    public static void readDoubles(DataInput in, double[] a, int n) throws IOException {
        ByteBuffer block = block(n, Double.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Double.BYTES);
            in.readFully(block.array(), 0, k * Double.BYTES);
            block.asDoubleBuffer().get(a, at, k);
            at += k;
        }
    }

    public static void writeInts(DataOutput out, int[] a, int n) throws IOException {
        ByteBuffer block = block(n, Integer.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Integer.BYTES);
            block.asIntBuffer().put(a, at, k);
            out.write(block.array(), 0, k * Integer.BYTES);
            at += k;
        }
    }

    public static void readInts(DataInput in, int[] a, int n) throws IOException {
        ByteBuffer block = block(n, Integer.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Integer.BYTES);
            in.readFully(block.array(), 0, k * Integer.BYTES);
            block.asIntBuffer().get(a, at, k);
            at += k;
        }
    }

    public static void writeLongs(DataOutput out, long[] a, int n) throws IOException {
        ByteBuffer block = block(n, Long.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Long.BYTES);
            block.asLongBuffer().put(a, at, k);
            out.write(block.array(), 0, k * Long.BYTES);
            at += k;
        }
    }

    public static void readLongs(DataInput in, long[] a, int n) throws IOException {
        ByteBuffer block = block(n, Long.BYTES);
        for (int at = 0; at < n;) {
            int k = Math.min(n - at, block.capacity() / Long.BYTES);
            in.readFully(block.array(), 0, k * Long.BYTES);
            block.asLongBuffer().get(a, at, k);
            at += k;
        }
    }

    private static ByteBuffer block(int n, int elementBytes) {
        return ByteBuffer.allocate((int) Math.min(BLOCK_BYTES, (long) n * elementBytes));
    }
}
