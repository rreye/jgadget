// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class ByteViewTest {

    @Test
    void roundTripsAllTypes() {
        byte[] b = new byte[40];
        double[] ds = {0.0, -0.0, 1.5e300, Double.longBitsToDouble(0x7ff8000000001234L), Double.NEGATIVE_INFINITY};
        for (double d : ds) {
            ByteView.putDouble(b, 3, d);
            assertEquals(Double.doubleToRawLongBits(d), Double.doubleToRawLongBits(ByteView.getDouble(b, 3)));
        }
        for (int v : new int[] {0, -1, Integer.MIN_VALUE, Integer.MAX_VALUE, 0x01020304}) {
            ByteView.putInt(b, 5, v);
            assertEquals(v, ByteView.getInt(b, 5));
        }
        for (long v : new long[] {0, -1, Long.MIN_VALUE, Long.MAX_VALUE, 0x0102030405060708L}) {
            ByteView.putLong(b, 7, v);
            assertEquals(v, ByteView.getLong(b, 7));
        }
    }

    @Test
    void isLittleEndian() {
        byte[] b = new byte[4];
        ByteView.putInt(b, 0, 0x01020304);
        assertEquals(4, b[0]);
        assertEquals(1, b[3]);
    }
}
