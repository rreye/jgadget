// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import es.udc.gac.jgadget.comm.ByteView;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class DomainMomentCodecTest {

    @Test
    void roundTripAndOffsets() {
        assertEquals(64, DomainMomentCodec.BYTES);
        byte[] b = new byte[DomainMomentCodec.BYTES + 4];
        double[] s = {1, 2, 3};
        double[] vs = {4, 5, 6};
        DomainMomentCodec.pack(b, 4, s, vs, 7.5, 42);
        assertEquals(1.0, ByteView.getDouble(b, 4));
        assertEquals(2.0, ByteView.getDouble(b, 4 + 8));
        assertEquals(3.0, ByteView.getDouble(b, 4 + 16));
        assertEquals(4.0, ByteView.getDouble(b, 4 + 24));
        assertEquals(5.0, ByteView.getDouble(b, 4 + 32));
        assertEquals(6.0, ByteView.getDouble(b, 4 + 40));
        assertEquals(7.5, ByteView.getDouble(b, 4 + 48));
        assertEquals(42, ByteView.getInt(b, 4 + 56));
        double[] s2 = new double[3];
        double[] vs2 = new double[3];
        double[] m = new double[1];
        int[] f = new int[1];
        DomainMomentCodec.unpack(b, 4, s2, vs2, m, f);
        assertArrayEquals(s, s2);
        assertArrayEquals(vs, vs2);
        assertEquals(7.5, m[0]);
        assertEquals(42, f[0]);
    }

    @Test
    void bitflagsNegativeAndLargeSurvive() {
        byte[] b = new byte[DomainMomentCodec.BYTES];
        double[] z = new double[3];
        double[] m = new double[1];
        int[] f = new int[1];
        for (int v : new int[] {-1, Integer.MIN_VALUE, Integer.MAX_VALUE, 0x80000001}) {
            DomainMomentCodec.pack(b, 0, z, z, 1.0, v);
            DomainMomentCodec.unpack(b, 0, z, z, m, f);
            assertEquals(v, f[0]);
        }
    }

    @Test
    void paddingIsZeroedOnReusedBuffer() {
        byte[] b = new byte[DomainMomentCodec.BYTES];
        Arrays.fill(b, (byte) 0xFF);
        double[] z = new double[3];
        DomainMomentCodec.pack(b, 0, z, z, 1.0, 1);
        for (int i = 60; i < 64; i++) {
            assertEquals(0, b[i], "byte " + i);
        }
    }
}
