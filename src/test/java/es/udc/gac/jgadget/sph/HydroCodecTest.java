// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: hydrodata_in, hydrodata_out), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;

import es.udc.gac.jgadget.comm.ByteView;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class HydroCodecTest {

    private static final byte SENTINEL = 0x5A;

    @Test
    void roundTripAndOffsets() {
        assertEquals(112, HydroCodec.REQUEST_BYTES);
        assertEquals(40, HydroCodec.RESULT_BYTES);

        int off = 8;
        byte[] b = new byte[off + HydroCodec.REQUEST_BYTES + 8];
        Arrays.fill(b, SENTINEL);
        HydroCodec.packRequest(new double[] {1.5, -2.5, 3.5}, new double[] {4.5, 5.5, -6.5}, 0.75, 2.25, 3.125,
                -4.0625, 0.375, 1.0625, 12, 42, b, off);
        assertEquals(1.5, ByteView.getDouble(b, off));
        assertEquals(-2.5, ByteView.getDouble(b, off + 8));
        assertEquals(3.5, ByteView.getDouble(b, off + 16));
        assertEquals(4.5, ByteView.getDouble(b, off + 24));
        assertEquals(5.5, ByteView.getDouble(b, off + 32));
        assertEquals(-6.5, ByteView.getDouble(b, off + 40));
        assertEquals(0.75, ByteView.getDouble(b, off + 48));
        assertEquals(2.25, ByteView.getDouble(b, off + 56));
        assertEquals(3.125, ByteView.getDouble(b, off + 64));
        assertEquals(-4.0625, ByteView.getDouble(b, off + 72));
        assertEquals(0.375, ByteView.getDouble(b, off + 80));
        assertEquals(1.0625, ByteView.getDouble(b, off + 88));
        assertEquals(12, ByteView.getInt(b, off + 96));
        assertEquals(0, ByteView.getInt(b, off + 100));
        assertEquals(42, ByteView.getInt(b, off + 104));
        // the 4 bytes of tail padding and everything outside the record are left as they were
        for (int i = 0; i < off; i++) {
            assertEquals(SENTINEL, b[i], "byte " + i);
        }
        for (int i = off + 108; i < b.length; i++) {
            assertEquals(SENTINEL, b[i], "byte " + i);
        }
        HydroCodec.Request r = new HydroCodec.Request();
        HydroCodec.unpackRequest(b, off, r);
        assertEquals(1.5, r.pos[0]);
        assertEquals(-2.5, r.pos[1]);
        assertEquals(3.5, r.pos[2]);
        assertEquals(4.5, r.vel[0]);
        assertEquals(5.5, r.vel[1]);
        assertEquals(-6.5, r.vel[2]);
        assertEquals(0.75, r.hsml);
        assertEquals(2.25, r.mass);
        assertEquals(3.125, r.density);
        assertEquals(-4.0625, r.pressure);
        assertEquals(0.375, r.f1);
        assertEquals(1.0625, r.dhsmlDensityFactor);
        assertEquals(12, r.timestep);
        assertEquals(42, r.index);

        byte[] c = new byte[off + HydroCodec.RESULT_BYTES + 8];
        Arrays.fill(c, SENTINEL);
        HydroCodec.packResult(1.0, 2.0, 3.0, 4.0, 5.0, c, off);
        for (int i = 0; i < 5; i++) {
            assertEquals(i + 1.0, ByteView.getDouble(c, off + 8 * i));
        }
        for (int i = 0; i < off; i++) {
            assertEquals(SENTINEL, c[i], "byte " + i);
        }
        for (int i = off + 40; i < c.length; i++) {
            assertEquals(SENTINEL, c[i], "byte " + i);
        }
        HydroCodec.Result res = new HydroCodec.Result();
        HydroCodec.unpackResult(c, off, res);
        assertEquals(1.0, res.acc[0]);
        assertEquals(2.0, res.acc[1]);
        assertEquals(3.0, res.acc[2]);
        assertEquals(4.0, res.dtEntropy);
        assertEquals(5.0, res.maxSignalVel);
    }
}
