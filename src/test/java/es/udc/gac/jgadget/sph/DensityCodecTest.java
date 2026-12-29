// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: densdata_in, densdata_out), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;

import es.udc.gac.jgadget.comm.ByteView;
import org.junit.jupiter.api.Test;

class DensityCodecTest {

    @Test
    void roundTripAndOffsets() {
        assertEquals(64, DensityCodec.REQUEST_BYTES);
        assertEquals(56, DensityCodec.RESULT_BYTES);

        byte[] b = new byte[DensityCodec.REQUEST_BYTES + 8];
        DensityCodec.packRequest(new double[] {1.5, -2.5, 3.5}, new double[] {4.5, 5.5, -6.5}, 0.75, 42, b, 8);
        assertEquals(1.5, ByteView.getDouble(b, 8));
        assertEquals(-2.5, ByteView.getDouble(b, 16));
        assertEquals(3.5, ByteView.getDouble(b, 24));
        assertEquals(4.5, ByteView.getDouble(b, 32));
        assertEquals(5.5, ByteView.getDouble(b, 40));
        assertEquals(-6.5, ByteView.getDouble(b, 48));
        assertEquals(0.75, ByteView.getDouble(b, 8 + 48));
        assertEquals(42, ByteView.getInt(b, 8 + 56));
        assertEquals(0, ByteView.getInt(b, 8 + 60));
        DensityCodec.Request r = new DensityCodec.Request();
        DensityCodec.unpackRequest(b, 8, r);
        assertEquals(1.5, r.pos[0]);
        assertEquals(-2.5, r.pos[1]);
        assertEquals(3.5, r.pos[2]);
        assertEquals(4.5, r.vel[0]);
        assertEquals(5.5, r.vel[1]);
        assertEquals(-6.5, r.vel[2]);
        assertEquals(0.75, r.hsml);
        assertEquals(42, r.index);

        byte[] c = new byte[DensityCodec.RESULT_BYTES + 8];
        DensityCodec.packResult(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, c, 8);
        for (int i = 0; i < 7; i++) {
            assertEquals(i + 1.0, ByteView.getDouble(c, 8 + 8 * i));
        }
        assertEquals(7.0, ByteView.getDouble(c, 8 + 48));
        DensityCodec.Result res = new DensityCodec.Result();
        DensityCodec.unpackResult(c, 8, res);
        assertEquals(1.0, res.rho);
        assertEquals(2.0, res.div);
        assertEquals(3.0, res.rot[0]);
        assertEquals(4.0, res.rot[1]);
        assertEquals(5.0, res.rot[2]);
        assertEquals(6.0, res.dhsmlDensity);
        assertEquals(7.0, res.ngb);
    }
}
