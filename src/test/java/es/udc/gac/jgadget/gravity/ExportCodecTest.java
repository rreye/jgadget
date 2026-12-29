// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.ByteView;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class ExportCodecTest {

    @Test
    void bunchSizeForceMatchesC() {
        assertEquals(284938, ExportCodec.bunchSizeForce(25));
        assertEquals(0, ExportCodec.bunchSizeForce(25) % 2);
    }

    @Test
    void requestRoundTripAndOffsets() {
        byte[] b = new byte[ExportCodec.RECORD_BYTES + 8];
        ExportCodec.packRequest(b, 8, 1.5, -2.5, 3.5, 5, 0.25);
        assertEquals(40, ExportCodec.RECORD_BYTES);
        assertEquals(1.5, ByteView.getDouble(b, 8));
        assertEquals(-2.5, ByteView.getDouble(b, 16));
        assertEquals(3.5, ByteView.getDouble(b, 24));
        assertEquals(5, ByteView.getInt(b, 8 + 24));
        assertEquals(0.25, ByteView.getDouble(b, 8 + 32));
        ExportCodec.Request r = new ExportCodec.Request();
        ExportCodec.unpackRequest(b, 8, r);
        assertEquals(1.5, r.x);
        assertEquals(-2.5, r.y);
        assertEquals(3.5, r.z);
        assertEquals(5, r.type);
        assertEquals(0.25, r.oldAcc);
    }

    @Test
    void resultRoundTrip() {
        byte[] b = new byte[ExportCodec.RECORD_BYTES];
        ExportCodec.packResult(b, 0, 1.0, 2.0, 3.0, 77);
        assertEquals(77, ByteView.getInt(b, 24));
        assertEquals(0, ByteView.getLong(b, 32));
        ExportCodec.Result r = new ExportCodec.Result();
        ExportCodec.unpackResult(b, 0, r);
        assertEquals(1.0, r.ax);
        assertEquals(2.0, r.ay);
        assertEquals(3.0, r.az);
        assertEquals(77, r.nInteractions);
        ExportCodec.packPotential(b, 0, -9.5);
        ExportCodec.unpackResult(b, 0, r);
        assertEquals(-9.5, r.phi);
        assertEquals(-9.5, r.ax);
    }

    @Test
    void nanAndNegativeZeroSurvive() {
        byte[] b = new byte[ExportCodec.RECORD_BYTES];
        ExportCodec.packRequest(b, 0, Double.NaN, -0.0, Double.POSITIVE_INFINITY, -1, -0.0);
        ExportCodec.Request r = new ExportCodec.Request();
        ExportCodec.unpackRequest(b, 0, r);
        assertTrue(Double.isNaN(r.x));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(r.y));
        assertEquals(Double.POSITIVE_INFINITY, r.z);
        assertEquals(-1, r.type);
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(r.oldAcc));
    }

    private static void assertZero(byte[] b, int from, int to) {
        for (int i = from; i < to; i++) {
            assertEquals(0, b[i], "byte " + i);
        }
    }

    @Test
    void paddingIsZeroedOnReusedBuffer() {
        byte[] b = new byte[ExportCodec.RECORD_BYTES];
        Arrays.fill(b, (byte) 0xFF);
        ExportCodec.packRequest(b, 0, 1, 2, 3, 4, 5);
        assertZero(b, 28, 32);
        Arrays.fill(b, (byte) 0xFF);
        ExportCodec.packResult(b, 0, 1, 2, 3, 4);
        assertZero(b, 28, 40);
        Arrays.fill(b, (byte) 0xFF);
        ExportCodec.packPotential(b, 0, 1.0);
        assertZero(b, 8, 40);
    }
}
