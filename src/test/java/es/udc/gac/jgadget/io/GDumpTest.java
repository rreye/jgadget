// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

import es.udc.gac.jgadget.particles.Particles;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class GDumpTest {

    private static final String NAMES = "type posx posy posz velx vely velz accx accy accz pmx pmy pmz";

    @Test
    void roundTripWithPygadgetLayout(@TempDir Path dir) throws Exception {
        Particles p = Particles.allocate(4, 0);
        p.setCounts(3, 0);
        int[] ids = {5, -2, 0};
        byte[] types = {1, 2, 4};
        for (int i = 0; i < 3; i++) {
            p.id()[i] = ids[i];
            p.type()[i] = types[i];
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = 0.1 * (i + 1) + k;
                p.vel()[3 * i + k] = -1.5 * (i + 1) - k;
                p.gravAccel()[3 * i + k] = 1e-3 * (i + 1) * (k + 1);
            }
        }
        // a fourth slot beyond count must not be written
        p.id()[3] = 99;

        Path prefix = dir.resolve("gdump_3");
        GDump.write(prefix, 0, 3, 0.1, p, p.count());
        // the task number is the suffix: one file per task
        GDump.write(prefix, 2, 3, 0.1, p, p.count());

        assertFalse(Files.exists(prefix));
        assertArrayEquals(Files.readAllBytes(dir.resolve("gdump_3.0")), Files.readAllBytes(dir.resolve("gdump_3.2")));
        byte[] data = Files.readAllBytes(dir.resolve("gdump_3.0"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        String header = new String(data, 0, nl, StandardCharsets.US_ASCII);
        assertEquals("GDUMP1 3 0.10000000000000001 13 " + NAMES, header);

        ByteBuffer b = ByteBuffer.wrap(data, nl + 1, data.length - nl - 1).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(3, b.getLong());
        long[] expectedIds = {5, 4294967294L, 0};
        for (int i = 0; i < 3; i++) {
            assertEquals(expectedIds[i], b.getLong(), "id " + i);
            assertEquals(types[i], b.getDouble(), "type " + i);
            for (int k = 0; k < 3; k++) {
                assertEquals(p.pos()[3 * i + k], b.getDouble());
            }
            for (int k = 0; k < 3; k++) {
                assertEquals(p.vel()[3 * i + k], b.getDouble());
            }
            for (int k = 0; k < 3; k++) {
                assertEquals(p.gravAccel()[3 * i + k], b.getDouble());
            }
            for (int k = 0; k < 3; k++) {
                assertEquals(0.0, b.getDouble());
            }
        }
        assertEquals(0, b.remaining());
        assertEquals(nl + 1 + 8 + 3 * (8 + 13 * 8), data.length);
    }

    @Test
    void writesGravPMInPmColumns(@TempDir Path dir) throws Exception {
        Particles p = Particles.allocate(3, 0);
        p.setCounts(2, 0);
        for (int i = 0; i < 2; i++) {
            p.id()[i] = i + 1;
            for (int k = 0; k < 3; k++) {
                p.gravAccel()[3 * i + k] = 0.5 + i + k;
                p.gravPM()[3 * i + k] = Math.PI * (i + 1) + 1e-9 * k; // not representable in few digits
            }
        }
        GDump.write(dir.resolve("gdump_0"), 0, 0, 0.0, p, 2);
        byte[] data = Files.readAllBytes(dir.resolve("gdump_0.0"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        ByteBuffer b = ByteBuffer.wrap(data, nl + 1, data.length - nl - 1).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(2, b.getLong());
        for (int i = 0; i < 2; i++) {
            b.getLong(); // id
            for (int f = 0; f < 10; f++) {
                b.getDouble(); // type, pos, vel, acc
            }
            for (int k = 0; k < 3; k++) {
                assertEquals(Double.doubleToRawLongBits(p.gravPM()[3 * i + k]),
                        Double.doubleToRawLongBits(b.getDouble()), "pm " + i + " " + k);
            }
        }
        assertEquals(0, b.remaining());
    }

    @Test
    void zeroGravPMWritesZeroBits(@TempDir Path dir) throws Exception {
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        p.id()[0] = 7;
        p.gravAccel()[1] = 2.5;
        GDump.write(dir.resolve("gdump_0"), 0, 0, 0.0, p, 2);
        byte[] data = Files.readAllBytes(dir.resolve("gdump_0.0"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        int rec = 8 + 13 * 8;
        for (int i = 0; i < 2; i++) {
            int pmStart = nl + 1 + 8 + i * rec + 8 + 10 * 8;
            for (int q = 0; q < 24; q++) {
                assertEquals(0, data[pmStart + q], "record " + i + " pm byte " + q);
            }
        }
    }

    @Test
    void timeIsPrintedLikeC17g() {
        assertEquals("0", GDump.formatTime(0.0));
        assertEquals("0.10000000000000001", GDump.formatTime(0.1));
        assertEquals("0.0029296875", GDump.formatTime(0.0029296875));
        assertEquals("3", GDump.formatTime(3.0));
        assertEquals("1.0000000000000001e-05", GDump.formatTime(1e-5));
        assertEquals("0.0001", GDump.formatTime(1e-4));
        assertEquals("1e+17", GDump.formatTime(1e17));
        assertEquals("12345678901234568", GDump.formatTime(12345678901234567.0));
        assertEquals("-0.5", GDump.formatTime(-0.5));
    }
}
