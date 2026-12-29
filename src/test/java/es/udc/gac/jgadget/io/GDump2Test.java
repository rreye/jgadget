// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.particles.Particles;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class GDump2Test {

    private static final String NAMES = "id density hsml entropy dtentropy pressure hax hay haz divvel curlvel dhsml"
            + " numngb maxsigvel vpx vpy vpz left right";

    /** A distinct value per particle and field: field f (0..17, header order after id) of particle i. */
    private static double value(int i, int f) {
        return (i + 1) * 1000.0 + f + 0.125 * f * f + 1.0 / 3;
    }

    /**
     * The layout of {@code docs/formats/gdump2.md}: ASCII header with {@code %.17g} time, little-endian long count,
     * then per local gas particle a long ID (unsigned) and the 18 doubles in header order. Non-gas particles and
     * slots beyond the gas count are not written.
     */
    @Test
    void layoutMatchesCFormat(@TempDir Path dir) throws Exception {
        Particles p = Particles.allocate(5, 4);
        p.setCounts(4, 3);
        int[] ids = {7, -3, 0, 42};
        for (int i = 0; i < 4; i++) {
            p.id()[i] = ids[i];
            p.type()[i] = (byte) (i < 3 ? 0 : 1);
        }
        for (int i = 0; i < 3; i++) {
            p.density()[i] = value(i, 0);
            p.hsml()[i] = value(i, 1);
            p.entropy()[i] = value(i, 2);
            p.dtEntropy()[i] = value(i, 3);
            p.pressure()[i] = value(i, 4);
            for (int k = 0; k < 3; k++) {
                p.hydroAccel()[3 * i + k] = value(i, 5 + k);
                p.velPred()[3 * i + k] = value(i, 13 + k);
            }
            p.divVel()[i] = value(i, 8);
            p.curlVel()[i] = value(i, 9);
            p.dhsmlDensityFactor()[i] = value(i, 10);
            p.numNgb()[i] = value(i, 11);
            p.maxSignalVel()[i] = value(i, 12);
            p.left()[i] = value(i, 16);
            p.right()[i] = value(i, 17);
        }
        // a fourth gas slot beyond gasCount must not be written
        p.density()[3] = -99;

        GDump2.write(dir, "gdump2_init", 1, -1, 0.1, p);
        GDump2.write(dir, "gdump2_5", 0, 5, 0.0, p);
        assertFalse(Files.exists(dir.resolve("gdump2_init")));
        assertTrue(Files.exists(dir.resolve("gdump2_5.0")));

        byte[] data = Files.readAllBytes(dir.resolve("gdump2_init.1"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        assertEquals("GDUMP2 -1 0.10000000000000001 19 " + NAMES,
                new String(data, 0, nl, StandardCharsets.US_ASCII));
        assertEquals(nl + 1 + 8 + 3 * (8 + 18 * 8), data.length);
        ByteBuffer b = ByteBuffer.wrap(data, nl + 1, data.length - nl - 1).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(3, b.getLong());
        long[] expectedIds = {7, 4294967293L, 0};
        for (int i = 0; i < 3; i++) {
            assertEquals(expectedIds[i], b.getLong(), "id " + i);
            for (int f = 0; f < 18; f++) {
                assertEquals(value(i, f), b.getDouble(), "particle " + i + " field " + f);
            }
        }
        assertEquals(0, b.remaining());

        String header5 = Files.readString(dir.resolve("gdump2_5.0"), StandardCharsets.ISO_8859_1);
        assertTrue(header5.startsWith("GDUMP2 5 0 19 " + NAMES + "\n"), header5.substring(0, 40));
    }

    /** A rank without gas writes the header and a zero count. */
    @Test
    void noGasWritesZeroCount(@TempDir Path dir) throws Exception {
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        GDump2.write(dir, "gdump2_0", 3, 0, 0.0, p);
        byte[] data = Files.readAllBytes(dir.resolve("gdump2_0.3"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        assertEquals(nl + 1 + 8, data.length);
        assertEquals(0, ByteBuffer.wrap(data, nl + 1, 8).order(ByteOrder.LITTLE_ENDIAN).getLong());
    }
}
