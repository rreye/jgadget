// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import org.junit.jupiter.api.Test;

class GadgetHeaderTest {

    @Test
    void roundTrip() {
        GadgetHeader h = new GadgetHeader();
        h.npart = new int[] {10, 20, 30, 0, 5, 1};
        h.mass = new double[] {0, 0.5, 0.25, 0, 0, 1e-3};
        h.time = 0.25;
        h.redshift = 3.0;
        h.flagSfr = 1;
        h.flagFeedback = 2;
        h.npartTotal = new long[] {10, 20, 30, 0, 5L + (3L << 32), 1};
        h.flagCooling = 1;
        h.numFiles = 4;
        h.boxSize = 100.0;
        h.omega0 = 0.3;
        h.omegaLambda = 0.7;
        h.hubbleParam = 0.7;
        h.flagStellarAge = 1;
        h.flagMetals = 1;
        h.flagEntropyInsteadU = 1;

        for (ByteOrder order : new ByteOrder[] {ByteOrder.LITTLE_ENDIAN, ByteOrder.BIG_ENDIAN}) {
            ByteBuffer buf = ByteBuffer.allocate(GadgetHeader.SIZE).order(order);
            h.write(buf);
            assertEquals(GadgetHeader.SIZE, buf.position());
            buf.flip();
            GadgetHeader r = GadgetHeader.read(buf);
            assertEquals(256, GadgetHeader.SIZE);
            assertEquals(256, buf.position());
            assertArrayEquals(h.npart, r.npart);
            assertArrayEquals(h.mass, r.mass);
            assertArrayEquals(h.npartTotal, r.npartTotal);
            assertEquals(h.time, r.time);
            assertEquals(h.redshift, r.redshift);
            assertEquals(h.flagSfr, r.flagSfr);
            assertEquals(h.flagFeedback, r.flagFeedback);
            assertEquals(h.flagCooling, r.flagCooling);
            assertEquals(h.numFiles, r.numFiles);
            assertEquals(h.boxSize, r.boxSize);
            assertEquals(h.omega0, r.omega0);
            assertEquals(h.omegaLambda, r.omegaLambda);
            assertEquals(h.hubbleParam, r.hubbleParam);
            assertEquals(h.flagStellarAge, r.flagStellarAge);
            assertEquals(h.flagMetals, r.flagMetals);
            assertEquals(h.flagEntropyInsteadU, r.flagEntropyInsteadU);
        }
    }

    @Test
    void rawLayoutOffsets() {
        GadgetHeader h = new GadgetHeader();
        h.npartTotal[2] = 7L + (5L << 32);
        ByteBuffer buf = ByteBuffer.allocate(GadgetHeader.SIZE).order(ByteOrder.LITTLE_ENDIAN);
        h.write(buf);
        assertEquals(7, buf.getInt(96 + 2 * 4)); // npartTotal low words start at 96
        assertEquals(5, buf.getInt(168 + 2 * 4)); // npartTotalHighWord starts at 168
        for (int o = 196; o < GadgetHeader.SIZE; o++) {
            assertEquals(0, buf.get(o), "padding byte " + o);
        }
    }
}
