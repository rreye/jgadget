// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.particles;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class SphCodecTest {

    @Test
    void recordIs168Bytes() {
        assertEquals(168, SphCodec.RECORD_BYTES);
        assertEquals(21 * Double.BYTES, SphCodec.RECORD_BYTES);
    }

    @Test
    void roundTripAllFields() {
        Particles a = Particles.allocate(4, 4);
        a.setCounts(4, 4);
        double v = 0.5;
        for (double[] f : new double[][] {a.entropy(), a.density(), a.hsml(), a.pressure(), a.dtEntropy(),
            a.divVel(), a.curlVel(), a.dhsmlDensityFactor(), a.maxSignalVel(), a.left(), a.right(), a.numNgb()}) {
            f[2] = v++;
        }
        for (double[] f : new double[][] {a.hydroAccel(), a.velPred(), a.rot()}) {
            for (int k = 0; k < 3; k++) {
                f[6 + k] = v++;
            }
        }
        byte[] buf = new byte[SphCodec.RECORD_BYTES + 5];
        SphCodec.pack(a, 2, buf, 5);

        Particles b = Particles.allocate(4, 4);
        b.setCounts(4, 4);
        SphCodec.unpack(b, 1, buf, 5);
        assertEquals(a.entropy()[2], b.entropy()[1]);
        assertEquals(a.density()[2], b.density()[1]);
        assertEquals(a.hsml()[2], b.hsml()[1]);
        assertEquals(a.pressure()[2], b.pressure()[1]);
        assertEquals(a.dtEntropy()[2], b.dtEntropy()[1]);
        assertEquals(a.divVel()[2], b.divVel()[1]);
        assertEquals(a.curlVel()[2], b.curlVel()[1]);
        assertEquals(a.dhsmlDensityFactor()[2], b.dhsmlDensityFactor()[1]);
        assertEquals(a.maxSignalVel()[2], b.maxSignalVel()[1]);
        assertEquals(a.left()[2], b.left()[1]);
        assertEquals(a.right()[2], b.right()[1]);
        assertEquals(a.numNgb()[2], b.numNgb()[1]);
        for (int k = 0; k < 3; k++) {
            assertEquals(a.hydroAccel()[6 + k], b.hydroAccel()[3 + k]);
            assertEquals(a.velPred()[6 + k], b.velPred()[3 + k]);
            assertEquals(a.rot()[6 + k], b.rot()[3 + k]);
        }
        // Distinct slots: no field aliased onto another.
        assertEquals(0.0, b.entropy()[2]);
        assertEquals(0.0, b.hydroAccel()[6]);
    }
}
