// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.particles;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class ParticleCodecTest {

    @Test
    void recordSizeIs136() {
        assertEquals(15 * Double.BYTES + 4 * Integer.BYTES, ParticleCodec.RECORD_BYTES);
        assertEquals(136, ParticleCodec.RECORD_BYTES);
    }

    @Test
    void roundTripKeepsGravPm() {
        Particles a = Particles.allocate(3, 0);
        a.setCounts(3, 0);
        for (int k = 0; k < 3; k++) {
            a.gravPM()[3 * 1 + k] = -0.5 + 7.25 * k;
        }
        a.gravPM()[3 * 1] = Double.longBitsToDouble(0x7ff8000000005678L);
        a.gravPM()[3 * 1 + 1] = -0.0;
        a.gravAccel()[3 * 1] = 11.0; // must not be confused with gravPM
        a.id()[1] = 42;

        byte[] buf = new byte[5 + ParticleCodec.RECORD_BYTES];
        ParticleCodec.pack(a, 1, buf, 5);
        Particles b = Particles.allocate(3, 0);
        b.setCounts(3, 0);
        ParticleCodec.unpack(b, 2, buf, 5);
        for (int k = 0; k < 3; k++) {
            assertEquals(Double.doubleToRawLongBits(a.gravPM()[3 + k]), Double.doubleToRawLongBits(b.gravPM()[6 + k]));
        }
        assertEquals(11.0, b.gravAccel()[6]);
        assertEquals(42, b.id()[2]);
        // the other particles of b keep their zero gravPM
        assertEquals(0.0, b.gravPM()[0]);
        assertEquals(0.0, b.gravPM()[3]);
    }

    @Test
    void roundTripKeepsEveryArray() {
        Particles a = Particles.allocate(4, 0);
        a.setCounts(4, 0);
        int s = 2;
        for (int k = 0; k < 3; k++) {
            a.pos()[3 * s + k] = 1.0 + k;
            a.vel()[3 * s + k] = 10.0 + k;
            a.gravAccel()[3 * s + k] = 20.0 + k;
        }
        a.pos()[3 * s] = Double.longBitsToDouble(0x7ff8000000001234L);
        a.vel()[3 * s + 1] = -0.0;
        a.mass()[s] = 3.25;
        a.gravCost()[s] = 4.5;
        a.oldAcc()[s] = 5.75;
        a.id()[s] = -1;
        a.type()[s] = 5;
        a.tiBegStep()[s] = Integer.MIN_VALUE;
        a.tiEndStep()[s] = 123456789;

        byte[] buf = new byte[7 + 2 * ParticleCodec.RECORD_BYTES];
        ParticleCodec.pack(a, s, buf, 7);
        a.id()[s] = Integer.MIN_VALUE;
        ParticleCodec.pack(a, s, buf, 7 + ParticleCodec.RECORD_BYTES);
        a.id()[s] = -1;

        Particles b = Particles.allocate(4, 0);
        b.setCounts(4, 0);
        ParticleCodec.unpack(b, 1, buf, 7);
        for (int k = 0; k < 3; k++) {
            assertEquals(Double.doubleToRawLongBits(a.pos()[3 * s + k]), Double.doubleToRawLongBits(b.pos()[3 + k]));
            assertEquals(Double.doubleToRawLongBits(a.vel()[3 * s + k]), Double.doubleToRawLongBits(b.vel()[3 + k]));
            assertEquals(a.gravAccel()[3 * s + k], b.gravAccel()[3 + k]);
        }
        assertEquals(3.25, b.mass()[1]);
        assertEquals(4.5, b.gravCost()[1]);
        assertEquals(5.75, b.oldAcc()[1]);
        assertEquals(-1, b.id()[1]);
        assertEquals(5, b.type()[1]);
        assertEquals(Integer.MIN_VALUE, b.tiBegStep()[1]);
        assertEquals(123456789, b.tiEndStep()[1]);
        ParticleCodec.unpack(b, 0, buf, 7 + ParticleCodec.RECORD_BYTES);
        assertEquals(Integer.MIN_VALUE, b.id()[0]);
    }

    @Test
    void layoutIsFixed() {
        Particles a = Particles.allocate(1, 0);
        a.setCounts(1, 0);
        a.pos()[0] = 1.0;
        a.oldAcc()[0] = 2.0;
        a.id()[0] = 7;
        a.tiEndStep()[0] = 9;
        byte[] buf = new byte[ParticleCodec.RECORD_BYTES];
        ParticleCodec.pack(a, 0, buf, 0);
        assertEquals(1.0, es.udc.gac.jgadget.comm.ByteView.getDouble(buf, 0));
        assertEquals(2.0, es.udc.gac.jgadget.comm.ByteView.getDouble(buf, 88));
        a.gravPM()[1] = 3.0;
        ParticleCodec.pack(a, 0, buf, 0);
        assertEquals(3.0, es.udc.gac.jgadget.comm.ByteView.getDouble(buf, 96 + 8));
        assertEquals(7, es.udc.gac.jgadget.comm.ByteView.getInt(buf, 120));
        assertEquals(9, es.udc.gac.jgadget.comm.ByteView.getInt(buf, 132));
    }
}
