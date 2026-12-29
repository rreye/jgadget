// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.particles;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian record codec for the non-gas fields of a particle. Layout: 15 doubles
 * (pos x3, vel x3, gravAccel x3, mass, gravCost, oldAcc, gravPM x3) then 4 ints (id, type, tiBegStep,
 * tiEndStep). The {@code id} int carries an unsigned 32-bit value as a bit pattern. As in C, where the whole
 * {@code particle_data} struct travels in the domain exchange, {@code gravPM} goes with the particle, so that a
 * particle keeps its own PM force across a decomposition at a step without PM.
 */
public final class ParticleCodec {

    public static final int RECORD_BYTES = 15 * Double.BYTES + 4 * Integer.BYTES;

    private ParticleCodec() {
    }

    public static void pack(Particles p, int i, byte[] buf, int off) {
        double[] pos = p.pos();
        double[] vel = p.vel();
        double[] acc = p.gravAccel();
        double[] pm = p.gravPM();
        for (int k = 0; k < 3; k++) {
            ByteView.putDouble(buf, off + 8 * k, pos[3 * i + k]);
            ByteView.putDouble(buf, off + 24 + 8 * k, vel[3 * i + k]);
            ByteView.putDouble(buf, off + 48 + 8 * k, acc[3 * i + k]);
            ByteView.putDouble(buf, off + 96 + 8 * k, pm[3 * i + k]);
        }
        ByteView.putDouble(buf, off + 72, p.mass()[i]);
        ByteView.putDouble(buf, off + 80, p.gravCost()[i]);
        ByteView.putDouble(buf, off + 88, p.oldAcc()[i]);
        ByteView.putInt(buf, off + 120, p.id()[i]);
        ByteView.putInt(buf, off + 124, p.type()[i]);
        ByteView.putInt(buf, off + 128, p.tiBegStep()[i]);
        ByteView.putInt(buf, off + 132, p.tiEndStep()[i]);
    }

    public static void unpack(Particles p, int i, byte[] buf, int off) {
        double[] pos = p.pos();
        double[] vel = p.vel();
        double[] acc = p.gravAccel();
        double[] pm = p.gravPM();
        for (int k = 0; k < 3; k++) {
            pos[3 * i + k] = ByteView.getDouble(buf, off + 8 * k);
            vel[3 * i + k] = ByteView.getDouble(buf, off + 24 + 8 * k);
            acc[3 * i + k] = ByteView.getDouble(buf, off + 48 + 8 * k);
            pm[3 * i + k] = ByteView.getDouble(buf, off + 96 + 8 * k);
        }
        p.mass()[i] = ByteView.getDouble(buf, off + 72);
        p.gravCost()[i] = ByteView.getDouble(buf, off + 80);
        p.oldAcc()[i] = ByteView.getDouble(buf, off + 88);
        p.id()[i] = ByteView.getInt(buf, off + 120);
        p.type()[i] = (byte) ByteView.getInt(buf, off + 124);
        p.tiBegStep()[i] = ByteView.getInt(buf, off + 128);
        p.tiEndStep()[i] = ByteView.getInt(buf, off + 132);
    }
}
