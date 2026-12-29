// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: struct sph_particle_data), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.particles;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian record codec for the gas (SphP) fields of a particle: 21 doubles in the
 * order entropy, density, hsml, pressure, dtEntropy, divVel, curlVel, dhsmlDensityFactor,
 * maxSignalVel, left, right, numNgb, hydroAccel[3], velPred[3], rot[3]. Index {@code i} must be a
 * gas index ({@code i < gasCount}); it is not range-checked beyond the array bounds.
 */
public final class SphCodec {

    public static final int RECORD_BYTES = 21 * Double.BYTES;

    private SphCodec() {
    }

    public static void pack(Particles p, int i, byte[] buf, int off) {
        ByteView.putDouble(buf, off, p.entropy()[i]);
        ByteView.putDouble(buf, off + 8, p.density()[i]);
        ByteView.putDouble(buf, off + 16, p.hsml()[i]);
        ByteView.putDouble(buf, off + 24, p.pressure()[i]);
        ByteView.putDouble(buf, off + 32, p.dtEntropy()[i]);
        ByteView.putDouble(buf, off + 40, p.divVel()[i]);
        ByteView.putDouble(buf, off + 48, p.curlVel()[i]);
        ByteView.putDouble(buf, off + 56, p.dhsmlDensityFactor()[i]);
        ByteView.putDouble(buf, off + 64, p.maxSignalVel()[i]);
        ByteView.putDouble(buf, off + 72, p.left()[i]);
        ByteView.putDouble(buf, off + 80, p.right()[i]);
        ByteView.putDouble(buf, off + 88, p.numNgb()[i]);
        double[] ha = p.hydroAccel();
        double[] vp = p.velPred();
        double[] rot = p.rot();
        for (int k = 0; k < 3; k++) {
            ByteView.putDouble(buf, off + 96 + 8 * k, ha[3 * i + k]);
            ByteView.putDouble(buf, off + 120 + 8 * k, vp[3 * i + k]);
            ByteView.putDouble(buf, off + 144 + 8 * k, rot[3 * i + k]);
        }
    }

    public static void unpack(Particles p, int i, byte[] buf, int off) {
        p.entropy()[i] = ByteView.getDouble(buf, off);
        p.density()[i] = ByteView.getDouble(buf, off + 8);
        p.hsml()[i] = ByteView.getDouble(buf, off + 16);
        p.pressure()[i] = ByteView.getDouble(buf, off + 24);
        p.dtEntropy()[i] = ByteView.getDouble(buf, off + 32);
        p.divVel()[i] = ByteView.getDouble(buf, off + 40);
        p.curlVel()[i] = ByteView.getDouble(buf, off + 48);
        p.dhsmlDensityFactor()[i] = ByteView.getDouble(buf, off + 56);
        p.maxSignalVel()[i] = ByteView.getDouble(buf, off + 64);
        p.left()[i] = ByteView.getDouble(buf, off + 72);
        p.right()[i] = ByteView.getDouble(buf, off + 80);
        p.numNgb()[i] = ByteView.getDouble(buf, off + 88);
        double[] ha = p.hydroAccel();
        double[] vp = p.velPred();
        double[] rot = p.rot();
        for (int k = 0; k < 3; k++) {
            ha[3 * i + k] = ByteView.getDouble(buf, off + 96 + 8 * k);
            vp[3 * i + k] = ByteView.getDouble(buf, off + 120 + 8 * k);
            rot[3 * i + k] = ByteView.getDouble(buf, off + 144 + 8 * k);
        }
    }
}
