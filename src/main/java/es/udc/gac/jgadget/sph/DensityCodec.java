// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: densdata_in, densdata_out), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian codec for the density export records (C {@code densdata_in} /
 * {@code densdata_out}). Request layout: Pos at 0/8/16, Vel at 24/32/40, Hsml at 48, int Index at 56, int
 * Task at 60 (written as 0). Result layout: Rho 0, Div 8, Rot 16/24/32, DhsmlDensity 40, Ngb 48.
 */
public final class DensityCodec {

    public static final int REQUEST_BYTES = 64;
    public static final int RESULT_BYTES = 56;

    private DensityCodec() {
    }

    /** Mutable scratch for an unpacked request. */
    public static final class Request {
        public final double[] pos = new double[3];
        public final double[] vel = new double[3];
        public double hsml;
        public int index;
    }

    /** Mutable scratch for an unpacked result. */
    public static final class Result {
        public double rho;
        public double div;
        public final double[] rot = new double[3];
        public double dhsmlDensity;
        public double ngb;
    }

    public static void packRequest(double[] pos, double[] vel, double hsml, int index, byte[] b, int off) {
        for (int k = 0; k < 3; k++) {
            ByteView.putDouble(b, off + 8 * k, pos[k]);
            ByteView.putDouble(b, off + 24 + 8 * k, vel[k]);
        }
        ByteView.putDouble(b, off + 48, hsml);
        ByteView.putInt(b, off + 56, index);
        ByteView.putInt(b, off + 60, 0);
    }

    public static void unpackRequest(byte[] b, int off, Request out) {
        for (int k = 0; k < 3; k++) {
            out.pos[k] = ByteView.getDouble(b, off + 8 * k);
            out.vel[k] = ByteView.getDouble(b, off + 24 + 8 * k);
        }
        out.hsml = ByteView.getDouble(b, off + 48);
        out.index = ByteView.getInt(b, off + 56);
    }

    public static void packResult(double rho, double div, double rot0, double rot1, double rot2,
            double dhsmlDensity, double ngb, byte[] b, int off) {
        ByteView.putDouble(b, off, rho);
        ByteView.putDouble(b, off + 8, div);
        ByteView.putDouble(b, off + 16, rot0);
        ByteView.putDouble(b, off + 24, rot1);
        ByteView.putDouble(b, off + 32, rot2);
        ByteView.putDouble(b, off + 40, dhsmlDensity);
        ByteView.putDouble(b, off + 48, ngb);
    }

    public static void unpackResult(byte[] b, int off, Result out) {
        out.rho = ByteView.getDouble(b, off);
        out.div = ByteView.getDouble(b, off + 8);
        out.rot[0] = ByteView.getDouble(b, off + 16);
        out.rot[1] = ByteView.getDouble(b, off + 24);
        out.rot[2] = ByteView.getDouble(b, off + 32);
        out.dhsmlDensity = ByteView.getDouble(b, off + 40);
        out.ngb = ByteView.getDouble(b, off + 48);
    }
}
