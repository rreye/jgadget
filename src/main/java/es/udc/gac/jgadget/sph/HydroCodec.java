// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: hydrodata_in, hydrodata_out), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian codec for the hydro export records (C {@code hydrodata_in} /
 * {@code hydrodata_out}). Request layout: Pos at 0/8/16, Vel at 24/32/40, Hsml 48, Mass 56, Density 64,
 * Pressure 72, F1 80, DhsmlDensityFactor 88, int Timestep 96, int Task 100 (written as 0), int Index 104, then
 * 4 bytes of tail padding that are never written. Result layout: Acc 0/8/16, DtEntropy 24, MaxSignalVel 32.
 */
public final class HydroCodec {

    public static final int REQUEST_BYTES = 112;
    public static final int RESULT_BYTES = 40;

    private HydroCodec() {
    }

    /** Mutable scratch for an unpacked request. */
    public static final class Request {
        public final double[] pos = new double[3];
        public final double[] vel = new double[3];
        public double hsml;
        public double mass;
        public double density;
        public double pressure;
        public double f1;
        public double dhsmlDensityFactor;
        public int timestep;
        public int index;
    }

    /** Mutable scratch for an unpacked result. */
    public static final class Result {
        public final double[] acc = new double[3];
        public double dtEntropy;
        public double maxSignalVel;
    }

    public static void packRequest(double[] pos, double[] vel, double hsml, double mass, double density,
            double pressure, double f1, double dhsmlDensityFactor, int timestep, int index, byte[] b, int off) {
        for (int k = 0; k < 3; k++) {
            ByteView.putDouble(b, off + 8 * k, pos[k]);
            ByteView.putDouble(b, off + 24 + 8 * k, vel[k]);
        }
        ByteView.putDouble(b, off + 48, hsml);
        ByteView.putDouble(b, off + 56, mass);
        ByteView.putDouble(b, off + 64, density);
        ByteView.putDouble(b, off + 72, pressure);
        ByteView.putDouble(b, off + 80, f1);
        ByteView.putDouble(b, off + 88, dhsmlDensityFactor);
        ByteView.putInt(b, off + 96, timestep);
        ByteView.putInt(b, off + 100, 0);
        ByteView.putInt(b, off + 104, index);
    }

    public static void unpackRequest(byte[] b, int off, Request out) {
        for (int k = 0; k < 3; k++) {
            out.pos[k] = ByteView.getDouble(b, off + 8 * k);
            out.vel[k] = ByteView.getDouble(b, off + 24 + 8 * k);
        }
        out.hsml = ByteView.getDouble(b, off + 48);
        out.mass = ByteView.getDouble(b, off + 56);
        out.density = ByteView.getDouble(b, off + 64);
        out.pressure = ByteView.getDouble(b, off + 72);
        out.f1 = ByteView.getDouble(b, off + 80);
        out.dhsmlDensityFactor = ByteView.getDouble(b, off + 88);
        out.timestep = ByteView.getInt(b, off + 96);
        out.index = ByteView.getInt(b, off + 104);
    }

    public static void packResult(double acc0, double acc1, double acc2, double dtEntropy, double maxSignalVel,
            byte[] b, int off) {
        ByteView.putDouble(b, off, acc0);
        ByteView.putDouble(b, off + 8, acc1);
        ByteView.putDouble(b, off + 16, acc2);
        ByteView.putDouble(b, off + 24, dtEntropy);
        ByteView.putDouble(b, off + 32, maxSignalVel);
    }

    public static void unpackResult(byte[] b, int off, Result out) {
        out.acc[0] = ByteView.getDouble(b, off);
        out.acc[1] = ByteView.getDouble(b, off + 8);
        out.acc[2] = ByteView.getDouble(b, off + 16);
        out.dtEntropy = ByteView.getDouble(b, off + 24);
        out.maxSignalVel = ByteView.getDouble(b, off + 32);
    }
}
