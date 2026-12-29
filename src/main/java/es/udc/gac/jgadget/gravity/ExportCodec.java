// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: gravdata_in; allocate.c: BunchSizeForce), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian codec for the gravity export records (C {@code gravdata_in} /
 * {@code gravdata_out}). Request layout: x,y,z at 0/8/16, int type at 24, oldAcc at 32. Result
 * layout: acc[3] at 0/8/16 (potential reuses the double at 0), int nInteractions at 24, rest zero.
 */
public final class ExportCodec {

    public static final int RECORD_BYTES = 40;

    private ExportCodec() {
    }

    /** Mutable scratch for an unpacked request. */
    public static final class Request {
        public double x;
        public double y;
        public double z;
        public int type;
        public double oldAcc;
    }

    /** Mutable scratch for an unpacked result. */
    public static final class Result {
        public double ax;
        public double ay;
        public double az;
        public double phi;
        public int nInteractions;
    }

    public static void packRequest(byte[] b, int off, double x, double y, double z, int type,
            double oldAcc) {
        ByteView.putDouble(b, off, x);
        ByteView.putDouble(b, off + 8, y);
        ByteView.putDouble(b, off + 16, z);
        ByteView.putInt(b, off + 24, type);
        ByteView.putInt(b, off + 28, 0);
        ByteView.putDouble(b, off + 32, oldAcc);
    }

    public static void unpackRequest(byte[] b, int off, Request out) {
        out.x = ByteView.getDouble(b, off);
        out.y = ByteView.getDouble(b, off + 8);
        out.z = ByteView.getDouble(b, off + 16);
        out.type = ByteView.getInt(b, off + 24);
        out.oldAcc = ByteView.getDouble(b, off + 32);
    }

    public static void packResult(byte[] b, int off, double ax, double ay, double az,
            int nInteractions) {
        ByteView.putDouble(b, off, ax);
        ByteView.putDouble(b, off + 8, ay);
        ByteView.putDouble(b, off + 16, az);
        ByteView.putInt(b, off + 24, nInteractions);
        ByteView.putInt(b, off + 28, 0);
        ByteView.putLong(b, off + 32, 0L);
    }

    public static void packPotential(byte[] b, int off, double phi) {
        ByteView.putDouble(b, off, phi);
        ByteView.putDouble(b, off + 8, 0.0);
        ByteView.putDouble(b, off + 16, 0.0);
        ByteView.putInt(b, off + 24, 0);
        ByteView.putInt(b, off + 28, 0);
        ByteView.putLong(b, off + 32, 0L);
    }

    public static void unpackResult(byte[] b, int off, Result out) {
        out.ax = ByteView.getDouble(b, off);
        out.phi = out.ax;
        out.ay = ByteView.getDouble(b, off + 8);
        out.az = ByteView.getDouble(b, off + 16);
        out.nInteractions = ByteView.getInt(b, off + 24);
    }

    /** C {@code BunchSizeForce}: buffer size in MB over (12 + 2 * sizeof(gravdata_in)), even. */
    public static int bunchSizeForce(int bufferSizeMb) {
        int n = (int) ((long) bufferSizeMb * 1048576 / (12 + 2 * RECORD_BYTES));
        return n - (n % 2);
    }
}
