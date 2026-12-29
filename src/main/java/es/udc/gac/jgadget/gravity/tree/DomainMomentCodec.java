// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: DomainNODE), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.ByteView;

/**
 * Fixed-size little-endian codec for a domain-node moment record: s[3] at 0/8/16, vs[3] at
 * 24/32/40, mass at 48, int bitflags at 56, padded to 64 bytes.
 */
public final class DomainMomentCodec {

    public static final int BYTES = 64;

    private DomainMomentCodec() {
    }

    public static void pack(byte[] b, int off, double[] s, double[] vs, double mass, int bitflags) {
        for (int k = 0; k < 3; k++) {
            ByteView.putDouble(b, off + 8 * k, s[k]);
            ByteView.putDouble(b, off + 24 + 8 * k, vs[k]);
        }
        ByteView.putDouble(b, off + 48, mass);
        ByteView.putInt(b, off + 56, bitflags);
        ByteView.putInt(b, off + 60, 0);
    }

    public static void unpack(byte[] b, int off, double[] s, double[] vs, double[] massOut,
            int[] bitflagsOut) {
        for (int k = 0; k < 3; k++) {
            s[k] = ByteView.getDouble(b, off + 8 * k);
            vs[k] = ByteView.getDouble(b, off + 24 + 8 * k);
        }
        massOut[0] = ByteView.getDouble(b, off + 48);
        bitflagsOut[0] = ByteView.getInt(b, off + 56);
    }
}
