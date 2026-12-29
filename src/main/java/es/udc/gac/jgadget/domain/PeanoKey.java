// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (peano.c: peano_hilbert_key), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

/** Peano-Hilbert key of an integer cell triple, a port of Gadget-2's {@code peano_hilbert_key}. */
public final class PeanoKey {

    /** Bits per dimension (BITS_PER_DIMENSION in Gadget-2). */
    public static final int BITS = 18;

    /** Number of cells, 2^(3*BITS) (PEANOCELLS in Gadget-2). */
    public static final long CELLS = 1L << 54;

    /** quadrants[rotation][bitx][bity][bitz], flattened as rotation*8 + bitx*4 + bity*2 + bitz. */
    private static final int[] QUADRANTS = {
        /* rotx=0, roty=0-3 */
        0, 7, 1, 6, 3, 4, 2, 5,
        7, 4, 6, 5, 0, 3, 1, 2,
        4, 3, 5, 2, 7, 0, 6, 1,
        3, 0, 2, 1, 4, 7, 5, 6,
        /* rotx=1, roty=0-3 */
        1, 0, 6, 7, 2, 3, 5, 4,
        0, 3, 7, 4, 1, 2, 6, 5,
        3, 2, 4, 5, 0, 1, 7, 6,
        2, 1, 5, 6, 3, 0, 4, 7,
        /* rotx=2, roty=0-3 */
        6, 1, 7, 0, 5, 2, 4, 3,
        1, 2, 0, 3, 6, 5, 7, 4,
        2, 5, 3, 4, 1, 6, 0, 7,
        5, 6, 4, 7, 2, 1, 3, 0,
        /* rotx=3, roty=0-3 */
        7, 6, 0, 1, 4, 5, 3, 2,
        6, 5, 1, 2, 7, 4, 0, 3,
        5, 4, 2, 3, 6, 7, 1, 0,
        4, 7, 3, 0, 5, 6, 2, 1,
        /* rotx=4, roty=0-3 */
        6, 7, 5, 4, 1, 0, 2, 3,
        7, 0, 4, 3, 6, 1, 5, 2,
        0, 1, 3, 2, 7, 6, 4, 5,
        1, 6, 2, 5, 0, 7, 3, 4,
        /* rotx=5, roty=0-3 */
        2, 3, 1, 0, 5, 4, 6, 7,
        3, 4, 0, 7, 2, 5, 1, 6,
        4, 5, 7, 6, 3, 2, 0, 1,
        5, 2, 6, 1, 4, 3, 7, 0
    };

    private static final int[] ROTX_MAP = {
        4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 17, 18, 19, 16, 23, 20, 21, 22
    };

    private static final int[] ROTY_MAP = {
        1, 2, 3, 0, 16, 17, 18, 19, 11, 8, 9, 10, 22, 23, 20, 21, 14, 15, 12, 13, 4, 5, 6, 7
    };

    private static final int[] ROTX = {3, 0, 0, 2, 2, 0, 0, 1};
    private static final int[] ROTY = {0, 1, 1, 2, 2, 3, 3, 0};
    private static final int[] SENSE = {-1, -1, -1, +1, +1, -1, -1, -1};

    private PeanoKey() {
    }

    /**
     * Computes the Peano-Hilbert key of (x, y, z), each in [0, 2^bits - 1].
     *
     * @return key in [0, 2^(3*bits))
     */
    public static long key(int x, int y, int z, int bits) {
        int mask = 1 << (bits - 1);
        long key = 0;
        int rotation = 0;
        int sense = 1;

        for (int i = 0; i < bits; i++, mask >>= 1) {
            int bitx = (x & mask) != 0 ? 1 : 0;
            int bity = (y & mask) != 0 ? 1 : 0;
            int bitz = (z & mask) != 0 ? 1 : 0;

            int quad = QUADRANTS[rotation * 8 + bitx * 4 + bity * 2 + bitz];

            key <<= 3;
            key += (sense == 1) ? quad : (7 - quad);

            int rotx = ROTX[quad];
            int roty = ROTY[quad];
            sense *= SENSE[quad];

            while (rotx > 0) {
                rotation = ROTX_MAP[rotation];
                rotx--;
            }
            while (roty > 0) {
                rotation = ROTY_MAP[rotation];
                roty--;
            }
        }
        return key;
    }
}
