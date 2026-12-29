// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

/**
 * Deterministic real input of the FFT tests, identical to that of the C driver of
 * FFTW 2.1.5 used to compare the transforms: a 64-bit hash of the global row-major index mapped exactly
 * to a double in {@code [0, 1)}.
 */
final class FftTestData {

    private FftTestData() {
    }

    /**
     * Global row-major index {@code (x * ny + y) * nz + z} of a grid point.
     *
     * @param nx grid size along x
     * @param ny grid size along y
     * @param nz grid size along z
     * @param x x coordinate
     * @param y y coordinate
     * @param z z coordinate
     * @return the index
     */
    static long index(int nx, int ny, int nz, int x, int y, int z) {
        return ((long) x * ny + y) * nz + z;
    }

    /**
     * Value of the input at global index {@code i}. Arithmetic is modulo 2^64 with unsigned
     * shifts, as in the C reference with {@code uint64_t}.
     *
     * @param nx grid size along x (not used by the hash; kept for the call sites)
     * @param ny grid size along y (not used by the hash)
     * @param nz grid size along z (not used by the hash)
     * @param i global index, see {@link #index}
     * @return a value in {@code [0, 1)}
     */
    static double input(int nx, int ny, int nz, long i) {
        long s = i * 6364136223846793005L + 1442695040888963407L;
        s ^= s >>> 33;
        s *= 0xff51afd7ed558ccdL;
        s ^= s >>> 33;
        return (s >>> 11) * 0x1.0p-53;
    }
}
