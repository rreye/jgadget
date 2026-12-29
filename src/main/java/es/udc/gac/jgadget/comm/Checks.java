// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/** Argument validation shared by the {@link Communicator} backends. */
final class Checks {

    private Checks() {
    }

    /**
     * Verifies that {@code [off, off+n)} lies inside an array of length {@code len}.
     *
     * @param len array length
     * @param off first element
     * @param n   number of elements
     * @throws IllegalArgumentException if {@code off < 0}, {@code n < 0} or {@code off+n > len}
     */
    static void range(int len, int off, int n) {
        if (off < 0 || n < 0 || (long) off + n > len) {
            throw new IllegalArgumentException(
                    "range [off=" + off + ", n=" + n + ") outside array of length " + len);
        }
    }
}
