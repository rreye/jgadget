// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

/**
 * In-place complex one-dimensional discrete Fourier transform of a fixed length, applied to a
 * strided line of an interleaved (re, im) {@code double} array.
 *
 * <p>Implementations must not allocate in {@link #transform} and must be safe to share between
 * threads (read-only state after construction).
 */
public interface Fft1d {

    /**
     * Number of complex elements transformed by one call.
     *
     * @return the transform length
     */
    int length();

    /**
     * Transforms {@link #length()} complex elements in place, without normalisation. Element
     * {@code j} lives at complex position {@code off + j * stride}: its real part is
     * {@code a[2 * (off + j * stride)]} and its imaginary part the next double. No other element
     * of {@code a} is read or written.
     *
     * @param a interleaved complex data
     * @param off complex position of element 0
     * @param stride distance between consecutive elements, in complex positions
     * @param forward {@code true} for the kernel {@code exp(-i ...)}, {@code false} for
     *     {@code exp(+i ...)}
     */
    void transform(double[] a, int off, int stride, boolean forward);
}
