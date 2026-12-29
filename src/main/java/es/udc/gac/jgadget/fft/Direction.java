// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

/**
 * Direction of an {@link Rfftw3dMpi} plan, as FFTW2's {@code FFTW_REAL_TO_COMPLEX} and
 * {@code FFTW_COMPLEX_TO_REAL}.
 */
public enum Direction {
    /** Forward real-to-complex transform, sign {@code exp(-i...)}. */
    REAL_TO_COMPLEX,
    /** Inverse complex-to-real transform, sign {@code exp(+i...)}, unnormalised. */
    COMPLEX_TO_REAL
}
