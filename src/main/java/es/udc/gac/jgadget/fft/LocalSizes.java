// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

/**
 * Local part of a distributed 3D real transform, as returned by FFTW 2.1.5
 * {@code rfftwnd_mpi_local_sizes}.
 *
 * @param localNx number of x planes of the input slab of this process (0 if none)
 * @param localXStart first x plane of the input slab (0 if none)
 * @param localNyAfterTranspose number of y planes of the transposed output slab (0 if none)
 * @param localYStartAfterTranspose first y plane of the transposed output slab (0 if none)
 * @param totalLocalSize doubles the data and work arrays need on this process (never 0)
 */
public record LocalSizes(int localNx, int localXStart, int localNyAfterTranspose,
        int localYStartAfterTranspose, int totalLocalSize) {
}
