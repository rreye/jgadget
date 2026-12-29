// SPDX-License-Identifier: GPL-3.0-or-later
// Slab distribution follows FFTW 2.1.5 (mpi/transpose_mpi.c, rfftwnd_mpi.c), (c) MIT.
package es.udc.gac.jgadget.fft;

/**
 * Slab distribution of an {@code n}-plane index space over {@code np} processes, as done by
 * FFTW 2.1.5 {@code transpose_mpi_get_local_size}.
 *
 * <p>Every process but possibly the last one holding a slab owns {@link #blockSize} consecutive
 * planes; the last one owns the remainder, and any further process owns nothing. The same rule is
 * applied to the x and y dimensions of a transform. Only static methods; no state.
 */
public final class SlabLayout {

    /**
     * Slab of one process.
     *
     * @param local number of planes owned (0 for a process without slab)
     * @param start index of the first owned plane (0 for a process without slab)
     */
    public record Range(int local, int start) {
    }

    private SlabLayout() {
    }

    /**
     * Number of planes of a full slab: {@code ceil(n / np)}.
     *
     * @param n number of planes, at least 1
     * @param np number of processes, at least 1
     * @return the block size
     */
    public static int blockSize(int n, int np) {
        requirePositive(n, "n");
        requirePositive(np, "np");
        return (n + np - 1) / np;
    }

    /**
     * Slab owned by a process.
     *
     * @param n number of planes, at least 1
     * @param rank process rank, in {@code [0, np)}
     * @param np number of processes, at least 1
     * @return the local count and the start index; {@code (0, 0)} for a process without slab
     */
    public static Range range(int n, int rank, int np) {
        int block = blockSize(n, np);
        requireRank(rank, np);
        int start = rank * block;
        if (start >= n) {
            return new Range(0, 0);
        }
        return new Range(Math.min(block, n - start), start);
    }

    /**
     * Process that owns a given plane.
     *
     * @param index plane index, in {@code [0, n)}
     * @param n number of planes, at least 1
     * @param np number of processes, at least 1
     * @return the owner rank
     */
    public static int owner(int index, int n, int np) {
        int block = blockSize(n, np);
        if (index < 0 || index >= n) {
            throw new IllegalArgumentException("index " + index + " outside [0, " + n + ")");
        }
        return index / block;
    }

    /**
     * Number of doubles FFTW 2.1.5 {@code rfftwnd_mpi_local_sizes} reports as {@code
     * total_local_size} for a process of an {@code nx * ny * nz} real transform:
     * {@code 2 * (nz/2 + 1) * max(1, max(local_nx * ny, nx * local_ny))}. A process without slab
     * still reports a non-zero size.
     *
     * @param nx transform size along x, at least 1
     * @param ny transform size along y, at least 1
     * @param nz transform size along z (the real dimension), at least 1
     * @param rank process rank, in {@code [0, np)}
     * @param np number of processes, at least 1
     * @return the storage size in doubles
     */
    public static int storageDoubles(int nx, int ny, int nz, int rank, int np) {
        requirePositive(nz, "nz");
        int localNx = range(nx, rank, np).local();
        int localNy = range(ny, rank, np).local();
        long planes = Math.max(1L, Math.max((long) localNx * ny, (long) nx * localNy));
        return Math.toIntExact(2L * (nz / 2 + 1) * planes);
    }

    private static void requirePositive(int value, String name) {
        if (value < 1) {
            throw new IllegalArgumentException(name + " must be at least 1: " + value);
        }
    }

    private static void requireRank(int rank, int np) {
        if (rank < 0 || rank >= np) {
            throw new IllegalArgumentException("rank " + rank + " outside [0, " + np + ")");
        }
    }
}
