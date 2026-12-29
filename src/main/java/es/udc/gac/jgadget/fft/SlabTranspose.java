// SPDX-License-Identifier: GPL-3.0-or-later
// Data movement follows FFTW 2.1.5 (mpi/transpose_mpi.c), (c) MIT.
package es.udc.gac.jgadget.fft;

import es.udc.gac.jgadget.comm.Communicator;

/**
 * Distributed transposition of the two leading indices of an {@code nx * ny} grid of elements
 * ({@code elemDoubles} doubles each), between the x-slab and the y-slab distributions of
 * {@link SlabLayout}.
 *
 * <p>In the x-slab form the element {@code (xl, y)} of a process lives at element index
 * {@code xl * ny + y} ({@code xl} local to the process); in the y-slab form the element
 * {@code (yl, x)} lives at {@code yl * nx + x}. {@link #forward} goes from the first form to the
 * second and {@link #backward} is its exact inverse. Both work in place on {@code data} with a
 * {@code work} array of caller-owned scratch ({@code data} and {@code work} must be distinct arrays)
 * and do not allocate: the receive buffer belongs to the instance and is allocated once in the
 * constructor. With one process the own block is read straight from the packed area and the
 * receive buffer is empty.
 *
 * <p>Every process executes all {@code np} exchange steps (step {@code k} sends to
 * {@code (rank + k) % np} and receives from {@code (rank - k + np) % np}), including processes
 * whose blocks are empty, so no process is left waiting when {@code np > n} or {@code np} does not
 * divide the sizes. Not thread-safe; one instance per process.
 */
public final class SlabTranspose {

    /** Message tag of the exchange steps. */
    static final int TAG = 0x5F54;

    private final Communicator comm;
    private final int nx;
    private final int ny;
    private final int elem;
    private final double[] recv;

    /**
     * Creates a transposition for an {@code nx * ny} grid.
     *
     * @param c communicator of the process group holding the slabs
     * @param nx grid size along x, at least 1
     * @param ny grid size along y, at least 1
     * @param elemDoubles doubles per element, at least 1
     */
    public SlabTranspose(Communicator c, int nx, int ny, int elemDoubles) {
        if (nx < 1 || ny < 1 || elemDoubles < 1) {
            throw new IllegalArgumentException(
                    "nx, ny and elemDoubles must be at least 1: " + nx + ", " + ny + ", " + elemDoubles);
        }
        this.comm = c;
        this.nx = nx;
        this.ny = ny;
        this.elem = elemDoubles;
        int np = c.size();
        // Step k = 0 (the own block) never uses the receive buffer, so np = 1 needs none.
        this.recv = new double[np == 1 ? 0 : Math.multiplyExact(Math.multiplyExact(
                SlabLayout.blockSize(nx, np), SlabLayout.blockSize(ny, np)), elemDoubles)];
    }

    /**
     * Minimum length of the {@code data} and {@code work} arguments for this process:
     * {@code max(1, max(local_nx * ny, nx * local_ny)) * elemDoubles}.
     *
     * @return the required length in doubles
     */
    int requiredDoubles() {
        int np = comm.size();
        int lnx = SlabLayout.range(nx, comm.rank(), np).local();
        int lny = SlabLayout.range(ny, comm.rank(), np).local();
        long planes = Math.max(1L, Math.max((long) lnx * ny, (long) nx * lny));
        return Math.toIntExact(planes * elem);
    }

    /**
     * Transposes from x-slabs {@code [xl][y]} to y-slabs {@code [yl][x]}; the result is left in
     * {@code data}.
     *
     * @param data the slab, of at least {@link #requiredDoubles()} doubles
     * @param work scratch, of at least {@link #requiredDoubles()} doubles; its contents are lost
     * @throws IllegalArgumentException if an array is too short or {@code data == work}
     */
    public void forward(double[] data, double[] work) {
        transpose(data, work, nx, ny);
    }

    /**
     * Inverse of {@link #forward}: from y-slabs {@code [yl][x]} back to x-slabs {@code [xl][y]}.
     *
     * @param data the slab, of at least {@link #requiredDoubles()} doubles
     * @param work scratch, of at least {@link #requiredDoubles()} doubles; its contents are lost
     * @throws IllegalArgumentException if an array is too short or {@code data == work}
     */
    public void backward(double[] data, double[] work) {
        transpose(data, work, ny, nx);
    }

    /**
     * Moves the data from a distribution over {@code n1} (layout {@code [l1][n2]}) to a distribution
     * over {@code n2} (layout {@code [l2][n1]}).
     */
    private void transpose(double[] data, double[] work, int n1, int n2) {
        if (data == work) {
            throw new IllegalArgumentException("data and work must be distinct arrays");
        }
        int need = requiredDoubles();
        if (data.length < need || work.length < need) {
            throw new IllegalArgumentException("data and work need at least " + need + " doubles, got "
                    + data.length + " and " + work.length);
        }
        int np = comm.size();
        int rank = comm.rank();
        SlabLayout.Range mine1 = SlabLayout.range(n1, rank, np);
        SlabLayout.Range mine2 = SlabLayout.range(n2, rank, np);
        int local1 = mine1.local();

        // Pack: the block for process s holds the local n1 planes times the n2 range of s, as
        // [l1][j]. Blocks are contiguous and in destination order, so the block of s starts at
        // local1 * start2(s) elements (n2 ranges are consecutive and empty ones have start 0).
        for (int s = 0; s < np; s++) {
            SlabLayout.Range r2 = SlabLayout.range(n2, s, np);
            int base = local1 * r2.start() * elem;
            for (int l1 = 0; l1 < local1; l1++) {
                System.arraycopy(data, (l1 * n2 + r2.start()) * elem, work,
                        base + l1 * r2.local() * elem, r2.local() * elem);
            }
        }

        for (int k = 0; k < np; k++) {
            int dest = (rank + k) % np;
            int src = (rank - k + np) % np;
            SlabLayout.Range d2 = SlabLayout.range(n2, dest, np);
            SlabLayout.Range s1 = SlabLayout.range(n1, src, np);
            int sendCount = local1 * d2.local() * elem;
            int recvCount = s1.local() * mine2.local() * elem;
            double[] buf;
            int off;
            if (k == 0) {
                // own block: no message needed, read it straight from the packed area
                buf = work;
                off = local1 * d2.start() * elem;
            } else {
                int got = comm.sendrecv(work, local1 * d2.start() * elem, sendCount, dest, TAG,
                        recv, 0, recvCount, src, TAG);
                if (got != recvCount) {
                    throw new IllegalStateException("transpose step " + k + ": received " + got
                            + " doubles from rank " + src + ", expected " + recvCount);
                }
                buf = recv;
                off = 0;
            }
            // Unpack: block from src is [l1 of src][l2], destination layout is [l2][n1].
            int l2n = mine2.local();
            for (int a = 0; a < s1.local(); a++) {
                for (int b = 0; b < l2n; b++) {
                    System.arraycopy(buf, off + (a * l2n + b) * elem, data,
                            (b * n1 + s1.start() + a) * elem, elem);
                }
            }
        }
    }
}
