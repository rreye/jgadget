// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/**
 * Thin message-passing abstraction in the style of mpiJava 1.2, restricted to Java arrays.
 *
 * <p>All data-carrying methods take an explicit offset and count. Invalid ranges raise
 * {@link IllegalArgumentException}; protocol or transport failures raise {@link CommException}.
 * Collective methods must be called by every rank in the same order.
 *
 * <p>For {@code allreduce} and {@code reduce}, {@code in} and {@code out} must be distinct arrays:
 * there is no equivalent of {@code MPI_IN_PLACE}. Backends may reject aliased buffers.
 */
public interface Communicator {

    /** Returns the rank of the calling process, in {@code [0, size())}. */
    int rank();

    /** Returns the number of processes. */
    int size();

    /** Blocks until every rank has entered the barrier. */
    void barrier();

    /** Returns the elapsed wall-clock time in seconds from an arbitrary fixed origin. */
    double wtime();

    /**
     * Terminates the whole computation.
     *
     * @param code exit code
     */
    void abort(int code);

    /** Broadcasts {@code n} bytes from {@code root}; the other ranks receive into {@code b[off..]}. */
    void bcast(byte[] b, int off, int n, int root);

    /** Broadcasts {@code n} ints from {@code root}. */
    void bcast(int[] b, int off, int n, int root);

    /** Broadcasts {@code n} doubles from {@code root}. */
    void bcast(double[] b, int off, int n, int root);

    /**
     * Element-wise reduction of {@code n} ints whose result is delivered to all ranks;
     * {@code in} and {@code out} must be distinct arrays.
     */
    void allreduce(int[] in, int[] out, int n, ReduceOp op);

    /**
     * Element-wise reduction of {@code n} longs whose result is delivered to all ranks;
     * {@code in} and {@code out} must be distinct arrays.
     */
    void allreduce(long[] in, long[] out, int n, ReduceOp op);

    /**
     * Element-wise reduction of {@code n} doubles whose result is delivered to all ranks;
     * {@code in} and {@code out} must be distinct arrays.
     */
    void allreduce(double[] in, double[] out, int n, ReduceOp op);

    /**
     * Element-wise reduction of {@code n} doubles whose result is delivered to {@code root} only;
     * {@code in} and {@code out} must be distinct arrays.
     */
    void reduce(double[] in, double[] out, int n, ReduceOp op, int root);

    /**
     * Gathers {@code n} ints from every rank into {@code out} in rank order
     * ({@code out.length >= n*size()}).
     */
    void allgather(int[] in, int n, int[] out);

    /**
     * Gathers {@code n} ints from every rank into {@code out} on {@code root} in rank order. Only on
     * {@code root} must {@code out.length >= n*size()}; other ranks may pass any array, which is not written.
     */
    void gather(int[] in, int n, int[] out, int root);

    /** As {@link #gather(int[], int, int[], int)} for doubles. */
    void gather(double[] in, int n, double[] out, int root);

    /**
     * Element-wise reduction of {@code n} ints whose result is delivered to {@code root} only;
     * {@code in} and {@code out} must be distinct arrays and {@code out} is only written on {@code root}.
     */
    void reduce(int[] in, int[] out, int n, ReduceOp op, int root);

    /**
     * Gathers a variable number of bytes from every rank. Rank {@code r} contributes
     * {@code n} bytes (which must equal {@code counts[r]}) and they land at
     * {@code out[displs[r]..displs[r]+counts[r])}. Counts and displacements are in bytes.
     */
    void allgatherv(byte[] in, int n, byte[] out, int[] counts, int[] displs);

    /** Standard-mode blocking send of {@code n} bytes. */
    void send(byte[] b, int off, int n, int dest, int tag);

    /** Synchronous-mode blocking send of {@code n} bytes. */
    void ssend(byte[] b, int off, int n, int dest, int tag);

    /**
     * Blocking receive of at most {@code max} bytes.
     *
     * @return the number of bytes actually received
     */
    int recv(byte[] b, int off, int max, int src, int tag);

    /**
     * Simultaneous send and receive that cannot deadlock against a matching peer.
     *
     * @return the number of bytes actually received
     */
    int sendrecv(byte[] s, int soff, int sn, int dest, int stag,
                 byte[] r, int roff, int rmax, int src, int rtag);

    /**
     * As {@link #sendrecv(byte[], int, int, int, int, byte[], int, int, int, int)} for doubles;
     * counts are in doubles. The default implementation goes through the byte variant (little-endian
     * encoding through {@link ByteView}), so backends need not override it.
     *
     * @return the number of doubles actually received
     */
    default int sendrecv(double[] s, int soff, int sn, int dest, int stag,
                         double[] r, int roff, int rmax, int src, int rtag) {
        Checks.range(s.length, soff, sn);
        Checks.range(r.length, roff, rmax);
        byte[] sb = new byte[Math.multiplyExact(sn, Double.BYTES)];
        for (int i = 0; i < sn; i++) {
            ByteView.putDouble(sb, i * Double.BYTES, s[soff + i]);
        }
        byte[] rb = new byte[Math.multiplyExact(rmax, Double.BYTES)];
        int got = sendrecv(sb, 0, sb.length, dest, stag, rb, 0, rb.length, src, rtag);
        if (got % Double.BYTES != 0) {
            throw new CommException("sendrecv of doubles received " + got + " bytes, not a multiple of 8");
        }
        int n = got / Double.BYTES;
        for (int i = 0; i < n; i++) {
            r[roff + i] = ByteView.getDouble(rb, i * Double.BYTES);
        }
        return n;
    }
}
