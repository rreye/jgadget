// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/**
 * Single-process {@link Communicator}: {@code size()==1}, {@code rank()==0}; collectives copy.
 *
 * <p>Backend-specific behaviour: {@link #abort} throws {@link CommException} instead of
 * terminating the JVM; {@code send}, {@code ssend} and {@code recv} to or from self throw
 * {@link CommException} (they could never complete); {@code sendrecv} to self with equal tags
 * copies the data; {@code allreduce} and {@code reduce} do not reject {@code in == out}.
 */
public final class SerialCommunicator implements Communicator {

    private static final long T0 = System.nanoTime();

    @Override
    public int rank() {
        return 0;
    }

    @Override
    public int size() {
        return 1;
    }

    @Override
    public void barrier() {
        // single rank: nothing to wait for
    }

    @Override
    public double wtime() {
        return (System.nanoTime() - T0) * 1e-9;
    }

    @Override
    public void abort(int code) {
        throw new CommException("abort(" + code + ")");
    }

    private static void root(int root) {
        if (root != 0) {
            throw new IllegalArgumentException("root " + root + " outside [0, 1)");
        }
    }

    @Override
    public void bcast(byte[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        root(root);
    }

    @Override
    public void bcast(int[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        root(root);
    }

    @Override
    public void bcast(double[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        root(root);
    }

    @Override
    public void allreduce(int[] in, int[] out, int n, ReduceOp op) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void allreduce(long[] in, long[] out, int n, ReduceOp op) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void allreduce(double[] in, double[] out, int n, ReduceOp op) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void reduce(double[] in, double[] out, int n, ReduceOp op, int root) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        root(root);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void gather(int[] in, int n, int[] out, int root) {
        Checks.range(in.length, 0, n);
        root(root);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void gather(double[] in, int n, double[] out, int root) {
        Checks.range(in.length, 0, n);
        root(root);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void reduce(int[] in, int[] out, int n, ReduceOp op, int root) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        root(root);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void allgather(int[] in, int n, int[] out) {
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        System.arraycopy(in, 0, out, 0, n);
    }

    @Override
    public void allgatherv(byte[] in, int n, byte[] out, int[] counts, int[] displs) {
        Checks.range(in.length, 0, n);
        if (counts.length < 1 || displs.length < 1) {
            throw new IllegalArgumentException("counts/displs shorter than size");
        }
        if (counts[0] != n) {
            throw new IllegalArgumentException("counts[0]=" + counts[0] + " != n=" + n);
        }
        Checks.range(out.length, displs[0], n);
        System.arraycopy(in, 0, out, displs[0], n);
    }

    @Override
    public void send(byte[] b, int off, int n, int dest, int tag) {
        Checks.range(b.length, off, n);
        throw new CommException("send to self (rank 0) would never be received");
    }

    @Override
    public void ssend(byte[] b, int off, int n, int dest, int tag) {
        send(b, off, n, dest, tag);
    }

    @Override
    public int recv(byte[] b, int off, int max, int src, int tag) {
        Checks.range(b.length, off, max);
        throw new CommException("recv from self (rank 0) would never complete");
    }

    @Override
    public int sendrecv(byte[] s, int soff, int sn, int dest, int stag,
                        byte[] r, int roff, int rmax, int src, int rtag) {
        Checks.range(s.length, soff, sn);
        Checks.range(r.length, roff, rmax);
        if (dest != 0 || src != 0 || stag != rtag) {
            throw new CommException("sendrecv without a matching peer in a serial world");
        }
        if (sn > rmax) {
            throw new CommException("message truncated: " + sn + " > " + rmax);
        }
        System.arraycopy(s, soff, r, roff, sn);
        return sn;
    }
}
