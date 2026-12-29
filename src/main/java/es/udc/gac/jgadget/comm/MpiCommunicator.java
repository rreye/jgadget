// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import mpi.Intracomm;
import mpi.MPI;
import mpi.Op;
import mpi.Status;

/**
 * {@link Communicator} backed by an mpiJava 1.2 implementation (FastMPJ, MPJ Express) over
 * {@code MPI.COMM_WORLD}. This is the only class that imports {@code mpi.*}.
 *
 * <p>Obtain an instance with {@link #init(String[])} and release the runtime with
 * {@link #finish()}. Use {@link #available()} to test whether the mpiJava classes are on the
 * class path before touching this class otherwise.
 *
 * <p>Note: failures are caught as {@code Exception} rather than {@code mpi.MPIException} on
 * purpose, so that the JVM verifier does not need the mpi classes just to link this class and
 * {@link #available()} stays callable without mpiJava on the class path.
 */
public final class MpiCommunicator implements Communicator {

    private final Intracomm comm;
    private final int rank;
    private final int size;
    private final String[] args;

    private MpiCommunicator(Intracomm comm, int rank, int size, String[] args) {
        this.comm = comm;
        this.rank = rank;
        this.size = size;
        this.args = args;
    }

    /**
     * Returns whether the mpiJava classes can be loaded. Never throws; returns {@code false}
     * when they are missing from the class path.
     */
    public static boolean available() {
        try {
            Class.forName("mpi.MPI", false, MpiCommunicator.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    /**
     * Initialises the MPI runtime ({@code MPI.Init}) and returns the world communicator. Outside an MPI launcher
     * the runtime may fail with an {@link Error} (FastMPJ throws {@code NoClassDefFoundError} when started with
     * plain {@code java}), which is not wrapped.
     */
    public static MpiCommunicator init(String[] args) {
        try {
            String[] rest = MPI.Init(args);
            Intracomm world = MPI.COMM_WORLD;
            return new MpiCommunicator(world, world.Rank(), world.Size(), rest != null ? rest.clone() : args.clone());
        } catch (Exception e) {
            throw new CommException("MPI.Init failed", e);
        }
    }

    /**
     * The program arguments without the MPI-specific ones: what {@code MPI.Init} returned (mpiJava 1.2), or the
     * arguments given to {@link #init(String[])} if it returned {@code null}.
     */
    public String[] args() {
        return args.clone();
    }

    /** Shuts the MPI runtime down ({@code MPI.Finalize}). */
    public void finish() {
        try {
            MPI.Finalize();
        } catch (Exception e) {
            throw new CommException("MPI.Finalize failed", e);
        }
    }

    @Override
    public int rank() {
        return rank;
    }

    @Override
    public int size() {
        return size;
    }

    @Override
    public void barrier() {
        try {
            comm.Barrier();
        } catch (Exception e) {
            throw fail("barrier", e);
        }
    }

    @Override
    public double wtime() {
        return MPI.Wtime();
    }

    @Override
    public void abort(int code) {
        try {
            comm.Abort(code);
        } catch (Exception e) {
            throw fail("abort", e);
        }
        throw new CommException("MPI abort returned");
    }

    @Override
    public void bcast(byte[] b, int off, int n, int root) {
        checkRange(b.length, off, n);
        checkRank(root);
        try {
            comm.Bcast(b, off, n, MPI.BYTE, root);
        } catch (Exception e) {
            throw fail("bcast", e);
        }
    }

    @Override
    public void bcast(int[] b, int off, int n, int root) {
        checkRange(b.length, off, n);
        checkRank(root);
        try {
            comm.Bcast(b, off, n, MPI.INT, root);
        } catch (Exception e) {
            throw fail("bcast", e);
        }
    }

    @Override
    public void bcast(double[] b, int off, int n, int root) {
        checkRange(b.length, off, n);
        checkRank(root);
        try {
            comm.Bcast(b, off, n, MPI.DOUBLE, root);
        } catch (Exception e) {
            throw fail("bcast", e);
        }
    }

    @Override
    public void allreduce(int[] in, int[] out, int n, ReduceOp op) {
        checkReduce(in, in.length, out, out.length, n);
        try {
            comm.Allreduce(in, 0, out, 0, n, MPI.INT, op(op));
        } catch (Exception e) {
            throw fail("allreduce", e);
        }
    }

    @Override
    public void allreduce(long[] in, long[] out, int n, ReduceOp op) {
        checkReduce(in, in.length, out, out.length, n);
        try {
            comm.Allreduce(in, 0, out, 0, n, MPI.LONG, op(op));
        } catch (Exception e) {
            throw fail("allreduce", e);
        }
    }

    @Override
    public void allreduce(double[] in, double[] out, int n, ReduceOp op) {
        checkReduce(in, in.length, out, out.length, n);
        try {
            comm.Allreduce(in, 0, out, 0, n, MPI.DOUBLE, op(op));
        } catch (Exception e) {
            throw fail("allreduce", e);
        }
    }

    /**
     * {@inheritDoc}
     *
     * <p>As in MPI, {@code out} is only significant (and only checked) at {@code root}; {@code in} is checked
     * on every rank. Like {@link #gather}, {@code out} is passed to MPI unchanged on non-root ranks.
     */
    @Override
    public void reduce(double[] in, double[] out, int n, ReduceOp op, int root) {
        checkRank(root);
        checkRange(in.length, 0, n);
        if (rank == root) {
            checkReduce(in, in.length, out, out.length, n);
        }
        try {
            comm.Reduce(in, 0, out, 0, n, MPI.DOUBLE, op(op), root);
        } catch (Exception e) {
            throw fail("reduce", e);
        }
    }

    @Override
    public void reduce(int[] in, int[] out, int n, ReduceOp op, int root) {
        checkRank(root);
        checkRange(in.length, 0, n);
        if (rank == root) {
            checkReduce(in, in.length, out, out.length, n);
        }
        try {
            comm.Reduce(in, 0, out, 0, n, MPI.INT, op(op), root);
        } catch (Exception e) {
            throw fail("reduce", e);
        }
    }

    @Override
    public void gather(int[] in, int n, int[] out, int root) {
        checkRange(in.length, 0, n);
        checkRank(root);
        if (rank == root && out.length < (long) n * size) {
            throw new IllegalArgumentException("out too short for gather");
        }
        try {
            comm.Gather(in, 0, n, MPI.INT, out, 0, n, MPI.INT, root);
        } catch (Exception e) {
            throw fail("gather", e);
        }
    }

    @Override
    public void gather(double[] in, int n, double[] out, int root) {
        checkRange(in.length, 0, n);
        checkRank(root);
        if (rank == root && out.length < (long) n * size) {
            throw new IllegalArgumentException("out too short for gather");
        }
        try {
            comm.Gather(in, 0, n, MPI.DOUBLE, out, 0, n, MPI.DOUBLE, root);
        } catch (Exception e) {
            throw fail("gather", e);
        }
    }

    @Override
    public void allgather(int[] in, int n, int[] out) {
        checkRange(in.length, 0, n);
        if (out.length < (long) n * size) {
            throw new IllegalArgumentException("out too short for allgather");
        }
        try {
            comm.Allgather(in, 0, n, MPI.INT, out, 0, n, MPI.INT);
        } catch (Exception e) {
            throw fail("allgather", e);
        }
    }

    @Override
    public void allgatherv(byte[] in, int n, byte[] out, int[] counts, int[] displs) {
        if (counts.length < size || displs.length < size) {
            throw new IllegalArgumentException("counts/displs shorter than size");
        }
        if (counts[rank] != n) {
            throw new IllegalArgumentException("counts[" + rank + "]=" + counts[rank] + " != n=" + n);
        }
        checkRange(in.length, 0, n);
        for (int r = 0; r < size; r++) {
            checkRange(out.length, displs[r], counts[r]);
        }
        try {
            comm.Allgatherv(in, 0, n, MPI.BYTE, out, 0, counts, displs, MPI.BYTE);
        } catch (Exception e) {
            throw fail("allgatherv", e);
        }
    }

    @Override
    public void send(byte[] b, int off, int n, int dest, int tag) {
        checkRange(b.length, off, n);
        checkRank(dest);
        try {
            comm.Send(b, off, n, MPI.BYTE, dest, tag);
        } catch (Exception e) {
            throw fail("send", e);
        }
    }

    @Override
    public void ssend(byte[] b, int off, int n, int dest, int tag) {
        checkRange(b.length, off, n);
        checkRank(dest);
        try {
            comm.Ssend(b, off, n, MPI.BYTE, dest, tag);
        } catch (Exception e) {
            throw fail("ssend", e);
        }
    }

    @Override
    public int recv(byte[] b, int off, int max, int src, int tag) {
        checkRange(b.length, off, max);
        checkRank(src);
        try {
            Status st = comm.Recv(b, off, max, MPI.BYTE, src, tag);
            return st.Get_count(MPI.BYTE);
        } catch (Exception e) {
            throw fail("recv", e);
        }
    }

    @Override
    public int sendrecv(byte[] s, int soff, int sn, int dest, int stag,
                        byte[] r, int roff, int rmax, int src, int rtag) {
        checkRange(s.length, soff, sn);
        checkRange(r.length, roff, rmax);
        checkRank(dest);
        checkRank(src);
        try {
            Status st = comm.Sendrecv(s, soff, sn, MPI.BYTE, dest, stag, r, roff, rmax, MPI.BYTE, src, rtag);
            return st.Get_count(MPI.BYTE);
        } catch (Exception e) {
            throw fail("sendrecv", e);
        }
    }

    @Override
    public int sendrecv(double[] s, int soff, int sn, int dest, int stag,
                        double[] r, int roff, int rmax, int src, int rtag) {
        checkRange(s.length, soff, sn);
        checkRange(r.length, roff, rmax);
        checkRank(dest);
        checkRank(src);
        try {
            Status st = comm.Sendrecv(s, soff, sn, MPI.DOUBLE, dest, stag, r, roff, rmax, MPI.DOUBLE, src, rtag);
            return st.Get_count(MPI.DOUBLE);
        } catch (Exception e) {
            throw fail("sendrecv", e);
        }
    }

    private static Op op(ReduceOp op) {
        switch (op) {
            case SUM:
                return MPI.SUM;
            case MIN:
                return MPI.MIN;
            case MAX:
                return MPI.MAX;
            default:
                throw new IllegalArgumentException("unsupported reduce op " + op);
        }
    }

    private static CommException fail(String what, Exception e) {
        return new CommException("MPI " + what + " failed: " + e.getMessage(), e);
    }

    private void checkRank(int r) {
        if (r < 0 || r >= size) {
            throw new IllegalArgumentException("rank " + r + " outside [0, " + size + ")");
        }
    }

    private static void checkRange(int length, int off, int n) {
        if (off < 0 || n < 0 || (long) off + n > length) {
            throw new IllegalArgumentException("range [" + off + ", " + off + "+" + n + ") outside array of " + length);
        }
    }

    private static void checkReduce(Object in, int inLen, Object out, int outLen, int n) {
        if (in == out) {
            throw new IllegalArgumentException("in and out must be distinct arrays");
        }
        checkRange(inLen, 0, n);
        checkRange(outLen, 0, n);
    }
}
