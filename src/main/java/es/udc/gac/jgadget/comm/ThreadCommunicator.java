// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

/**
 * {@link Communicator} whose ranks are threads of a single JVM. It is a test and development
 * harness only, never a benchmark backend, and it is deliberately no more permissive than MPI:
 *
 * <ul>
 *   <li>{@code send} is eager (returns at once) up to {@value #EAGER_LIMIT} bytes and above
 *       that waits for the matching receive, like {@code ssend} (a rendezvous);</li>
 *   <li>messages between a pair of ranks with the same tag are received in send order;</li>
 *   <li>receiving a message longer than the buffer is an error (MPI truncation);</li>
 *   <li>collectives check that every rank called the same collective with the same arguments;</li>
 *   <li>{@code allreduce}/{@code reduce} reject {@code in == out};</li>
 *   <li>messages still unreceived when every rank has finished are an error.</li>
 * </ul>
 *
 * <p>The first failure of any rank (an exception, an {@link #abort} or a detected deadlock)
 * aborts the world: ranks blocked in, or later entering, a communication call throw
 * {@link CommException}, and their threads are interrupted. A deadlock is declared when every
 * unfinished rank has been blocked, with nothing it waits for available, for the deadlock
 * timeout; a rank that is computing is never considered deadlocked.
 */
public final class ThreadCommunicator implements Communicator {

    /** Largest {@code send} that completes without a matching receive, in bytes. */
    public static final int EAGER_LIMIT = 64 * 1024;

    /** Deadlock timeout of {@link #run(int, RankBody)} and {@link #map}. */
    public static final Duration DEFAULT_DEADLOCK_TIMEOUT = Duration.ofSeconds(60);

    /** Body executed once per rank. */
    @FunctionalInterface
    public interface RankBody {
        /**
         * Runs the code of one rank.
         *
         * @param c communicator of this rank
         * @throws Exception any failure, which aborts the whole world
         */
        void run(Communicator c) throws Exception;
    }

    /**
     * Function executed once per rank whose results are collected in rank order.
     *
     * @param <T> result type
     */
    @FunctionalInterface
    public interface RankFunction<T> {
        /**
         * Runs the code of one rank.
         *
         * @param c communicator of this rank
         * @return the result of this rank
         * @throws Exception any failure, which aborts the whole world
         */
        T apply(Communicator c) throws Exception;
    }

    /**
     * Runs {@code body} on {@code np} ranks with the default deadlock timeout.
     *
     * @param np   number of ranks, at least 1
     * @param body code of every rank
     * @throws CommException with the first failure as cause, or describing a deadlock
     */
    public static void run(int np, RankBody body) {
        run(np, DEFAULT_DEADLOCK_TIMEOUT, body);
    }

    /**
     * Runs {@code body} on {@code np} ranks.
     *
     * @param np              number of ranks, at least 1
     * @param deadlockTimeout how long every unfinished rank may stay blocked before a deadlock
     *                        is declared; must be positive
     * @param body            code of every rank
     * @throws CommException with the first failure as cause, or describing a deadlock
     */
    public static void run(int np, Duration deadlockTimeout, RankBody body) {
        Objects.requireNonNull(body, "body");
        launch(np, deadlockTimeout, c -> {
            body.run(c);
            return null;
        });
    }

    /**
     * Runs {@code f} on {@code np} ranks with the default deadlock timeout.
     *
     * @param <T> result type
     * @param np  number of ranks, at least 1
     * @param f   code of every rank
     * @return the results in rank order (unmodifiable, may contain {@code null})
     * @throws CommException with the first failure as cause, or describing a deadlock
     */
    public static <T> List<T> map(int np, RankFunction<T> f) {
        Objects.requireNonNull(f, "f");
        return launch(np, DEFAULT_DEADLOCK_TIMEOUT, f);
    }

    private static <T> List<T> launch(int np, Duration deadlockTimeout, RankFunction<T> f) {
        if (np < 1) {
            throw new IllegalArgumentException("np must be at least 1, got " + np);
        }
        Objects.requireNonNull(deadlockTimeout, "deadlockTimeout");
        if (deadlockTimeout.isZero() || deadlockTimeout.isNegative()) {
            throw new IllegalArgumentException("deadlockTimeout must be positive, got " + deadlockTimeout);
        }
        World w = new World(np, deadlockTimeout);
        Object[] results = new Object[np];
        Thread[] threads = new Thread[np];
        for (int r = 0; r < np; r++) {
            int rank = r;
            threads[r] = new Thread(() -> {
                Throwable failure = null;
                try {
                    results[rank] = f.apply(new ThreadCommunicator(w, rank));
                } catch (Throwable t) { // Errors included: every failure must abort the world
                    failure = t;
                }
                w.finish(rank, failure);
            }, "ThreadCommunicator-rank-" + r);
            threads[r].setDaemon(true);
        }
        w.threads = threads;
        for (Thread t : threads) {
            t.start();
        }
        boolean interrupted = w.watch();
        for (Thread t : threads) {
            while (true) {
                try {
                    t.join();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
        w.throwIfFailed();
        @SuppressWarnings("unchecked")
        List<T> list = (List<T>) Collections.unmodifiableList(Arrays.asList(results));
        return list;
    }

    /** One message in flight. */
    private static final class Message {
        final int tag;
        final byte[] data;
        /** Set (under the world lock) when a receive has taken the message. */
        boolean matched;

        Message(int tag, byte[] data) {
            this.tag = tag;
            this.data = data;
        }
    }

    /** State shared by all ranks. Every mutable field is guarded by {@link #lock}. */
    private static final class World {
        final int np;
        final Duration timeout;
        final long timeoutNanos;
        final long t0 = System.nanoTime();
        final ReentrantLock lock = new ReentrantLock();
        /** Signalled (signalAll) on every state change. */
        final Condition changed = lock.newCondition();
        /** Mailboxes indexed by {@code src * np + dest}, in send order. */
        final List<ArrayDeque<Message>> mailboxes;
        /** Description of the operation each rank is blocked in, or {@code null}. */
        final String[] blockedIn;
        /** Wake-up condition of each blocked rank, or {@code null}. */
        final BooleanSupplier[] waitingFor;
        final boolean[] finished;
        int live;
        int blocked;
        /** {@code System.nanoTime()} of the last state change. */
        long lastChange = System.nanoTime();
        Throwable failure;
        String failureMessage;
        /** Rank threads; written once before they start. */
        Thread[] threads;

        // collective exchange area
        final Object[] slots;
        final String[] kinds;
        int arrived;
        long generation;
        Object[] lastSlots;
        String[] lastKinds;

        World(int np, Duration timeout) {
            this.np = np;
            this.timeout = timeout;
            this.timeoutNanos = timeout.toNanos();
            this.mailboxes = new ArrayList<>(np * np);
            for (int k = 0; k < np * np; k++) {
                mailboxes.add(new ArrayDeque<>());
            }
            this.blockedIn = new String[np];
            this.waitingFor = new BooleanSupplier[np];
            this.finished = new boolean[np];
            this.live = np;
            this.slots = new Object[np];
            this.kinds = new String[np];
        }

        ArrayDeque<Message> mailbox(int src, int dest) {
            return mailboxes.get(src * np + dest);
        }

        /** Records a state change and wakes every waiter. Lock held. */
        void touch() {
            lastChange = System.nanoTime();
            changed.signalAll();
        }

        /** Records the first failure and aborts the world. Lock held. */
        void fail(Throwable t, String message) {
            if (failure != null) {
                return;
            }
            failure = t;
            failureMessage = message;
            touch();
            Thread self = Thread.currentThread();
            for (int r = 0; r < np; r++) {
                if (!finished[r] && threads[r] != self) {
                    threads[r].interrupt();
                }
            }
        }

        /** Throws if the world has been aborted. Lock held. */
        void checkAborted(int rank) {
            if (failure != null) {
                throw new CommException("rank " + rank + ": world aborted (" + failureMessage + ")");
            }
        }

        /**
         * Blocks rank {@code rank} until {@code ready} holds. {@code ready} must not change state;
         * the watchdog may evaluate it too. Lock held.
         */
        void await(int rank, String what, BooleanSupplier ready) {
            checkAborted(rank);
            if (ready.getAsBoolean()) {
                return;
            }
            blockedIn[rank] = what;
            waitingFor[rank] = ready;
            blocked++;
            touch();
            try {
                while (true) {
                    checkAborted(rank);
                    if (ready.getAsBoolean()) {
                        return;
                    }
                    try {
                        changed.await();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        checkAborted(rank);
                        throw new CommException("rank " + rank + " interrupted while blocked in " + what, e);
                    }
                }
            } finally {
                blockedIn[rank] = null;
                waitingFor[rank] = null;
                blocked--;
                touch();
            }
        }

        /** Marks a rank as finished, recording its failure if any. */
        void finish(int rank, Throwable t) {
            lock.lock();
            try {
                if (t != null) {
                    fail(t, "rank " + rank + " failed: " + t);
                }
                finished[rank] = true;
                live--;
                touch();
            } finally {
                lock.unlock();
            }
        }

        /**
         * Waits in the launching thread until every rank has finished, declaring a deadlock if
         * all unfinished ranks stay blocked for the timeout.
         *
         * @return whether the launching thread was interrupted
         */
        boolean watch() {
            boolean interrupted = false;
            lock.lock();
            try {
                while (live > 0) {
                    try {
                        if (failure == null && blocked == live && !anyReady()) {
                            long remaining = lastChange + timeoutNanos - System.nanoTime();
                            if (remaining <= 0) {
                                String m = deadlockMessage();
                                fail(new CommException(m), m);
                            } else {
                                changed.awaitNanos(remaining);
                            }
                        } else {
                            changed.await();
                        }
                    } catch (InterruptedException e) {
                        interrupted = true;
                        fail(new CommException("ThreadCommunicator.run interrupted", e),
                                "ThreadCommunicator.run interrupted");
                    }
                }
            } finally {
                lock.unlock();
            }
            return interrupted;
        }

        private boolean anyReady() {
            for (BooleanSupplier s : waitingFor) {
                if (s != null && s.getAsBoolean()) {
                    return true;
                }
            }
            return false;
        }

        private String deadlockMessage() {
            StringBuilder sb = new StringBuilder("deadlock: no rank made progress for ")
                    .append(timeout.toMillis()).append(" ms");
            for (int r = 0; r < np; r++) {
                sb.append("; rank ").append(r);
                if (finished[r]) {
                    sb.append(" finished");
                } else if (blockedIn[r] != null) {
                    sb.append(" blocked in ").append(blockedIn[r]);
                } else {
                    sb.append(" running");
                }
            }
            return sb.toString();
        }

        /** Rethrows the first failure, or reports unreceived messages. Called after all joins. */
        void throwIfFailed() {
            lock.lock();
            try {
                if (failure != null) {
                    throw new CommException(failureMessage, failure);
                }
                for (int s = 0; s < np; s++) {
                    for (int d = 0; d < np; d++) {
                        Message m = mailbox(s, d).peek();
                        if (m != null) {
                            throw new CommException("unreceived message from " + s + " to " + d
                                    + " with tag " + m.tag + " (" + m.data.length + " bytes)");
                        }
                    }
                }
            } finally {
                lock.unlock();
            }
        }
    }

    private final World world;
    private final int rank;

    private ThreadCommunicator(World world, int rank) {
        this.world = world;
        this.rank = rank;
    }

    @Override
    public int rank() {
        return rank;
    }

    @Override
    public int size() {
        return world.np;
    }

    @Override
    public double wtime() {
        return (System.nanoTime() - world.t0) * 1e-9;
    }

    @Override
    public void abort(int code) {
        String m = "rank " + rank + " called abort(" + code + ")";
        CommException e = new CommException(m);
        world.lock.lock();
        try {
            world.fail(e, m);
        } finally {
            world.lock.unlock();
        }
        throw e;
    }

    // ---------------------------------------------------------------- validation

    private void checkRank(String what, int r) {
        if (r < 0 || r >= world.np) {
            throw new IllegalArgumentException(what + " " + r + " outside [0, " + world.np + ")");
        }
    }

    private static void checkTag(int tag) {
        if (tag < 0) {
            throw new IllegalArgumentException("negative tag " + tag);
        }
    }

    private static void checkDistinct(Object in, Object out) {
        if (in == out) {
            throw new IllegalArgumentException("in and out must be distinct arrays");
        }
    }

    // ---------------------------------------------------------------- point to point

    /** Enqueues a copy of the data for {@code dest}. Lock held. */
    private Message post(byte[] b, int off, int n, int dest, int tag) {
        world.checkAborted(rank);
        Message m = new Message(tag, Arrays.copyOfRange(b, off, off + n));
        world.mailbox(rank, dest).add(m);
        world.touch();
        return m;
    }

    private static boolean has(ArrayDeque<Message> box, int tag) {
        for (Message m : box) {
            if (m.tag == tag) {
                return true;
            }
        }
        return false;
    }

    /** Waits for and removes the first message from {@code src} with {@code tag}. Lock held. */
    private Message take(int src, int tag, String what) {
        ArrayDeque<Message> box = world.mailbox(src, rank);
        world.await(rank, what, () -> has(box, tag));
        for (Iterator<Message> it = box.iterator(); it.hasNext();) {
            Message m = it.next();
            if (m.tag == tag) {
                it.remove();
                m.matched = true;
                world.touch();
                return m;
            }
        }
        throw new IllegalStateException("matched message vanished"); // only this rank removes
    }

    private static int deliver(Message m, byte[] b, int off, int max, int src, int tag) {
        if (m.data.length > max) {
            throw new CommException("message truncated: " + m.data.length + " bytes from rank " + src
                    + " with tag " + tag + " into a buffer of " + max);
        }
        System.arraycopy(m.data, 0, b, off, m.data.length);
        return m.data.length;
    }

    @Override
    public void send(byte[] b, int off, int n, int dest, int tag) {
        Checks.range(b.length, off, n);
        checkRank("dest", dest);
        checkTag(tag);
        world.lock.lock();
        try {
            Message m = post(b, off, n, dest, tag);
            if (n > EAGER_LIMIT) {
                world.await(rank, "send(dest=" + dest + ", tag=" + tag + ", n=" + n + ")", () -> m.matched);
            }
        } finally {
            world.lock.unlock();
        }
    }

    @Override
    public void ssend(byte[] b, int off, int n, int dest, int tag) {
        Checks.range(b.length, off, n);
        checkRank("dest", dest);
        checkTag(tag);
        world.lock.lock();
        try {
            Message m = post(b, off, n, dest, tag);
            world.await(rank, "ssend(dest=" + dest + ", tag=" + tag + ", n=" + n + ")", () -> m.matched);
        } finally {
            world.lock.unlock();
        }
    }

    @Override
    public int recv(byte[] b, int off, int max, int src, int tag) {
        Checks.range(b.length, off, max);
        checkRank("src", src);
        checkTag(tag);
        Message m;
        world.lock.lock();
        try {
            m = take(src, tag, "recv(src=" + src + ", tag=" + tag + ")");
        } finally {
            world.lock.unlock();
        }
        return deliver(m, b, off, max, src, tag);
    }

    @Override
    public int sendrecv(byte[] s, int soff, int sn, int dest, int stag,
                        byte[] r, int roff, int rmax, int src, int rtag) {
        Checks.range(s.length, soff, sn);
        Checks.range(r.length, roff, rmax);
        checkRank("dest", dest);
        checkRank("src", src);
        checkTag(stag);
        checkTag(rtag);
        String what = "sendrecv(dest=" + dest + ", stag=" + stag + ", n=" + sn
                + ", src=" + src + ", rtag=" + rtag + ")";
        Message in;
        world.lock.lock();
        try {
            Message out = post(s, soff, sn, dest, stag);
            in = take(src, rtag, what);
            if (sn > EAGER_LIMIT) {
                world.await(rank, what, () -> out.matched);
            }
        } finally {
            world.lock.unlock();
        }
        return deliver(in, r, roff, rmax, src, rtag);
    }

    // ---------------------------------------------------------------- collectives

    /**
     * Deposits {@code payload} (a private copy, or {@code null}) and waits for every rank;
     * returns all deposits in rank order after checking that every rank called {@code kind}.
     */
    private Object[] exchange(String kind, Object payload) {
        Object[] snapshot;
        String[] snapKinds;
        World w = world;
        w.lock.lock();
        try {
            w.checkAborted(rank);
            w.slots[rank] = payload;
            w.kinds[rank] = kind;
            long gen = w.generation;
            if (++w.arrived == w.np) {
                w.lastSlots = w.slots.clone();
                w.lastKinds = w.kinds.clone();
                Arrays.fill(w.slots, null);
                Arrays.fill(w.kinds, null);
                w.arrived = 0;
                w.generation++;
                w.touch();
            } else {
                w.await(rank, kind, () -> w.generation != gen);
            }
            // the next exchange cannot complete before this rank joins it, so these are ours
            snapshot = w.lastSlots;
            snapKinds = w.lastKinds;
        } finally {
            w.lock.unlock();
        }
        for (int k = 0; k < snapKinds.length; k++) {
            if (!kind.equals(snapKinds[k])) {
                throw new CommException("collective mismatch: rank " + rank + " called " + kind
                        + " but rank " + k + " called " + snapKinds[k]);
            }
        }
        return snapshot;
    }

    @Override
    public void barrier() {
        exchange("barrier", null);
    }

    @Override
    public void bcast(byte[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        checkRank("root", root);
        Object[] all = exchange("bcast(byte[], n=" + n + ", root=" + root + ")",
                rank == root ? Arrays.copyOfRange(b, off, off + n) : null);
        if (rank != root) {
            System.arraycopy((byte[]) all[root], 0, b, off, n);
        }
    }

    @Override
    public void bcast(int[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        checkRank("root", root);
        Object[] all = exchange("bcast(int[], n=" + n + ", root=" + root + ")",
                rank == root ? Arrays.copyOfRange(b, off, off + n) : null);
        if (rank != root) {
            System.arraycopy((int[]) all[root], 0, b, off, n);
        }
    }

    @Override
    public void bcast(double[] b, int off, int n, int root) {
        Checks.range(b.length, off, n);
        checkRank("root", root);
        Object[] all = exchange("bcast(double[], n=" + n + ", root=" + root + ")",
                rank == root ? Arrays.copyOfRange(b, off, off + n) : null);
        if (rank != root) {
            System.arraycopy((double[]) all[root], 0, b, off, n);
        }
    }

    @Override
    public void allreduce(int[] in, int[] out, int n, ReduceOp op) {
        Objects.requireNonNull(op, "op");
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        checkDistinct(in, out);
        Object[] all = exchange("allreduce(int[], n=" + n + ", " + op + ")", Arrays.copyOf(in, n));
        System.arraycopy((int[]) all[0], 0, out, 0, n);
        for (int r = 1; r < all.length; r++) {
            int[] x = (int[]) all[r];
            for (int k = 0; k < n; k++) {
                out[k] = switch (op) {
                    case SUM -> out[k] + x[k];
                    case MIN -> Math.min(out[k], x[k]);
                    case MAX -> Math.max(out[k], x[k]);
                };
            }
        }
    }

    @Override
    public void allreduce(long[] in, long[] out, int n, ReduceOp op) {
        Objects.requireNonNull(op, "op");
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        checkDistinct(in, out);
        Object[] all = exchange("allreduce(long[], n=" + n + ", " + op + ")", Arrays.copyOf(in, n));
        System.arraycopy((long[]) all[0], 0, out, 0, n);
        for (int r = 1; r < all.length; r++) {
            long[] x = (long[]) all[r];
            for (int k = 0; k < n; k++) {
                out[k] = switch (op) {
                    case SUM -> out[k] + x[k];
                    case MIN -> Math.min(out[k], x[k]);
                    case MAX -> Math.max(out[k], x[k]);
                };
            }
        }
    }

    @Override
    public void allreduce(double[] in, double[] out, int n, ReduceOp op) {
        Objects.requireNonNull(op, "op");
        Checks.range(in.length, 0, n);
        Checks.range(out.length, 0, n);
        checkDistinct(in, out);
        Object[] all = exchange("allreduce(double[], n=" + n + ", " + op + ")", Arrays.copyOf(in, n));
        reduceDoubles(all, out, n, op);
    }

    /** Reduces in rank order so that every rank obtains bit-identical results. */
    private static void reduceDoubles(Object[] all, double[] out, int n, ReduceOp op) {
        System.arraycopy((double[]) all[0], 0, out, 0, n);
        for (int r = 1; r < all.length; r++) {
            double[] x = (double[]) all[r];
            for (int k = 0; k < n; k++) {
                out[k] = switch (op) {
                    case SUM -> out[k] + x[k];
                    case MIN -> Math.min(out[k], x[k]);
                    case MAX -> Math.max(out[k], x[k]);
                };
            }
        }
    }

    /** As in MPI, {@code out} is only significant (and only checked) at {@code root}. */
    @Override
    public void reduce(double[] in, double[] out, int n, ReduceOp op, int root) {
        Objects.requireNonNull(op, "op");
        Checks.range(in.length, 0, n);
        checkRank("root", root);
        if (rank == root) {
            Checks.range(out.length, 0, n);
            checkDistinct(in, out);
        }
        Object[] all = exchange("reduce(double[], n=" + n + ", " + op + ", root=" + root + ")",
                Arrays.copyOf(in, n));
        if (rank == root) {
            reduceDoubles(all, out, n, op);
        }
    }

    /** As in MPI, {@code out} is only significant (and only checked) at {@code root}. */
    @Override
    public void reduce(int[] in, int[] out, int n, ReduceOp op, int root) {
        Objects.requireNonNull(op, "op");
        Checks.range(in.length, 0, n);
        checkRank("root", root);
        if (rank == root) {
            Checks.range(out.length, 0, n);
            checkDistinct(in, out);
        }
        Object[] all = exchange("reduce(int[], n=" + n + ", " + op + ", root=" + root + ")",
                Arrays.copyOf(in, n));
        if (rank == root) {
            System.arraycopy((int[]) all[0], 0, out, 0, n);
            for (int r = 1; r < all.length; r++) {
                int[] x = (int[]) all[r];
                for (int k = 0; k < n; k++) {
                    out[k] = switch (op) {
                        case SUM -> out[k] + x[k];
                        case MIN -> Math.min(out[k], x[k]);
                        case MAX -> Math.max(out[k], x[k]);
                    };
                }
            }
        }
    }

    @Override
    public void gather(int[] in, int n, int[] out, int root) {
        Checks.range(in.length, 0, n);
        checkRank("root", root);
        if (rank == root) {
            checkGatherOut(out.length, n);
        }
        Object[] all = exchange("gather(int[], n=" + n + ", root=" + root + ")", Arrays.copyOf(in, n));
        if (rank == root) {
            for (int r = 0; r < all.length; r++) {
                System.arraycopy((int[]) all[r], 0, out, r * n, n);
            }
        }
    }

    @Override
    public void gather(double[] in, int n, double[] out, int root) {
        Checks.range(in.length, 0, n);
        checkRank("root", root);
        if (rank == root) {
            checkGatherOut(out.length, n);
        }
        Object[] all = exchange("gather(double[], n=" + n + ", root=" + root + ")", Arrays.copyOf(in, n));
        if (rank == root) {
            for (int r = 0; r < all.length; r++) {
                System.arraycopy((double[]) all[r], 0, out, r * n, n);
            }
        }
    }

    private void checkGatherOut(int outLength, int n) {
        if ((long) n * world.np > outLength) {
            throw new IllegalArgumentException("out of length " + outLength + " cannot hold "
                    + n + " values from each of " + world.np + " ranks");
        }
    }

    @Override
    public void allgather(int[] in, int n, int[] out) {
        Checks.range(in.length, 0, n);
        if ((long) n * world.np > out.length) {
            throw new IllegalArgumentException("out of length " + out.length + " cannot hold "
                    + n + " ints from each of " + world.np + " ranks");
        }
        Object[] all = exchange("allgather(int[], n=" + n + ")", Arrays.copyOf(in, n));
        for (int r = 0; r < all.length; r++) {
            System.arraycopy((int[]) all[r], 0, out, r * n, n);
        }
    }

    @Override
    public void allgatherv(byte[] in, int n, byte[] out, int[] counts, int[] displs) {
        int p = world.np;
        Checks.range(in.length, 0, n);
        if (counts.length < p || displs.length < p) {
            throw new IllegalArgumentException("counts/displs shorter than size " + p);
        }
        if (counts[rank] != n) {
            throw new IllegalArgumentException("counts[" + rank + "]=" + counts[rank] + " != n=" + n);
        }
        for (int r = 0; r < p; r++) {
            Checks.range(out.length, displs[r], counts[r]);
        }
        Object[] all = exchange("allgatherv(byte[])", Arrays.copyOf(in, n));
        for (int r = 0; r < p; r++) {
            byte[] x = (byte[]) all[r];
            if (x.length != counts[r]) {
                throw new CommException("allgatherv mismatch: rank " + r + " sent " + x.length
                        + " bytes but rank " + rank + " expects counts[" + r + "]=" + counts[r]);
            }
            System.arraycopy(x, 0, out, displs[r], x.length);
        }
    }
}
