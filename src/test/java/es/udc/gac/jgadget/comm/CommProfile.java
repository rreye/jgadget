// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import es.udc.gac.jgadget.app.Main;
import java.io.IOException;
import java.io.PrintWriter;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Runs {@link Main} under MPI and measures its communication: {@code JGADGET_MAIN} of {@code bin/jgadget}, with
 * {@code target/test-classes} in {@code JGADGET_CP}. Each rank writes {@code commprof.<rank>.tsv} in the working
 * directory: for each operation and calling class, the calls, the bytes that it sends, the seconds, the seconds waiting in a
 * barrier before a collective ({@code -Djgadget.commprof.barrier=true}, which tells imbalance from transfer and adds
 * the cost of the barrier) and the calls by size, in powers of 4 bytes.
 */
public final class CommProfile implements InvocationHandler {

    private static final Set<String> COLLECTIVES =
            Set.of("bcast", "allreduce", "reduce", "allgather", "gather", "allgatherv");
    private static final int SIZES = 16;

    private static final class Entry {
        private long calls;
        private long bytes;
        private long nanos;
        private long waitNanos;
        private final long[] sizes = new long[SIZES];
    }

    private final Communicator target;
    private final boolean barrier;
    private final Map<String, Entry> entries = new TreeMap<>();

    private CommProfile(Communicator target, boolean barrier) {
        this.target = target;
        this.barrier = barrier;
    }

    /** Wraps {@code c}; the statistics are in the returned handler. */
    static CommProfile of(Communicator c, boolean barrier) {
        return new CommProfile(c, barrier);
    }

    Communicator proxy() {
        return (Communicator) Proxy.newProxyInstance(CommProfile.class.getClassLoader(),
                new Class<?>[] {Communicator.class}, this);
    }

    @Override
    public Object invoke(Object proxy, Method m, Object[] args) throws Throwable {
        String op = m.getName();
        if (op.equals("rank") || op.equals("size") || op.equals("wtime") || op.equals("abort")
                || m.getDeclaringClass() == Object.class) {
            return call(m, args);
        }
        long wait = 0;
        if (barrier && COLLECTIVES.contains(op)) {
            long t = System.nanoTime();
            target.barrier();
            wait = System.nanoTime() - t;
        }
        long t0 = System.nanoTime();
        Object result = call(m, args);
        long nanos = System.nanoTime() - t0;
        long bytes = bytes(op, args);
        Entry e = entries.computeIfAbsent(op + "\t" + caller(), k -> new Entry());
        e.calls++;
        e.bytes += bytes;
        e.nanos += nanos;
        e.waitNanos += wait;
        e.sizes[sizeClass(bytes)]++;
        return result;
    }

    private Object call(Method m, Object[] args) throws Throwable {
        try {
            return m.invoke(target, args);
        } catch (InvocationTargetException e) {
            throw e.getCause();
        }
    }

    /** Bytes of the send buffer (for bcast, of the message). */
    static long bytes(String op, Object[] args) {
        int count = switch (op) {
            case "barrier", "recv" -> 0;
            case "allgather", "gather", "allgatherv" -> (Integer) args[1];
            default -> (Integer) args[2];
        };
        int width = args == null || args[0] instanceof byte[] ? 1 : args[0] instanceof int[] ? Integer.BYTES : Long.BYTES;
        return (long) count * width;
    }

    /** 0 for no bytes, else 1 + floor(log4(bytes)), at most the last class. */
    static int sizeClass(long bytes) {
        return bytes == 0 ? 0 : Math.min(SIZES - 1, 1 + (63 - Long.numberOfLeadingZeros(bytes)) / 2);
    }

    /** The class of jgadget that calls the communicator, without its package. */
    private static String caller() {
        return StackWalker.getInstance().walk(s -> s.map(StackWalker.StackFrame::getClassName)
                .filter(n -> n.startsWith("es.udc.gac.jgadget.") && !n.startsWith("es.udc.gac.jgadget.comm."))
                .findFirst().orElse("?")).replaceFirst(".*\\.", "");
    }

    void write(Path file) throws IOException {
        try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(file))) {
            out.print("op\tcaller\tcalls\tbytes\tseconds\twait");
            for (int i = 0; i < SIZES; i++) {
                out.print("\t" + (i == 0 ? "0" : ">=" + (1L << 2 * (i - 1))));
            }
            out.println();
            entries.forEach((k, e) -> {
                out.print(k + "\t" + e.calls + "\t" + e.bytes + "\t" + e.nanos / 1e9 + "\t" + e.waitNanos / 1e9);
                for (long n : e.sizes) {
                    out.print("\t" + n);
                }
                out.println();
            });
        }
    }

    public static void main(String[] args) throws IOException {
        MpiCommunicator mpi = MpiCommunicator.init(args);
        CommProfile profile = of(mpi, Boolean.getBoolean("jgadget.commprof.barrier"));
        int code = Main.run(mpi.args(), System.out, System.err, System.getenv(), profile.proxy());
        profile.write(Path.of("commprof." + mpi.rank() + ".tsv"));
        mpi.finish();
        if (code != 0) {
            System.exit(code);
        }
    }
}
