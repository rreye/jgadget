// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import java.util.Arrays;

/**
 * Smoke program for {@link MpiCommunicator}, meant to be launched with {@code bin/jgadget 4}.
 * Not a JUnit test. Every rank prints one line per exercised operation on success and exits
 * non-zero on failure.
 */
public final class CommSmoke {

    private CommSmoke() {
    }

    public static void main(String[] args) {
        MpiCommunicator c = MpiCommunicator.init(args);
        int status = 0;
        try {
            allreduce(c);
            sendrecvXor(c);
            sendrecvDoubles(c);
            allgatherv(c);
            bcast(c);
            c.barrier();
        } catch (RuntimeException | Error e) {
            e.printStackTrace();
            status = 1;
        }
        if (status != 0) {
            c.abort(status);
        }
        c.finish();
    }

    private static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
    }

    private static void allreduce(Communicator c) {
        int p = c.size();
        int r = c.rank();
        int[] oi = new int[2];
        c.allreduce(new int[] {r + 1, r}, oi, 2, ReduceOp.SUM);
        check(oi[0] == p * (p + 1) / 2 && oi[1] == p * (p - 1) / 2, "int sum " + Arrays.toString(oi));
        long[] ol = new long[1];
        c.allreduce(new long[] {(1L << 40) * (r + 1)}, ol, 1, ReduceOp.MAX);
        check(ol[0] == (1L << 40) * p, "long max " + ol[0]);
        double[] od = new double[1];
        c.allreduce(new double[] {r + 0.5}, od, 1, ReduceOp.MIN);
        check(od[0] == 0.5, "double min " + od[0]);
        double[] rd = new double[] {-1};
        c.reduce(new double[] {r + 1.0}, rd, 1, ReduceOp.SUM, 0);
        check(r != 0 || rd[0] == p * (p + 1) / 2.0, "reduce " + rd[0]);
        int[] ri = r == 0 ? new int[1] : new int[0];
        c.reduce(new int[] {r + 1}, ri, 1, ReduceOp.SUM, 0);
        check(r != 0 || ri[0] == p * (p + 1) / 2, "int reduce empty non-root out");
        double[] re = r == 0 ? new double[1] : new double[0];
        c.reduce(new double[] {r + 1.0}, re, 1, ReduceOp.SUM, 0);
        check(r != 0 || re[0] == p * (p + 1) / 2.0, "double reduce empty non-root out");
        System.out.println("allreduce ok");
    }

    private static void sendrecvXor(Communicator c) {
        int p = c.size();
        int r = c.rank();
        for (int bit = 1; bit < p; bit <<= 1) {
            int peer = r ^ bit;
            if (peer >= p) {
                continue;
            }
            byte[] s = new byte[6];
            Arrays.fill(s, (byte) (r + 1));
            byte[] rb = new byte[8];
            int got = c.sendrecv(s, 1, 4, peer, bit, rb, 2, 6, peer, bit);
            check(got == 4, "sendrecv count " + got);
            for (int i = 0; i < 4; i++) {
                check(rb[2 + i] == (byte) (peer + 1), "sendrecv payload from " + peer);
            }
        }
        System.out.println("sendrecv xor ok");
    }

    private static void sendrecvDoubles(Communicator c) {
        int p = c.size();
        int r = c.rank();
        int next = (r + 1) % p;
        int prev = (r + p - 1) % p;
        double[] in = new double[4];
        int got = c.sendrecv(new double[] {r + 0.25, -r, Math.PI}, 0, 3, next, 21, in, 1, 3, prev, 21);
        check(got == 3, "sendrecv doubles count " + got);
        check(Arrays.equals(in, new double[] {0, prev + 0.25, -prev, Math.PI}), "sendrecv doubles " + Arrays.toString(in));
        System.out.println("sendrecv doubles ok");

        // A large message (320 KB, beyond any eager protocol): the ring needs sendrecv to post both sides
        // without blocking, as the slab transposition does with its blocks.
        int n = 40000;
        double[] big = new double[n];
        for (int i = 0; i < n; i++) {
            big[i] = r * 1.0e6 + i;
        }
        double[] bigIn = new double[n];
        got = c.sendrecv(big, 0, n, next, 22, bigIn, 0, n, prev, 22);
        check(got == n, "sendrecv large doubles count " + got);
        for (int i = 0; i < n; i++) {
            check(bigIn[i] == prev * 1.0e6 + i, "sendrecv large doubles at " + i + ": " + bigIn[i]);
        }
        System.out.println("sendrecv large doubles ok");
    }

    private static void allgatherv(Communicator c) {
        int p = c.size();
        int r = c.rank();
        int[] counts = new int[p];
        int[] displs = new int[p];
        int total = 0;
        for (int i = 0; i < p; i++) {
            counts[i] = i + 1;
            displs[i] = total;
            total += counts[i];
        }
        byte[] in = new byte[counts[r]];
        Arrays.fill(in, (byte) (r + 10));
        byte[] out = new byte[total];
        c.allgatherv(in, in.length, out, counts, displs);
        for (int i = 0; i < p; i++) {
            for (int k = 0; k < counts[i]; k++) {
                check(out[displs[i] + k] == (byte) (i + 10), "allgatherv at " + i + "," + k);
            }
        }
        System.out.println("allgatherv ok");
    }

    private static void bcast(Communicator c) {
        int root = c.size() - 1;
        double[] d = new double[3];
        if (c.rank() == root) {
            d = new double[] {1.5, -2.5, 3.5};
        }
        c.bcast(d, 0, 3, root);
        check(Arrays.equals(d, new double[] {1.5, -2.5, 3.5}), "bcast " + Arrays.toString(d));
        System.out.println("bcast ok");
    }
}
