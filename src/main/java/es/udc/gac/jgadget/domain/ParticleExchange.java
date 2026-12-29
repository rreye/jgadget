// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_decompose, domain_exchangeParticles, domain_findExchangeNumbers, domain_countToGo), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.particles.ParticleCodec;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.particles.SphCodec;
import java.util.Arrays;

/**
 * Moves every particle to the task that owns its top-tree leaf (the exchange loop of
 * {@code domain_decompose}, domain.c:247-310).
 *
 * <p>The bookkeeping is replicated as in Gadget-2: the {@code toGo} and {@code toGoSph} matrices are gathered on
 * every rank ({@code domain_countToGo}) and every rank walks all pairs {@code (task, task ^ ngrp)} and updates
 * {@code toGo}, {@code toGoSph}, {@code listNumPart} and {@code listNumGas} for each of them, so all ranks take
 * identical decisions without further communication. Only the two ranks of a pair exchange data, with ordered
 * blocking synchronous sends: in repetition 0 the lower rank sends, in repetition 1 the higher one. Each direction
 * moves at most {@code bunchSize} particles per pair, pass and sweep, and {@code domain_findExchangeNumbers} keeps
 * both ranks within {@code maxPart} (and, for gas, within {@code maxPartSph}); whole sweeps repeat until nothing is
 * left to move.
 *
 * <p>Gas ({@code sphflag = 1}) travels in its own pass, before the non-gas pass of the same pair, and only if there
 * is gas anywhere ({@code All.TotN_gas > 0}). The local gas particles always stay in {@code [0, N_gas)}: a gas
 * particle leaving is replaced by the last gas particle, whose slot takes the last particle of the store; gas
 * arriving is written at {@code N_gas} after the non-gas particles there have been moved to the end.
 */
public final class ParticleExchange {

    /** {@code sizeof(struct particle_data)} with DOUBLEPRECISION (allvars.h:490-523): 116 bytes padded to 120. */
    static final int SIZEOF_PARTICLE_DATA = 120;
    /** {@code sizeof(struct sph_particle_data)} with DOUBLEPRECISION (allvars.h:531-548): 21 doubles. */
    static final int SIZEOF_SPH_PARTICLE_DATA = 168;
    /** {@code sizeof(peanokey)}, a {@code long long} (allvars.h:32). */
    static final int SIZEOF_PEANOKEY = 8;

    /** tags.h:7. */
    static final int TAG_PDATA = 12;
    /** tags.h:8. */
    static final int TAG_SPHDATA = 13;
    /** tags.h:9. */
    static final int TAG_KEY = 14;

    private static final int RECORD = ParticleCodec.RECORD_BYTES;
    private static final int SPH_RECORD = SphCodec.RECORD_BYTES;
    private static final int KEY_BYTES = Long.BYTES;

    private ParticleExchange() {
    }

    /**
     * The communication buffers, which a run keeps from one decomposition to the next: with a {@code BufferSize} of 25 MB
     * they take up to 55 MB per rank, and new ones would have to be cleared every time. Nothing is allocated until a
     * particle moves, and nothing for gas in a run without it. Not for concurrent use.
     */
    static final class Buffers {
        private final int records;
        private final boolean gas;
        // send and receive need separate buffers: the higher rank packs before it receives in rep 0
        byte[] sendPart;
        byte[] recvPart;
        byte[] sendKey;
        byte[] recvKey;
        byte[] sendSph;
        byte[] recvSph;

        /**
         * @param records number of particles each buffer (P, key and SphP alike) holds
         * @param gas     whether the run has gas ({@code All.TotN_gas > 0})
         */
        Buffers(int records, boolean gas) {
            this.records = records;
            this.gas = gas;
        }

        private void allocate() {
            if (sendPart != null) {
                return;
            }
            sendPart = new byte[Math.multiplyExact(records, RECORD)];
            recvPart = new byte[Math.multiplyExact(records, RECORD)];
            sendKey = new byte[Math.multiplyExact(records, KEY_BYTES)];
            recvKey = new byte[Math.multiplyExact(records, KEY_BYTES)];
            if (gas) {
                sendSph = new byte[Math.multiplyExact(records, SPH_RECORD)];
                recvSph = new byte[Math.multiplyExact(records, SPH_RECORD)];
            }
        }
    }

    /**
     * {@code All.BunchSizeDomain} (allocate.c:74-79): the number of particles that fit in a
     * {@code BufferSize} MB communication buffer together with their SPH data and key, rounded down to
     * an even number.
     *
     * @param bufferSizeMB {@code All.BufferSize}, in {@code [1, 2047]} (C computes
     *     {@code BufferSize*1024*1024} in {@code int})
     * @return the bunch size; {@code bunchSize(25) == 88562}
     */
    public static int bunchSize(int bufferSizeMB) {
        if (bufferSizeMB < 1 || bufferSizeMB > 2047) {
            throw new IllegalArgumentException("BufferSize must be in [1, 2047] MB, got " + bufferSizeMB);
        }
        long b = (long) bufferSizeMB * 1024 * 1024
                / (SIZEOF_PARTICLE_DATA + SIZEOF_SPH_PARTICLE_DATA + SIZEOF_PEANOKEY);
        if ((b & 1) != 0) {
            b -= 1; // make sure that it is even (allocate.c:78-79)
        }
        return (int) b;
    }

    /**
     * Exchanges particles until every local particle belongs to this rank. Collective.
     *
     * @param c           communicator
     * @param p           local particles, gas ({@code type 0}) in {@code [0, p.gasCount())}; on return the gas is
     *                    still first
     * @param keys        Peano-Hilbert keys aligned with {@code p} ({@code keys.length >= maxPart}); they stay
     *                    aligned after the exchange
     * @param tree        global top tree
     * @param split       leaf-to-task assignment ({@link LoadBalance.Split#leafTask()})
     * @param listNumPart replicated number of particles of every rank ({@code list_NumPart}), updated in place
     *                    identically on every rank
     * @param listNumGas  replicated number of gas particles of every rank ({@code list_N_gas}), updated in place
     *                    identically on every rank
     * @param bunchSize   {@code All.BunchSizeDomain}, at least 1
     * @param maxPart     {@code All.MaxPart}, at most {@code p.capacity()}
     * @param maxPartSph  {@code All.MaxPartSph}, at most {@code p.sphCapacity()}
     * @return the number of particles still to move at the start of every sweep of the
     *         {@code while(sumtogo > 0)} loop, identical on every rank (C prints each as
     *         {@code exchange of %d%09d particles}, domain.c:252-257); element 0, if any, is the total number of
     *         particles moved; empty if no particle had to move
     * @throws IllegalArgumentException on inconsistent arguments; on every rank alike if {@code listNumPart} or
     *                                  {@code listNumGas} does not match the real counts
     * @throws IllegalStateException    on every rank, if some task cannot stay within {@code maxPart} or
     *                                  {@code maxPartSph}
     */
    public static long[] run(Communicator c, Particles p, long[] keys, TopTree tree, LoadBalance.Split split,
            int[] listNumPart, int[] listNumGas, int bunchSize, int maxPart, int maxPartSph) {
        return run(c, p, keys, tree, split, listNumPart, listNumGas, bunchSize, maxPart, maxPartSph,
                new Buffers(Math.min(bunchSize, maxPart), sum(listNumGas) > 0));
    }

    /** {@link #run}, returning the number of sweeps of the {@code while(sumtogo > 0)} loop (for tests). */
    static int exchange(Communicator c, Particles p, long[] keys, TopTree tree, LoadBalance.Split split,
            int[] listNumPart, int[] listNumGas, int bunchSize, int maxPart, int maxPartSph) {
        return run(c, p, keys, tree, split, listNumPart, listNumGas, bunchSize, maxPart, maxPartSph).length;
    }

    /**
     * As the public one, with buffers that the caller keeps between calls: for {@code min(bunchSize, maxPart)} particles
     * at least, and for gas if there is any ({@link IllegalArgumentException} otherwise).
     */
    static long[] run(Communicator c, Particles p, long[] keys, TopTree tree, LoadBalance.Split split,
            int[] listNumPart, int[] listNumGas, int bunchSize, int maxPart, int maxPartSph, Buffers buffers) {
        int nTask = c.size();
        int rank = c.rank();
        int[] leafTask = split.leafTask();
        if (listNumPart.length != nTask) {
            throw new IllegalArgumentException(
                    "listNumPart has length " + listNumPart.length + ", expected " + nTask);
        }
        if (listNumGas.length != nTask) {
            throw new IllegalArgumentException(
                    "listNumGas has length " + listNumGas.length + ", expected " + nTask);
        }
        if (bunchSize < 1) {
            throw new IllegalArgumentException("bunchSize must be at least 1, got " + bunchSize);
        }
        if (maxPart < 0 || maxPart > p.capacity()) {
            throw new IllegalArgumentException(
                    "maxPart " + maxPart + " outside [0, " + p.capacity() + "] (particle capacity)");
        }
        if (maxPartSph < 0 || maxPartSph > p.sphCapacity()) {
            throw new IllegalArgumentException(
                    "maxPartSph " + maxPartSph + " outside [0, " + p.sphCapacity() + "] (gas capacity)");
        }
        if (keys.length < maxPart) {
            throw new IllegalArgumentException("keys has length " + keys.length + " < maxPart " + maxPart);
        }
        if (leafTask.length != tree.numLeaves()) {
            throw new IllegalArgumentException(
                    "split has " + leafTask.length + " leaves, the top tree " + tree.numLeaves());
        }
        boolean anyGas = sum(listNumGas) > 0; // All.TotN_gas > 0, identical on every rank
        if (buffers.records < Math.min(bunchSize, maxPart) || anyGas && !buffers.gas) {
            throw new IllegalArgumentException("buffers for " + buffers.records + " particles, gas " + buffers.gas
                    + ", need " + Math.min(bunchSize, maxPart) + ", gas " + anyGas);
        }

        int[] toGo = new int[nTask * nTask];
        int[] toGoSph = new int[nTask * nTask];
        countToGo(c, p, keys, tree, leafTask, listNumPart, listNumGas, toGo, toGoSph);
        checkFinalLoads(toGo, listNumPart, maxPart, "particles", "MaxPart");
        checkFinalLoads(toGoSph, listNumGas, maxPartSph, "gas particles", "MaxPartSph");

        long sumtogo = sum(toGo);
        if (sumtogo == 0) {
            return new long[0]; // nothing moves (always so on one rank): no buffers needed
        }
        buffers.allocate();
        int pTask = 0;
        while (nTask > (1 << pTask)) { // main.c:37
            pTask++;
        }
        Transfer x = new Transfer(c, p, keys, tree, leafTask, buffers);
        int[] sendRecv = new int[2];
        int sweeps = 0;
        long[] log = new long[4];

        while (sumtogo > 0) {
            if (sweeps == log.length) {
                log = Arrays.copyOf(log, 2 * sweeps);
            }
            log[sweeps] = sumtogo;
            sweeps++;
            int blocked = -1; // first task whose capacity cut a transfer in this sweep
            for (int ngrp = 1; ngrp < (1 << pTask); ngrp++) {
                for (int task = 0; task < nTask; task++) {
                    int partner = task ^ ngrp;
                    if (partner < nTask && task < partner) {
                        // treat SPH separately (domain.c:268-286)
                        if (anyGas) {
                            findExchangeNumbers(task, partner, true, toGo, toGoSph, listNumPart, listNumGas, nTask,
                                    bunchSize, maxPart, maxPartSph, sendRecv);
                            int sendcount = sendRecv[0];
                            int recvcount = sendRecv[1];
                            if (blocked < 0) {
                                blocked = blockedTask(task, partner, sendcount, recvcount,
                                        toGoSph[task * nTask + partner], toGoSph[partner * nTask + task], bunchSize);
                            }

                            listNumPart[task] += recvcount - sendcount;
                            listNumPart[partner] -= recvcount - sendcount;
                            listNumGas[task] += recvcount - sendcount;
                            listNumGas[partner] -= recvcount - sendcount;

                            toGo[task * nTask + partner] -= sendcount;
                            toGo[partner * nTask + task] -= recvcount;
                            toGoSph[task * nTask + partner] -= sendcount;
                            toGoSph[partner * nTask + task] -= recvcount;

                            if (task == rank) { // actually carry out the exchange
                                x.exchangeParticles(partner, true, sendcount, recvcount);
                            }
                            if (partner == rank) {
                                x.exchangeParticles(task, true, recvcount, sendcount);
                            }
                        }

                        findExchangeNumbers(task, partner, false, toGo, toGoSph, listNumPart, listNumGas, nTask,
                                bunchSize, maxPart, maxPartSph, sendRecv);
                        int sendcount = sendRecv[0];
                        int recvcount = sendRecv[1];
                        if (blocked < 0) {
                            blocked = blockedTask(task, partner, sendcount, recvcount,
                                    toGo[task * nTask + partner] - toGoSph[task * nTask + partner],
                                    toGo[partner * nTask + task] - toGoSph[partner * nTask + task], bunchSize);
                        }

                        listNumPart[task] += recvcount - sendcount;
                        listNumPart[partner] -= recvcount - sendcount;

                        toGo[task * nTask + partner] -= sendcount;
                        toGo[partner * nTask + task] -= recvcount;

                        if (task == rank) { // actually carry out the exchange
                            x.exchangeParticles(partner, false, sendcount, recvcount);
                        }
                        if (partner == rank) {
                            x.exchangeParticles(task, false, recvcount, sendcount);
                        }
                    }
                }
            }

            long left = sum(toGo);
            if (left == sumtogo) {
                // C would loop forever here; the bookkeeping is replicated, so every rank throws the same.
                throw new IllegalStateException("Task " + blocked + " would exceed PartAllocFactor (MaxPart="
                        + maxPart + (anyGas ? ", MaxPartSph=" + maxPartSph : "")
                        + "): no particle could be moved in exchange sweep " + sweeps + ", " + left
                        + " particles still to move");
            }
            sumtogo = left;
        }
        return Arrays.copyOf(log, sweeps);
    }

    /** The task whose capacity cut a transfer of the pair (the receiver of the shortened direction), or -1. */
    private static int blockedTask(int task, int partner, int sendcount, int recvcount, int ntobesentA,
            int ntobesentB, int bunchSize) {
        if (sendcount < Math.min(ntobesentA, bunchSize)) {
            return partner;
        }
        if (recvcount < Math.min(ntobesentB, bunchSize)) {
            return task;
        }
        return -1;
    }

    /**
     * {@code domain_countToGo} (domain.c:729-758): fills {@code toGo} and {@code toGoSph} (the gas part of
     * {@code toGo}). The two rows of every rank travel in a single gather together with two extra entries, the local
     * particle and gas counts, so that the argument checks below are taken identically on every rank.
     */
    private static void countToGo(Communicator c, Particles p, long[] keys, TopTree tree, int[] leafTask,
            int[] listNumPart, int[] listNumGas, int[] toGo, int[] toGoSph) {
        int nTask = c.size();
        int rank = c.rank();
        int stride = 2 * nTask + 2;
        int[] local = new int[stride];
        int n = p.count();
        int nGas = p.gasCount();
        for (int i = 0; i < n; i++) {
            int task = leafTask[tree.leafOf(keys[i])];
            if (task != rank) {
                local[task] += 1;
                if (i < nGas) { // P[n].Type == 0: the gas particles are [0, N_gas)
                    local[nTask + task] += 1;
                }
            }
        }
        local[2 * nTask] = n;
        local[2 * nTask + 1] = nGas;

        int[] all = new int[Math.multiplyExact(stride, nTask)];
        c.allgather(local, stride, all);

        for (int r = 0; r < nTask; r++) {
            int count = all[r * stride + 2 * nTask];
            if (count != listNumPart[r]) {
                throw new IllegalArgumentException(
                        "listNumPart[" + r + "] = " + listNumPart[r] + " but task " + r + " holds " + count);
            }
            int gas = all[r * stride + 2 * nTask + 1];
            if (gas != listNumGas[r]) {
                throw new IllegalArgumentException(
                        "listNumGas[" + r + "] = " + listNumGas[r] + " but task " + r + " holds " + gas + " gas");
            }
            System.arraycopy(all, r * stride, toGo, r * nTask, nTask);
            System.arraycopy(all, r * stride + nTask, toGoSph, r * nTask, nTask);
        }
    }

    /**
     * Rejects, on every rank alike, a decomposition that cannot be reached within {@code max} (MaxPart for all
     * particles with {@code toGo}, MaxPartSph for gas with {@code toGoSph}). findExchangeNumbers keeps every count
     * within its bound only if they start there, and a task whose final load exceeds it can never be completed
     * (C would loop forever in {@code while(sumtogo > 0)}).
     */
    private static void checkFinalLoads(int[] toGo, int[] list, int max, String what, String maxName) {
        int nTask = list.length;
        for (int t = 0; t < nTask; t++) {
            if (list[t] > max) {
                throw new IllegalStateException("Task " + t + " would exceed PartAllocFactor: it holds "
                        + list[t] + " " + what + ", " + maxName + " is " + max);
            }
        }
        for (int t = 0; t < nTask; t++) {
            long fin = list[t];
            for (int s = 0; s < nTask; s++) {
                fin += toGo[s * nTask + t] - toGo[t * nTask + s];
            }
            if (fin > max) {
                throw new IllegalStateException("Task " + t + " would exceed PartAllocFactor: it would hold "
                        + fin + " " + what + " after the exchange, " + maxName + " is " + max);
            }
        }
    }

    /**
     * {@code domain_findExchangeNumbers} (domain.c:534-586): limits each direction to
     * {@code min(ntobesent, BunchSizeDomain)}, with {@code ntobesent = toGoSph} for gas ({@code sphflag}) and
     * {@code toGo - toGoSph} otherwise, and reduces both until neither side would exceed MaxPart and, for gas,
     * MaxPartSph.
     */
    static void findExchangeNumbers(int task, int partner, boolean sphflag, int[] toGo, int[] toGoSph,
            int[] listNumPart, int[] listNumGas, int nTask, int bunchSize, int maxPart, int maxPartSph,
            int[] sendRecv) {
        int numpartA = listNumPart[task];
        int numpartsphA = listNumGas[task];
        int numpartB = listNumPart[partner];
        int numpartsphB = listNumGas[partner];

        int ntobesentA;
        int ntobesentB;
        if (sphflag) {
            ntobesentA = toGoSph[task * nTask + partner];
            ntobesentB = toGoSph[partner * nTask + task];
        } else {
            ntobesentA = toGo[task * nTask + partner] - toGoSph[task * nTask + partner];
            ntobesentB = toGo[partner * nTask + task] - toGoSph[partner * nTask + task];
        }

        int maxsendA = Math.min(ntobesentA, bunchSize);
        int maxsendB = Math.min(ntobesentB, bunchSize);

        int maxsendAOld;
        int maxsendBOld;
        do {
            maxsendAOld = maxsendA;
            maxsendBOld = maxsendB;

            maxsendA = Math.min(maxPart - numpartB + maxsendB, maxsendA);
            maxsendB = Math.min(maxPart - numpartA + maxsendA, maxsendB);
        } while (maxsendA != maxsendAOld || maxsendB != maxsendBOld);

        // now make also sure that there is enough space for SPH particles
        if (sphflag) {
            do {
                maxsendAOld = maxsendA;
                maxsendBOld = maxsendB;

                maxsendA = Math.min(maxPartSph - numpartsphB + maxsendB, maxsendA);
                maxsendB = Math.min(maxPartSph - numpartsphA + maxsendA, maxsendB);
            } while (maxsendA != maxsendAOld || maxsendB != maxsendBOld);
        }

        sendRecv[0] = maxsendA;
        sendRecv[1] = maxsendB;
    }

    private static long sum(int[] a) {
        long s = 0;
        for (int v : a) {
            s += v;
        }
        return s;
    }

    /** Local side of the exchange: the particle store and the buffers. */
    private static final class Transfer {
        private final Communicator c;
        private final Particles p;
        private final long[] keys;
        private final TopTree tree;
        private final int[] leafTask;
        private final byte[] sendPart;
        private final byte[] recvPart;
        private final byte[] sendKey;
        private final byte[] recvKey;
        private final byte[] sendSph;
        private final byte[] recvSph;

        Transfer(Communicator c, Particles p, long[] keys, TopTree tree, int[] leafTask, Buffers b) {
            this.c = c;
            this.p = p;
            this.keys = keys;
            this.tree = tree;
            this.leafTask = leafTask;
            this.sendPart = b.sendPart;
            this.recvPart = b.recvPart;
            this.sendKey = b.sendKey;
            this.recvKey = b.recvKey;
            this.sendSph = b.sendSph;
            this.recvSph = b.recvSph;
        }

        /** {@code domain_exchangeParticles} (domain.c:595-723). */
        void exchangeParticles(int partner, boolean sphflag, int sendCount, int recvCount) {
            int rank = c.rank();
            int numPart = p.count();
            int nGas = p.gasCount();
            int count = 0;
            if (sphflag) {
                // the gas particles are [0, N_gas): C's loop over NumPart skipping Type != 0
                for (int n = 0; count < sendCount && n < nGas; n++) {
                    if (leafTask[tree.leafOf(keys[n])] == partner) {
                        // copy particle and collect in contiguous memory
                        ParticleCodec.pack(p, n, sendPart, count * RECORD);
                        ByteView.putLong(sendKey, count * KEY_BYTES, keys[n]);
                        SphCodec.pack(p, n, sendSph, count * SPH_RECORD);
                        // special reorder for SPH particles, which need to stay at the beginning:
                        // P[n] = P[N_gas - 1], SphP[n] = SphP[N_gas - 1] (a gas-gas swap moves both)
                        p.swap(n, nGas - 1);
                        keys[n] = keys[nGas - 1];
                        // P[N_gas - 1] = P[NumPart - 1]: slot N_gas - 1 is no longer gas
                        nGas--;
                        p.setCounts(numPart, nGas);
                        p.swap(nGas, numPart - 1);
                        keys[nGas] = keys[numPart - 1];

                        count++;
                        numPart--;
                        p.setCounts(numPart, nGas);
                        n--;
                    }
                }
            } else {
                // the non-gas particles are [N_gas, NumPart): C's loop over NumPart skipping Type == 0
                for (int n = nGas; count < sendCount && n < numPart; n++) {
                    if (leafTask[tree.leafOf(keys[n])] == partner) {
                        // copy particle and collect in contiguous memory
                        ParticleCodec.pack(p, n, sendPart, count * RECORD);
                        ByteView.putLong(sendKey, count * KEY_BYTES, keys[n]);
                        // fill the hole with the last particle (P[n] = P[NumPart - 1])
                        p.swap(n, numPart - 1);
                        keys[n] = keys[numPart - 1];

                        count++;
                        numPart--;
                        n--;
                    }
                }
                p.setCounts(numPart, nGas);
            }

            if (count != sendCount) {
                // a broken invariant on this rank alone, while its partner waits: the world must be aborted
                throw new RankLocalException("Houston, we got a problem... ThisTask=" + rank + " count=" + count
                        + " send_count=" + sendCount + " (C: endrun(88))");
            }

            for (int rep = 0; rep < 2; rep++) {
                if ((rep == 0 && rank < partner) || (rep == 1 && rank > partner)) {
                    if (sendCount > 0) {
                        c.ssend(sendPart, 0, sendCount * RECORD, partner, TAG_PDATA);
                        c.ssend(sendKey, 0, sendCount * KEY_BYTES, partner, TAG_KEY);
                        if (sphflag) {
                            c.ssend(sendSph, 0, sendCount * SPH_RECORD, partner, TAG_SPHDATA);
                        }
                    }
                }

                if ((rep == 1 && rank < partner) || (rep == 0 && rank > partner)) {
                    if (recvCount > 0) {
                        if (sphflag) {
                            receiveGas(partner, recvCount);
                        } else {
                            expect(c.recv(recvPart, 0, recvCount * RECORD, partner, TAG_PDATA),
                                    recvCount * RECORD, partner, "particle");
                            expect(c.recv(recvKey, 0, recvCount * KEY_BYTES, partner, TAG_KEY),
                                    recvCount * KEY_BYTES, partner, "key");
                            numPart = p.count();
                            for (int i = 0; i < recvCount; i++) {
                                ParticleCodec.unpack(p, numPart + i, recvPart, i * RECORD);
                                keys[numPart + i] = ByteView.getLong(recvKey, i * KEY_BYTES);
                            }
                            p.setCounts(numPart + recvCount, p.gasCount());
                        }
                    }
                }
            }
        }

        /**
         * Receive side of the gas pass (domain.c:683-701): moves the non-gas particles out of
         * {@code [N_gas, N_gas + recv_count)} to the end of the store, then writes the received gas at {@code N_gas}.
         * After {@code setCounts} every index {@code >= N_gas} is a non-gas particle (or garbage), so each swap
         * only pushes non-gas or garbage particles into {@code [N_gas, N_gas + recv_count)}, which the unpack then
         * overwrites; a swap (with the count raised first) is therefore equivalent to the C copy.
         */
        private void receiveGas(int partner, int recvCount) {
            expect(c.recv(recvPart, 0, recvCount * RECORD, partner, TAG_PDATA),
                    recvCount * RECORD, partner, "particle");
            expect(c.recv(recvKey, 0, recvCount * KEY_BYTES, partner, TAG_KEY),
                    recvCount * KEY_BYTES, partner, "key");
            expect(c.recv(recvSph, 0, recvCount * SPH_RECORD, partner, TAG_SPHDATA),
                    recvCount * SPH_RECORD, partner, "SPH");

            int numPart = p.count();
            int nGas = p.gasCount();
            p.setCounts(numPart + recvCount, nGas);
            if (numPart - nGas > recvCount) {
                for (int i = 0; i < recvCount; i++) {
                    p.swap(nGas + i, numPart + i);
                    keys[numPart + i] = keys[nGas + i];
                }
            } else {
                for (int i = numPart - 1; i >= nGas; i--) {
                    p.swap(i, i + recvCount);
                    keys[i + recvCount] = keys[i];
                }
            }
            for (int i = 0; i < recvCount; i++) {
                ParticleCodec.unpack(p, nGas + i, recvPart, i * RECORD);
                keys[nGas + i] = ByteView.getLong(recvKey, i * KEY_BYTES);
                SphCodec.unpack(p, nGas + i, recvSph, i * SPH_RECORD);
            }
            p.setCounts(numPart + recvCount, nGas + recvCount);
        }

        /** A message of the wrong length breaks the protocol on this rank alone: the world must be aborted. */
        private void expect(int got, int want, int partner, String what) {
            if (got != want) {
                throw new CommException("received " + got + " " + what + " bytes from task " + partner
                        + ", expected " + want);
            }
        }
    }
}
