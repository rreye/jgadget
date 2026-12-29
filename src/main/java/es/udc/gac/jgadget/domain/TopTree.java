// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_determineTopTree, domain_topsplit_local, domain_topsplit, domain_walktoptree), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Arrays;

/**
 * Global top-level tree of the domain decomposition: an octree over the Peano-Hilbert key space
 * {@code [0, PeanoKey.CELLS)} whose leaves are the segments that later get assigned to ranks.
 *
 * <p>It is built as in Gadget-2: every rank splits its own sorted keys into a local tree
 * ({@code domain_topsplit_local}), the local leaves are gathered on every rank as
 * {@code (startKey, count)} blocks, and the global tree is split again from those blocks
 * ({@code domain_topsplit}). Every rank ends with the same tree.
 *
 * <p>Nodes are stored in Gadget-2 allocation order (node 0 is the root; the 8 daughters of a node are
 * consecutive, in Peano order, starting at {@link #daughter(int)}). Leaves are numbered
 * {@code 0..numLeaves()-1} in Peano order (depth-first walk, as {@code domain_walktoptree}).
 */
public final class TopTree {

    /** Maximum number of top-tree nodes (Gadget-2 {@code MAXTOPNODES}, allvars.h). */
    static final int MAXTOPNODES = 200000;

    /** Gadget-2 {@code TOPNODEFACTOR} (domain.c), a double. */
    static final double TOPNODEFACTOR = 20.0;

    /**
     * Size of a {@code struct topnode_exchange} record: {@code long long Startkey} at offset 0,
     * {@code int Count} at offset 8, 4 bytes of (zero) padding.
     */
    static final int RECORD_BYTES = 16;

    /** Leaf counts a rank sends in the allgather of the counts when its local phase overflowed or failed. */
    private static final int LOCAL_OVERFLOW = -1;
    private static final int LOCAL_FAILED = -2;

    private final int numNodes;
    private final int numLeaves;
    private final int[] daughter;
    private final int[] leaf;
    private final long[] startKey;
    private final long[] size;
    private final long[] count;

    private TopTree(Nodes t, int numLeaves, int[] leaf) {
        this.numNodes = t.n;
        this.numLeaves = numLeaves;
        this.daughter = Arrays.copyOf(t.daughter, t.n);
        this.leaf = leaf;
        this.startKey = Arrays.copyOf(t.startKey, t.n);
        this.size = Arrays.copyOf(t.size, t.n);
        this.count = Arrays.copyOf(t.count, t.n);
    }

    private TopTree(int numNodes, int numLeaves) {
        this.numNodes = numNodes;
        this.numLeaves = numLeaves;
        this.daughter = new int[numNodes];
        this.leaf = new int[numNodes];
        this.startKey = new long[numNodes];
        this.size = new long[numNodes];
        this.count = new long[numNodes];
    }

    /**
     * Writes the whole tree. C's {@code restart.c} saves only {@code NTopleaves}, since the next decomposition builds
     * {@code TopNodes} anew before anything reads them; saving them avoids an incomplete object.
     */
    void writeState(DataOutput out) throws IOException {
        out.writeInt(numNodes);
        out.writeInt(numLeaves);
        StateIo.writeInts(out, daughter, numNodes);
        StateIo.writeInts(out, leaf, numNodes);
        StateIo.writeLongs(out, startKey, numNodes);
        StateIo.writeLongs(out, size, numNodes);
        StateIo.writeLongs(out, count, numNodes);
    }

    /** Reads what {@link #writeState} wrote. */
    static TopTree readState(DataInput in) throws IOException {
        int numNodes = in.readInt();
        int numLeaves = in.readInt();
        if (numNodes < 1 || numNodes > MAXTOPNODES || numLeaves < 1 || numLeaves > numNodes) {
            throw new IOException("damaged top tree: " + numNodes + " nodes, " + numLeaves + " leaves");
        }
        TopTree t = new TopTree(numNodes, numLeaves);
        StateIo.readInts(in, t.daughter, numNodes);
        StateIo.readInts(in, t.leaf, numNodes);
        StateIo.readLongs(in, t.startKey, numNodes);
        StateIo.readLongs(in, t.size, numNodes);
        StateIo.readLongs(in, t.count, numNodes);
        return t;
    }

    /**
     * Builds the global top tree ({@code domain_determineTopTree}). Collective.
     *
     * @param c          communicator
     * @param keys       Peano-Hilbert keys of the local particles; not modified (a sorted copy is used)
     * @param n          number of local particles ({@code keys[0..n)})
     * @param totNumPart total number of particles over all ranks ({@code All.TotNumPart})
     * @return the global top tree, identical on every rank
     * @throws IllegalStateException on every rank if the tree needs more than {@link #MAXTOPNODES} nodes, in the
     *                               local phase of some rank (collective: that rank sends a negative leaf count in
     *                               the allgather of the counts) or in the global phase
     */
    public static TopTree determine(Communicator c, long[] keys, int n, long totNumPart) {
        int np = c.size();
        Leaves local = null;
        IllegalStateException localFailure = null;
        try {
            local = localLeaves(keys, n, totNumPart, np);
        } catch (IllegalStateException e) {
            localFailure = e;
        }

        // topnode_exchange records of the local leaves
        int ntopLocal = local != null ? local.count()
                : localFailure instanceof Overflow ? LOCAL_OVERFLOW : LOCAL_FAILED;
        int[] ntopList = new int[np];
        c.allgather(new int[] {ntopLocal}, 1, ntopList);
        for (int r = 0; r < np; r++) {
            if (ntopList[r] < 0) {
                // the lowest failing rank: it gives its own message, the others one from its failure code
                String m = r == c.rank() ? localFailure.getMessage()
                        : ntopList[r] == LOCAL_OVERFLOW ? overflow("local", 13213).getMessage()
                        : "the local phase of the top tree failed";
                throw new IllegalStateException("task " + r + ": " + m, r == c.rank() ? localFailure : null);
            }
        }
        byte[] out = new byte[Math.multiplyExact(ntopLocal, RECORD_BYTES)];
        for (int i = 0; i < ntopLocal; i++) {
            ByteView.putLong(out, i * RECORD_BYTES, local.startKey(i));
            ByteView.putInt(out, i * RECORD_BYTES + 8, local.blockCount(i));
            ByteView.putInt(out, i * RECORD_BYTES + 12, 0);
        }

        int[] byteCounts = new int[np];
        int[] byteOffsets = new int[np];
        int ntop = 0;
        for (int r = 0; r < np; r++) {
            byteCounts[r] = Math.multiplyExact(ntopList[r], RECORD_BYTES);
            byteOffsets[r] = Math.multiplyExact(ntop, RECORD_BYTES);
            ntop = Math.addExact(ntop, ntopList[r]);
        }
        byte[] in = new byte[Math.multiplyExact(ntop, RECORD_BYTES)];
        c.allgatherv(out, out.length, in, byteCounts, byteOffsets);

        long[] sk = new long[ntop];
        int[] cnt = new int[ntop];
        for (int i = 0; i < ntop; i++) {
            sk[i] = ByteView.getLong(in, i * RECORD_BYTES);
            cnt[i] = ByteView.getInt(in, i * RECORD_BYTES + 8);
        }
        return global(sk, cnt, ntop, totNumPart, np);
    }

    /** Number of nodes ({@code NTopnodes}). */
    public int numNodes() {
        return numNodes;
    }

    /** Number of leaves ({@code NTopleaves}). */
    public int numLeaves() {
        return numLeaves;
    }

    /** First of the 8 consecutive daughters of node {@code no}, or -1 for a leaf ({@code Daughter}). */
    public int daughter(int no) {
        return daughter[no];
    }

    /**
     * Leaf number of node {@code no} in Peano order ({@code Leaf}); -1 for an internal node (Gadget-2
     * leaves that field unset there).
     */
    public int leaf(int no) {
        return leaf[no];
    }

    /** First Peano-Hilbert key covered by node {@code no} ({@code StartKey}). */
    public long startKey(int no) {
        return startKey[no];
    }

    /** Number of Peano-Hilbert cells covered by node {@code no} ({@code Size}), a power of 8. */
    public long size(int no) {
        return size[no];
    }

    /**
     * Particle count of node {@code no} as summed from the gathered local blocks ({@code Count}). With
     * more than one rank a coarse local block is attributed entirely to the child holding its start key,
     * so this is an approximation of the true count in the node's key range; the root holds
     * {@code totNumPart}.
     */
    public long count(int no) {
        return count[no];
    }

    /**
     * Leaf containing {@code key}: walks down from the root choosing daughter
     * {@code (key - startKey) / (size / 8)} at each level (as {@code domain_countToGo} and
     * {@code domain_sumCost} do).
     *
     * @throws IllegalArgumentException if {@code key} is outside {@code [0, PeanoKey.CELLS)}
     */
    public int leafOf(long key) {
        if (key < 0 || key >= PeanoKey.CELLS) {
            throw new IllegalArgumentException("key " + key + " outside [0, " + PeanoKey.CELLS + ")");
        }
        int no = 0;
        while (daughter[no] >= 0) {
            no = daughter[no] + (int) ((key - startKey[no]) / (size[no] / 8));
        }
        return leaf[no];
    }

    // ------------------------------------------------------------------------------------------------
    // Local phase

    /** Leaves of a local top tree, in node allocation order (not sorted by key). */
    static final class Leaves {
        private final int n;
        private final long[] startKey;
        private final long[] size;
        private final int[] count;

        private Leaves(int n, long[] startKey, long[] size, int[] count) {
            this.n = n;
            this.startKey = startKey;
            this.size = size;
            this.count = count;
        }

        int count() {
            return n;
        }

        long startKey(int i) {
            return startKey[i];
        }

        long size(int i) {
            return size[i];
        }

        int blockCount(int i) {
            return count[i];
        }
    }

    /**
     * Local top tree of {@code keys[0..n)} (first half of {@code domain_determineTopTree} plus
     * {@code domain_topsplit_local}); returns its leaves in node order, as Gadget-2 fills
     * {@code toplist_local}.
     */
    static Leaves localLeaves(long[] keys, int n, long totNumPart, int np) {
        if (n < 0 || n > keys.length) {
            throw new IllegalArgumentException("n " + n + " outside [0, " + keys.length + "]");
        }
        if (np < 1) {
            throw new IllegalArgumentException("np must be at least 1, got " + np);
        }
        long[] sorted = Arrays.copyOf(keys, n);
        Arrays.sort(sorted); // only the values matter, so no ordering rule is needed

        Nodes t = new Nodes();
        t.n = 1;
        t.daughter[0] = -1;
        t.size[0] = PeanoKey.CELLS;
        t.startKey[0] = 0;
        t.count[0] = n;
        t.pstart[0] = 0;

        // C: All.TotNumPart / (TOPNODEFACTOR * NTask * NTask), a double; Count is compared as a double
        double threshold = totNumPart / (TOPNODEFACTOR * np * np);
        splitLocal(t, sorted, 0, 0, threshold);

        int nleaves = 0;
        for (int i = 0; i < t.n; i++) {
            if (t.daughter[i] == -1) {
                nleaves++;
            }
        }
        long[] sk = new long[nleaves];
        long[] sz = new long[nleaves];
        int[] cnt = new int[nleaves];
        for (int i = 0, k = 0; i < t.n; i++) {
            if (t.daughter[i] == -1) { // only use leaves
                sk[k] = t.startKey[i];
                sz[k] = t.size[i];
                cnt[k] = (int) t.count[i]; // topnode_exchange.Count is an int; local counts fit
                k++;
            }
        }
        return new Leaves(nleaves, sk, sz, cnt);
    }

    /** {@code domain_topsplit_local}: splits {@code node} over {@code sorted[Pstart..Pstart+Count)}. */
    private static void splitLocal(Nodes t, long[] sorted, int node, long startkey, double threshold) {
        if (t.size[node] < 8) {
            return;
        }
        t.daughter[node] = t.n;
        for (int i = 0; i < 8; i++) {
            if (t.n >= MAXTOPNODES) {
                throw overflow("local", 13213);
            }
            t.ensure(t.n + 1);
            int sub = t.daughter[node] + i;
            t.size[sub] = t.size[node] / 8;
            t.count[sub] = 0;
            t.daughter[sub] = -1;
            t.startKey[sub] = startkey + i * t.size[sub];
            t.pstart[sub] = t.pstart[node];
            t.n++;
        }

        long subSize = t.size[node] / 8;
        long end = t.pstart[node] + t.count[node];
        for (int p = t.pstart[node]; p < end; p++) {
            long bin = (sorted[p] - startkey) / subSize;
            if (bin < 0 || bin > 7) {
                throw new IllegalStateException("top tree: key " + sorted[p] + " falls in bin " + bin
                        + " of node " + node + " (C: endrun(13123123))");
            }
            int sub = t.daughter[node] + (int) bin;
            if (t.count[sub] == 0) {
                t.pstart[sub] = p;
            }
            t.count[sub]++;
        }

        for (int i = 0; i < 8; i++) {
            int sub = t.daughter[node] + i;
            if (t.count[sub] > threshold) {
                splitLocal(t, sorted, sub, t.startKey[sub], threshold);
            }
        }
    }

    // ------------------------------------------------------------------------------------------------
    // Global phase

    /**
     * Global top tree from the gathered blocks {@code (sk[i], cnt[i])}, {@code i < ntop}, given in
     * gather order (rank-major): second half of {@code domain_determineTopTree} plus
     * {@code domain_topsplit} and {@code domain_walktoptree}.
     *
     * <p>The blocks are sorted by start key; ties are broken by gather position, i.e. by source rank
     * (a total order, so the result does not depend on sort stability). Gadget-2's {@code qsort} leaves
     * ties unspecified, but that cannot change the tree: blocks with the same start key always fall into
     * the same daughter, and only their summed counts and number matter.
     */
    static TopTree global(long[] sk, int[] cnt, int ntop, long totNumPart, int np) {
        if (np < 1) {
            throw new IllegalArgumentException("np must be at least 1, got " + np);
        }
        // A boxed index sort: the 54-bit keys leave 10 bits of a long for the index, fewer than ntop (the
        // gathered blocks of all ranks) may need. It runs only once per decomposition.
        Integer[] order = new Integer[ntop];
        for (int i = 0; i < ntop; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> {
            int r = Long.compare(sk[a], sk[b]);
            return r != 0 ? r : Integer.compare(a, b);
        });
        long[] listKey = new long[ntop];
        int[] listCount = new int[ntop];
        for (int i = 0; i < ntop; i++) {
            listKey[i] = sk[order[i]];
            listCount[i] = cnt[order[i]];
        }

        Nodes t = new Nodes();
        t.n = 1;
        t.daughter[0] = -1;
        t.size[0] = PeanoKey.CELLS;
        t.startKey[0] = 0;
        t.count[0] = totNumPart;
        t.pstart[0] = 0;
        t.blocks[0] = ntop;

        // C: All.TotNumPart / (TOPNODEFACTOR * NTask), a double; Count is compared as a double
        double threshold = totNumPart / (TOPNODEFACTOR * np);
        splitGlobal(t, listKey, listCount, 0, 0, threshold);

        int[] leaf = new int[t.n];
        Arrays.fill(leaf, -1);
        int numLeaves = walk(t, leaf, 0, 0);
        return new TopTree(t, numLeaves, leaf);
    }

    /** {@code domain_topsplit}: splits {@code node} over the blocks {@code [Pstart, Pstart+Blocks)}. */
    private static void splitGlobal(Nodes t, long[] listKey, int[] listCount, int node, long startkey,
            double threshold) {
        if (t.size[node] < 8) {
            return;
        }
        t.daughter[node] = t.n;
        for (int i = 0; i < 8; i++) {
            if (t.n >= MAXTOPNODES) {
                throw overflow("global", 137213);
            }
            t.ensure(t.n + 1);
            int sub = t.daughter[node] + i;
            t.size[sub] = t.size[node] / 8;
            t.count[sub] = 0;
            t.blocks[sub] = 0;
            t.daughter[sub] = -1;
            t.startKey[sub] = startkey + i * t.size[sub];
            t.pstart[sub] = t.pstart[node];
            t.n++;
        }

        long subSize = t.size[node] / 8;
        int end = t.pstart[node] + t.blocks[node];
        for (int p = t.pstart[node]; p < end; p++) {
            long bin = (listKey[p] - startkey) / subSize;
            if (bin < 0 || bin > 7) {
                throw new IllegalStateException("top tree: block key " + listKey[p] + " falls in bin " + bin
                        + " of node " + node + " (C: endrun(77))");
            }
            int sub = t.daughter[node] + (int) bin;
            if (t.blocks[sub] == 0) {
                t.pstart[sub] = p;
            }
            t.count[sub] += listCount[p];
            t.blocks[sub]++;
        }

        for (int i = 0; i < 8; i++) {
            int sub = t.daughter[node] + i;
            if (t.count[sub] > threshold) {
                splitGlobal(t, listKey, listCount, sub, t.startKey[sub], threshold);
            }
        }
    }

    /** {@code domain_walktoptree}: numbers the leaves depth first; returns the next free leaf number. */
    private static int walk(Nodes t, int[] leaf, int no, int next) {
        if (t.daughter[no] == -1) {
            leaf[no] = next;
            return next + 1;
        }
        for (int i = 0; i < 8; i++) {
            next = walk(t, leaf, t.daughter[no] + i, next);
        }
        return next;
    }

    private static IllegalStateException overflow(String phase, int cCode) {
        return new Overflow("top-tree overflow in the " + phase + " phase: more than "
                + MAXTOPNODES + " nodes (MAXTOPNODES; C: endrun(" + cCode + "))");
    }

    /** More than {@link #MAXTOPNODES} nodes. */
    private static final class Overflow extends IllegalStateException {
        private static final long serialVersionUID = 1L;

        Overflow(String message) {
            super(message);
        }
    }

    /** Growable structure-of-arrays node store ({@code struct topnode_data}). */
    private static final class Nodes {
        int n;
        int[] daughter = new int[64];
        int[] pstart = new int[64];
        int[] blocks = new int[64];
        long[] size = new long[64];
        long[] startKey = new long[64];
        long[] count = new long[64];

        void ensure(int capacity) {
            if (capacity <= daughter.length) {
                return;
            }
            int c = Math.min(Math.max(capacity, 2 * daughter.length), MAXTOPNODES);
            daughter = Arrays.copyOf(daughter, c);
            pstart = Arrays.copyOf(pstart, c);
            blocks = Arrays.copyOf(blocks, c);
            size = Arrays.copyOf(size, c);
            startKey = Arrays.copyOf(startKey, c);
            count = Arrays.copyOf(count, c);
        }
    }
}
