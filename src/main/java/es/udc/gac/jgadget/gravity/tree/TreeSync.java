// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_exchange_pseudodata, force_treeupdate_pseudos, force_update_len, force_update_node_len_local, force_update_node_len_toptree, force_update_hmax, force_update_node_hmax_local, force_update_node_hmax_toptree), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;

/**
 * Synchronisation of the top-level nodes of an {@link Octree} across ranks
 * ({@code force_update_pseudoparticles}, {@code force_update_len} and {@code force_update_hmax}).
 *
 * <p>Every rank knows the moments of its own top leaves only; the leaves of other ranks start
 * empty, each holding a pseudo particle. {@link #updatePseudoParticles} sends the moments of the
 * local leaves to every other rank and folds the received ones into the remote leaves and all
 * their ancestors, incrementally as Gadget-2 does. Because each rank sums the top-node moments
 * in its own order, they agree across ranks only to round-off. {@link #updateLengths} enlarges
 * the nodes after a drift without rebuild and sends the side lengths of the local leaves the same
 * way. {@link #updateHmax} raises the gas {@code hmax} of the nodes after the smoothing lengths
 * changed and sends that of the local leaves the same way.
 *
 * <p>All buffers are allocated in the constructor; one instance serves one tree built with one
 * {@link TopLevel}.
 */
public final class TreeSync {

    /** Message tag of the moment exchange ({@code TAG_DMOM}, tags.h). */
    static final int TAG_DMOM = 15;
    /** Message tag of the leaf-length exchange ({@code TAG_NODELEN}, tags.h). */
    static final int TAG_NODELEN = 16;

    private final Communicator c;
    private final Octree tree;
    private final TopLevel top;
    private final Softening softening;
    private final CpuTimers timers;
    /** Smallest {@code p} with {@code size <= 2^p} ({@code PTask}). */
    private final int pTask;
    /** Moments of the local leaves, {@code DomainMoment[DomainMyStart..DomainMyLast]}. */
    private final byte[] sendBuf;
    /** Moments of all top leaves ({@code DomainMoment}); remote slices land at their offsets. */
    private final byte[] table;
    /** Side lengths of the local leaves, {@code DomainTreeNodeLen[DomainMyStart..DomainMyLast]}. */
    private final byte[] lenSendBuf;
    /** Side lengths of all top leaves ({@code DomainTreeNodeLen}); remote slices land at their offsets. */
    private final byte[] lenTable;
    /** {@code hmax} of the local leaves, {@code DomainHmax[DomainMyStart..DomainMyLast]}. */
    private final byte[] hmaxSendBuf;
    /** {@code hmax} of all top leaves ({@code DomainHmax}); every rank's slice lands at its offset. */
    private final byte[] hmaxTable;
    /** Bytes of {@code DomainHmax} contributed by each rank. */
    private final int[] hmaxCounts;
    /** Byte offset of each rank's slice in {@link #hmaxTable}; 0 for an empty slice. */
    private final int[] hmaxDispls;

    private final double[] snew = new double[3];
    private final double[] vsnew = new double[3];
    private final double[] massnew = new double[1];
    private final int[] bitflagsnew = new int[1];
    private final double[] sbuf = new double[3];
    private final double[] vsbuf = new double[3];

    /**
     * @param c         communicator of the decomposition
     * @param tree      tree built with {@code top}
     * @param top       top level of this rank
     * @param softening softening table ({@code All.ForceSoftening}) for the softening-type merge
     * @throws IllegalArgumentException if {@code top} does not give the leaf segments of
     *     {@code c.size()} ranks
     */
    public TreeSync(Communicator c, Octree tree, TopLevel top, Softening softening) {
        this(c, tree, top, softening, null);
    }

    /**
     * @param c         communicator of the decomposition
     * @param tree      tree built with {@code top}
     * @param top       top level of this rank
     * @param softening softening table ({@code All.ForceSoftening}) for the softening-type merge
     * @param timers    receives the time of {@link #updateHmax} ({@code PREDICT}, as accel.c charges
     *                  {@code force_update_hmax} to {@code CPU_Predict}); may be {@code null}
     * @throws IllegalArgumentException if {@code top} does not give the leaf segments of
     *     {@code c.size()} ranks
     */
    public TreeSync(Communicator c, Octree tree, TopLevel top, Softening softening, CpuTimers timers) {
        if (top.numTasks() != c.size()) {
            throw new IllegalArgumentException("top level has leaf segments for " + top.numTasks()
                    + " ranks, communicator " + c.size());
        }
        this.c = c;
        this.tree = tree;
        this.top = top;
        this.softening = softening;
        this.timers = timers;
        int p = 0;
        while ((1 << p) < c.size()) {
            p++;
        }
        this.pTask = p;
        int own = Math.max(0, top.myLast() - top.myStart() + 1);
        this.sendBuf = new byte[own * DomainMomentCodec.BYTES];
        this.table = new byte[top.numLeaves() * DomainMomentCodec.BYTES];
        this.lenSendBuf = new byte[own * Double.BYTES];
        this.lenTable = new byte[top.numLeaves() * Double.BYTES];
        this.hmaxSendBuf = new byte[own * Double.BYTES];
        this.hmaxTable = new byte[top.numLeaves() * Double.BYTES];
        this.hmaxCounts = new int[c.size()];
        this.hmaxDispls = new int[c.size()];
        for (int r = 0; r < c.size(); r++) {
            int leaves = Math.max(0, top.lastOf(r) - top.startOf(r) + 1);
            hmaxCounts[r] = leaves * Double.BYTES;
            // an empty slice uses offset 0: start * 8 may equal the table length, invalid under real MPI
            hmaxDispls[r] = leaves == 0 ? 0 : top.startOf(r) * Double.BYTES;
        }
    }

    /** Throws if the tree was (re)built with a top level other than this instance's. */
    private void checkTopLevel() {
        if (tree.topLevel() != top) {
            throw new RankLocalException("the tree was built with another top level");
        }
    }

    /**
     * Sends {@code send} (this rank's slice) to every other rank and receives each partner's slice
     * of {@code bytesPerLeaf * leaves} bytes into {@code recv} at the offset of its first leaf, in
     * the {@code ThisTask ^ level} order of Gadget-2. Ranks without leaves send and receive empty
     * slices.
     */
    private void exchange(byte[] send, byte[] recv, int bytesPerLeaf, int tag, String what) {
        final int rank = c.rank();
        final int size = c.size();
        for (int level = 1; level < (1 << pTask); level++) {
            int partner = rank ^ level;
            if (partner >= size) {
                continue;
            }
            int start = top.startOf(partner);
            int expected = (top.lastOf(partner) - start + 1) * bytesPerLeaf;
            // an empty slice uses offset 0: start * bytesPerLeaf may equal recv.length, invalid under real MPI
            int got = c.sendrecv(send, 0, send.length, partner, tag, recv, expected == 0 ? 0 : start * bytesPerLeaf,
                    expected, partner, tag);
            if (got != expected) {
                throw new RankLocalException("rank " + partner + " sent " + got + " bytes of " + what + ", "
                        + expected + " expected");
            }
        }
    }

    /**
     * {@code force_update_pseudoparticles}: exchanges the moments of the local top leaves
     * ({@code force_exchange_pseudodata}) and updates the remote leaves and their ancestors
     * ({@code force_treeupdate_pseudos}). Collective.
     *
     * @throws RankLocalException if the tree was built with another top level or a partner sends
     *     a slice of the wrong size
     */
    public void updatePseudoParticles() {
        checkTopLevel();
        exchangePseudoData();
        updatePseudos();
    }

    /** {@code force_exchange_pseudodata} (forcetree.c:684-727). */
    private void exchangePseudoData() {
        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final double[] sx = tree.sx();
        final double[] sy = tree.sy();
        final double[] sz = tree.sz();
        final double[] vx = tree.vx();
        final double[] vy = tree.vy();
        final double[] vz = tree.vz();
        final double[] mass = tree.mass();
        final int[] bitflags = tree.bitflags();
        final int myStart = top.myStart();
        for (int i = myStart; i <= top.myLast(); i++) {
            int k = domainNodeIndex[i] - base;
            sbuf[0] = sx[k];
            sbuf[1] = sy[k];
            sbuf[2] = sz[k];
            vsbuf[0] = vx[k];
            vsbuf[1] = vy[k];
            vsbuf[2] = vz[k];
            DomainMomentCodec.pack(sendBuf, (i - myStart) * DomainMomentCodec.BYTES, sbuf, vsbuf, mass[k],
                    bitflags[k]);
        }
        exchange(sendBuf, table, DomainMomentCodec.BYTES, TAG_DMOM, "top-leaf moments");
    }

    /** {@code force_treeupdate_pseudos} (forcetree.c:732-827). */
    private void updatePseudos() {
        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final int[] father = tree.father();
        final double[] sx = tree.sx();
        final double[] sy = tree.sy();
        final double[] sz = tree.sz();
        final double[] vx = tree.vx();
        final double[] vy = tree.vy();
        final double[] vz = tree.vz();
        final double[] mass = tree.mass();
        final int[] bitflags = tree.bitflags();
        final int nLeaves = top.numLeaves();
        for (int i = 0; i < nLeaves; i++) {
            if (top.isLocal(i)) {
                continue;
            }
            int no = domainNodeIndex[i];
            int k = no - base;
            // The leaf's values before the walk, reused for every ancestor.
            final double sold0 = sx[k];
            final double sold1 = sy[k];
            final double sold2 = sz[k];
            final double vsold0 = vx[k];
            final double vsold1 = vy[k];
            final double vsold2 = vz[k];
            final double massold = mass[k];

            DomainMomentCodec.unpack(table, i * DomainMomentCodec.BYTES, snew, vsnew, massnew, bitflagsnew);
            final double mnew = massnew[0];
            int maxsofttype = (bitflagsnew[0] >> 2) & 7;
            int diffsoftflag = (bitflagsnew[0] >> 5) & 1;

            do {
                k = no - base;
                double m = mass[k];
                double mm = m + mnew - massold;
                if (mm > 0) {
                    sx[k] = (m * sx[k] + mnew * snew[0] - massold * sold0) / mm;
                    sy[k] = (m * sy[k] + mnew * snew[1] - massold * sold1) / mm;
                    sz[k] = (m * sz[k] + mnew * snew[2] - massold * sold2) / mm;
                    vx[k] = (m * vx[k] + mnew * vsnew[0] - massold * vsold0) / mm;
                    vy[k] = (m * vy[k] + mnew * vsnew[1] - massold * vsold1) / mm;
                    vz[k] = (m * vz[k] + mnew * vsnew[2] - massold * vsold2) / mm;
                }
                mass[k] = mm;

                int bf = bitflags[k];
                int nodeType = (bf >> 2) & 7;
                diffsoftflag |= (bf >> 5) & 1;
                if (maxsofttype == Octree.NO_SOFT_TYPE) {
                    maxsofttype = nodeType;
                } else if (nodeType != Octree.NO_SOFT_TYPE) {
                    if (softening.force(nodeType) > softening.force(maxsofttype)) {
                        maxsofttype = nodeType;
                        diffsoftflag = 1;
                    } else if (softening.force(nodeType) < softening.force(maxsofttype)) {
                        diffsoftflag = 1;
                    }
                }
                bitflags[k] = (bf & 3) + 4 * maxsofttype + 32 * diffsoftflag;

                no = father[k];
            } while (no >= 0);
        }
    }

    /**
     * {@code force_update_len} (forcetree.c:885-917) after a drift without rebuild: enlarges the
     * nodes of this rank so that they contain their particles and daughters again
     * ({@code force_update_node_len_local}, through the top nodes up to the root), sends the side
     * lengths of the local top leaves ({@code DomainTreeNodeLen}) to every other rank and enlarges
     * the remote leaves and their ancestors ({@code force_update_node_len_toptree}). Lengths only
     * grow. Collective.
     *
     * @throws RankLocalException if the tree was built with another top level or a partner sends
     *     a slice of the wrong size
     */
    public void updateLengths() {
        checkTopLevel();
        tree.updateLen();

        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final double[] len = tree.len();
        final int myStart = top.myStart();
        for (int i = myStart; i <= top.myLast(); i++) {
            ByteView.putDouble(lenSendBuf, (i - myStart) * Double.BYTES, len[domainNodeIndex[i] - base]);
        }
        exchange(lenSendBuf, lenTable, Double.BYTES, TAG_NODELEN, "top-leaf lengths");
        updateNodeLenTopTree();
    }

    /** {@code force_update_node_len_toptree} (forcetree.c:970-1002). */
    private void updateNodeLenTopTree() {
        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final int[] father = tree.father();
        final double[] cx = tree.cx();
        final double[] len = tree.len();
        final int nLeaves = top.numLeaves();
        for (int i = 0; i < nLeaves; i++) {
            if (top.isLocal(i)) {
                continue;
            }
            int no = domainNodeIndex[i] - base;
            double leafLen = ByteView.getDouble(lenTable, i * Double.BYTES);
            if (len[no] < leafLen) {
                len[no] = leafLen;
            }
            // As in C, the ancestors are visited even if the leaf did not grow, and only the x
            // offset of the centers is used.
            int p = father[no];
            while (p >= 0) {
                int pk = p - base;
                double distmax = Math.abs(cx[pk] - cx[no]);
                distmax = distmax + distmax + len[no];
                if (0.999999 * distmax > len[pk]) {
                    len[pk] = distmax;
                    no = pk;
                    p = father[pk];
                } else {
                    break;
                }
            }
        }
    }

    /**
     * {@code force_update_hmax} (forcetree.c:1014-1047), to run after the smoothing lengths changed
     * (after {@code density}): raises the {@code hmax} of the parent node of every local gas
     * particle and of its ancestors ({@code force_update_node_hmax_local}), gathers the
     * {@code hmax} of the local top leaves of every rank ({@code DomainHmax}; one
     * {@code allgatherv}, equivalent to the {@code ThisTask ^ level} exchange of Gadget-2) and
     * raises the remote leaves and their ancestors ({@code force_update_node_hmax_toptree}).
     * Values only grow. The time is charged to {@link CpuTimers.Category#PREDICT}, as accel.c does.
     * Collective.
     *
     * <p>Invariant: afterwards, for every node of the tree, {@code hmax >= } the largest
     * {@code hsml} of the gas particles below it, the gas particles of other ranks included through
     * the top leaves; for the nodes below the local top leaves, right after a build, it is equal.
     *
     * <p>Also required after every tree rebuild and before {@code hmax} is read: a rebuild resets the
     * {@code hmax} of the remote top-level leaves (their pseudo particles add nothing) and of their
     * ancestors to what the local gas implies, i.e. without the gas of other ranks.
     *
     * @param p the particles of the last build of the tree; its first {@code gasCount()} are gas
     * @throws RankLocalException if the tree was built with another top level, with other particles
     *     or with fewer particles than {@code p.gasCount()}
     */
    public void updateHmax(Particles p) {
        long t0 = CpuTimers.start();
        checkTopLevel();
        if (p != tree.particles()) {
            throw new RankLocalException("updateHmax on particles other than those of the last build");
        }
        if (p.gasCount() > tree.numPart()) {
            throw new RankLocalException("gas count " + p.gasCount() + " exceeds the " + tree.numPart()
                    + " particles of the last build");
        }
        updateNodeHmaxLocal(p);

        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final double[] hmax = tree.hmax();
        final int myStart = top.myStart();
        for (int i = myStart; i <= top.myLast(); i++) {
            ByteView.putDouble(hmaxSendBuf, (i - myStart) * Double.BYTES, hmax[domainNodeIndex[i] - base]);
        }
        c.allgatherv(hmaxSendBuf, hmaxSendBuf.length, hmaxTable, hmaxCounts, hmaxDispls);
        updateNodeHmaxTopTree();
        if (timers != null) {
            timers.stop(CpuTimers.Category.PREDICT, t0);
        }
    }

    /** {@code force_update_node_hmax_local} (forcetree.c:1051-1080). */
    private void updateNodeHmaxLocal(Particles p) {
        final int base = tree.firstNode();
        final int[] particleFather = tree.particleFather();
        final int[] father = tree.father();
        final double[] hmax = tree.hmax();
        final double[] hsml = p.hsml();
        final int nGas = p.gasCount();
        for (int i = 0; i < nGas; i++) {
            int no = particleFather[i] - base;
            if (hsml[i] > hmax[no]) {
                hmax[no] = hsml[i];
                raiseAncestors(no, base, father, hmax);
            }
        }
    }

    /** {@code force_update_node_hmax_toptree} (forcetree.c:1087-1115). */
    private void updateNodeHmaxTopTree() {
        final int base = tree.firstNode();
        final int[] domainNodeIndex = tree.domainNodeIndex();
        final int[] father = tree.father();
        final double[] hmax = tree.hmax();
        final int nLeaves = top.numLeaves();
        for (int i = 0; i < nLeaves; i++) {
            if (top.isLocal(i)) {
                continue;
            }
            int no = domainNodeIndex[i] - base;
            double leafHmax = ByteView.getDouble(hmaxTable, i * Double.BYTES);
            if (hmax[no] < leafHmax) {
                hmax[no] = leafHmax;
            }
            // As in C, the ancestors are visited even if the leaf did not grow.
            raiseAncestors(no, base, father, hmax);
        }
    }

    /**
     * Raises the {@code hmax} of the ancestors of node position {@code no} to its own, walking up
     * while it increases.
     */
    private static void raiseAncestors(int no, int base, int[] father, double[] hmax) {
        int p = father[no];
        while (p >= 0) {
            int pk = p - base;
            if (hmax[no] > hmax[pk]) {
                hmax[pk] = hmax[no];
                no = pk;
                p = father[pk];
            } else {
                break;
            }
        }
    }
}
