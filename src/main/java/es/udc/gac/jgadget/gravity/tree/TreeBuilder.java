// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treebuild, force_update_node_recursive), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.domain.PeanoKey;
import es.udc.gac.jgadget.domain.TopTree;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Construction of an {@link Octree} ({@code force_treebuild}): root cube and empty top nodes
 * from the {@link TopLevel} ({@code force_create_empty_nodes}), insertion of every particle
 * below its top leaf ({@code force_treebuild_single}), pseudo particles for the top leaves of
 * other ranks ({@code force_insert_pseudo_particles}), multipole moments with the
 * {@code next}/{@code sibling} links ({@code force_update_node_recursive}) and the top-node flags
 * ({@code force_flag_localnodes}).
 *
 * <p><b>Coincident particles.</b> When a new node would be smaller than {@code 1e-3} times the
 * force softening of the particle being inserted, Gadget-2 puts the particle already there into
 * a random daughter slot ({@code ranlxd}, seeded from {@code (0xffff & ID) + GravCost}). Here the
 * slot is deterministic: {@code ((0xffff & id) + (long) gravCost) mod 8} of the particle being
 * inserted, advanced by one (mod 8) if it equals the slot that particle takes geometrically.
 * The two particles therefore always end in different slots, so every coincident insertion
 * costs exactly one node and the build terminates. As in Gadget-2, {@code gravCost} of the
 * particle being inserted is incremented. The multipole moments stay exact; only the geometric
 * containment of such particles in their (tiny) daughter cubes is lost.
 */
final class TreeBuilder {

    private final Octree t;
    /** Last index linked by {@link #updateNodeRecursive}, as the static {@code last} in C. */
    private int last;
    /** Nodes used so far ({@code numnodes}). */
    private int numNodes;
    /** Next free node index ({@code nfree}). */
    private int nfree;

    TreeBuilder(Octree t) {
        this.t = t;
    }

    /**
     * Builds the tree from particles {@code 0..numPart-1} below the top level {@code top};
     * returns the number of nodes used.
     */
    int build(Particles p, int numPart, TopLevel top) {
        final int base = t.firstNode();
        final int maxNodes = t.maxNodes();
        final double[] pos = p.pos();
        final double[] cx = t.cx();
        final double[] cy = t.cy();
        final double[] cz = t.cz();
        final double[] len = t.len();
        final int[] suns = t.suns();
        final int[] domainNodeIndex = t.domainNodeIndex();
        final Softening softening = t.softening();

        // Empty root node (DomainLen, DomainCenter).
        len[0] = top.rootLen();
        cx[0] = top.rootCenter(0);
        cy[0] = top.rootCenter(1);
        cz[0] = top.rootCenter(2);
        for (int j = 0; j < 8; j++) {
            suns[j] = -1;
        }
        numNodes = 1;
        nfree = base + 1;

        // Empty nodes of the top tree. C leaves DomainNodeIndex unset when the top tree is a
        // single leaf; here that leaf is the root.
        TopTree topTree = top.topTree();
        if (topTree == null || topTree.daughter(0) < 0) {
            domainNodeIndex[0] = base;
        } else {
            createEmptyNodes(topTree, base, 0, 1, 0, 0, 0);
        }

        // Insert the particles.
        for (int i = 0; i < numPart; i++) {
            double epsilon = softening.force(p.type()[i]);
            double px = pos[3 * i];
            double py = pos[3 * i + 1];
            double pz = pos[3 * i + 2];
            int th = domainNodeIndex[localLeafOf(top, pos, i)];
            int parent = -1;
            int subnode = 0;

            while (true) {
                if (th >= base) { // internal node
                    int k = th - base;
                    subnode = octant(px, py, pz, k);
                    int nn = suns[8 * k + subnode];
                    if (nn >= 0) {
                        parent = th;
                        th = nn;
                    } else {
                        suns[8 * k + subnode] = i;
                        break;
                    }
                } else {
                    // Leaf holding a single particle: create a new internal node.
                    int pk = parent - base;
                    int nk = nfree - base;
                    suns[8 * pk + subnode] = nfree;

                    len[nk] = 0.5 * len[pk];
                    double lenhalf = 0.25 * len[pk];
                    cx[nk] = (subnode & 1) != 0 ? cx[pk] + lenhalf : cx[pk] - lenhalf;
                    cy[nk] = (subnode & 2) != 0 ? cy[pk] + lenhalf : cy[pk] - lenhalf;
                    cz[nk] = (subnode & 4) != 0 ? cz[pk] + lenhalf : cz[pk] - lenhalf;
                    for (int j = 0; j < 8; j++) {
                        suns[8 * nk + j] = -1;
                    }

                    subnode = octant(pos[3 * th], pos[3 * th + 1], pos[3 * th + 2], nk);
                    if (len[nk] < 1.0e-3 * epsilon) {
                        subnode = rerouteSubnode(p, i, octant(px, py, pz, nk));
                    }
                    suns[8 * nk + subnode] = th;

                    th = nfree; // resume inserting particle i at the new node

                    numNodes++;
                    nfree++;

                    if (numNodes >= maxNodes) {
                        throw new RankLocalException("maximum number " + maxNodes
                                + " of tree-nodes reached for particle " + i);
                    }
                }
            }
        }

        insertPseudoParticles(top);

        // Multipole moments and walk links.
        last = -1;
        updateNodeRecursive(p, base, -1, -1);
        if (last >= base + maxNodes) { // a pseudo particle
            t.nextNode()[last - maxNodes] = -1;
        } else if (last >= base) {
            t.next()[last - base] = -1;
        } else {
            t.nextNode()[last] = -1;
        }

        flagLocalNodes(top);
        return numNodes;
    }

    /**
     * Creates the empty daughters of node {@code no} for top-tree node {@code topNode}, which
     * covers the cube {@code (x, y, z)} at level {@code bits - 1}, and recurses into them;
     * records the node of every top leaf in {@code domainNodeIndex}
     * ({@code force_create_empty_nodes}). The daughters of a top-tree node are in Peano order,
     * so octant {@code i + 2j + 4k} maps to daughter {@code 7 & key(2x+i, 2y+j, 2z+k, bits)}.
     * Recursion depth is the top-tree depth.
     */
    private void createEmptyNodes(TopTree topTree, int no, int topNode, int bits, int x, int y, int z) {
        final int base = t.firstNode();
        final int[] suns = t.suns();
        final double[] cx = t.cx();
        final double[] cy = t.cy();
        final double[] cz = t.cz();
        final double[] len = t.len();
        int daughter = topTree.daughter(topNode);
        if (daughter < 0) {
            return;
        }
        int k = no - base;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                for (int kk = 0; kk < 2; kk++) {
                    int sub = 7 & (int) PeanoKey.key((x << 1) + i, (y << 1) + j, (z << 1) + kk, bits);
                    int count = i + 2 * j + 4 * kk;
                    int nk = nfree - base;
                    suns[8 * k + count] = nfree;

                    len[nk] = 0.5 * len[k];
                    cx[nk] = cx[k] + (2 * i - 1) * 0.25 * len[k];
                    cy[nk] = cy[k] + (2 * j - 1) * 0.25 * len[k];
                    cz[nk] = cz[k] + (2 * kk - 1) * 0.25 * len[k];
                    for (int n = 0; n < 8; n++) {
                        suns[8 * nk + n] = -1;
                    }

                    if (topTree.daughter(daughter + sub) == -1) {
                        t.domainNodeIndex()[topTree.leaf(daughter + sub)] = nfree;
                    }

                    nfree++;
                    numNodes++;

                    if (numNodes >= t.maxNodes()) {
                        throw new RankLocalException("maximum number " + t.maxNodes()
                                + " of tree-nodes reached in create empty nodes");
                    }

                    createEmptyNodes(topTree, nfree - 1, daughter + sub, bits + 1,
                            2 * x + i, 2 * y + j, 2 * z + kk);
                }
            }
        }
    }

    /**
     * Attaches a pseudo particle (index {@code pseudoBase + leaf}) for every top leaf of another
     * rank, walking from the root by the centre of the leaf's node to the first empty slot, which
     * is octant 0 of that (empty) leaf node ({@code force_insert_pseudo_particles}).
     */
    private void insertPseudoParticles(TopLevel top) {
        final int base = t.firstNode();
        final int pseudoBase = t.pseudoBase();
        final int[] suns = t.suns();
        final int[] domainNodeIndex = t.domainNodeIndex();
        for (int leaf = 0; leaf < top.numLeaves(); leaf++) {
            if (top.isLocal(leaf)) {
                continue;
            }
            int index = domainNodeIndex[leaf] - base;
            double sx = t.cx()[index];
            double sy = t.cy()[index];
            double sz = t.cz()[index];
            int th = base;
            while (true) {
                if (th < base || th >= pseudoBase) {
                    throw new RankLocalException("pseudo particle of top leaf " + leaf
                            + " reached index " + th + " instead of an empty slot");
                }
                int k = th - base;
                int subnode = octant(sx, sy, sz, k);
                int nn = suns[8 * k + subnode];
                if (nn >= 0) {
                    th = nn;
                } else {
                    suns[8 * k + subnode] = pseudoBase + leaf;
                    break;
                }
            }
        }
    }

    /**
     * Sets bit 0 on every top leaf node and its ancestors, and bit 1 on the local top leaf nodes
     * and their ancestors, whether they hold particles or not ({@code force_flag_localnodes}, whose
     * {@code mass > 0} test is commented out in C).
     */
    private void flagLocalNodes(TopLevel top) {
        final int base = t.firstNode();
        final int[] bitflags = t.bitflags();
        final int[] father = t.father();
        final int[] domainNodeIndex = t.domainNodeIndex();
        for (int leaf = 0; leaf < top.numLeaves(); leaf++) {
            for (int no = domainNodeIndex[leaf]; no >= 0; no = father[no - base]) {
                if ((bitflags[no - base] & 1) != 0) {
                    break;
                }
                bitflags[no - base] |= 1;
            }
        }
        for (int leaf = top.myStart(); leaf <= top.myLast(); leaf++) {
            for (int no = domainNodeIndex[leaf]; no >= 0; no = father[no - base]) {
                if ((bitflags[no - base] & 2) != 0) {
                    break;
                }
                bitflags[no - base] |= 2;
            }
        }
    }

    /**
     * The top leaf of local particle {@code i}, which must be a leaf of this rank: after a domain
     * decomposition every local particle lies in one. A particle outside the domain of the top level
     * (a key out of range for a stale extent) or in a leaf of another rank is a broken invariant of
     * this rank alone.
     *
     * @throws RankLocalException if the particle is not in a local top leaf
     */
    private static int localLeafOf(TopLevel top, double[] pos, int i) {
        int leaf;
        try {
            leaf = top.leafOf(pos, i);
        } catch (IllegalArgumentException e) {
            throw new RankLocalException("particle " + i + " is outside the domain of the top level: "
                    + e.getMessage());
        }
        if (!top.isLocal(leaf)) {
            throw new RankLocalException("particle " + i + " lies in top leaf " + leaf + " of task " + top.task(leaf)
                    + ", not in a local one");
        }
        return leaf;
    }

    /** Daughter slot of a point in node position {@code k}: bit 0/1/2 set if above the center in x/y/z. */
    private int octant(double x, double y, double z, int k) {
        int s = 0;
        if (x > t.cx()[k]) {
            s += 1;
        }
        if (y > t.cy()[k]) {
            s += 2;
        }
        if (z > t.cz()[k]) {
            s += 4;
        }
        return s;
    }

    /**
     * Deterministic replacement of Gadget-2's random slot for coincident particles (see the class
     * comment). {@code i} is the particle being inserted and {@code taken} the slot it will take.
     */
    private static int rerouteSubnode(Particles p, int i, int taken) {
        double[] gravCost = p.gravCost();
        int s = (int) Math.floorMod((0xffff & p.id()[i]) + (long) gravCost[i], 8L);
        gravCost[i] += 1;
        if (s == taken) {
            s = (s + 1) & 7;
        }
        return s;
    }

    /**
     * Computes mass, center of mass, velocity, softening flags and gas {@code hmax} of node
     * {@code no} and its subtree, and threads the {@code next}/{@code sibling}/{@code father} links
     * ({@code force_update_node_recursive}). {@code hmax} is the largest {@code hsml} of the gas
     * particles ({@code index < gasCount}) below the node (forcetree.c:464, 510-511, 590-592, 635).
     * Pseudo particles are only linked: their mass is still zero and they add nothing to
     * {@code hmax}, so the top leaves of other ranks keep {@code hmax = 0} until
     * {@link TreeSync#updateHmax}. Recursion depth is the tree depth.
     */
    private void updateNodeRecursive(Particles p, int no, int sib, int fatherNode) {
        final int base = t.firstNode();
        final int pseudoBase = t.pseudoBase();
        link(no);
        if (no < base) { // a particle
            t.particleFather()[no] = fatherNode;
            return;
        }
        if (no >= pseudoBase) { // a pseudo particle
            return;
        }

        final int k = no - base;
        final int[] suns = t.suns();
        final double[] nodeMass = t.mass();
        final double[] pmass = p.mass();
        final double[] pos = p.pos();
        final double[] vel = p.vel();
        final byte[] type = p.type();
        final double[] hsml = p.hsml();
        final int gasCount = p.gasCount();
        final Softening softening = t.softening();

        double mass = 0;
        double s0 = 0;
        double s1 = 0;
        double s2 = 0;
        double vs0 = 0;
        double vs1 = 0;
        double vs2 = 0;
        int maxsofttype = Octree.NO_SOFT_TYPE;
        int diffsoftflag = 0;
        double hmax = 0;

        for (int j = 0; j < 8; j++) {
            int q = suns[8 * k + j];
            if (q < 0) {
                continue;
            }
            // Next occupied slot on the same level, or the parent's sibling.
            int nextsib = sib;
            for (int jj = j + 1; jj < 8; jj++) {
                if (suns[8 * k + jj] >= 0) {
                    nextsib = suns[8 * k + jj];
                    break;
                }
            }

            updateNodeRecursive(p, q, nextsib, no);

            int sofType;
            if (q >= pseudoBase) { // a pseudo particle: mass still zero, nothing to add
                continue;
            } else if (q >= base) { // an internal node
                int qk = q - base;
                double m = nodeMass[qk];
                mass += m;
                s0 += m * t.sx()[qk];
                s1 += m * t.sy()[qk];
                s2 += m * t.sz()[qk];
                vs0 += m * t.vx()[qk];
                vs1 += m * t.vy()[qk];
                vs2 += m * t.vz()[qk];
                if (t.hmax()[qk] > hmax) {
                    hmax = t.hmax()[qk];
                }

                int flags = t.bitflags()[qk];
                diffsoftflag |= (flags >> 5) & 1;
                sofType = Octree.maxSoftType(flags);
                if (maxsofttype == Octree.NO_SOFT_TYPE) {
                    maxsofttype = sofType;
                    continue;
                }
                if (sofType == Octree.NO_SOFT_TYPE) {
                    continue;
                }
            } else { // a particle
                double m = pmass[q];
                mass += m;
                s0 += m * pos[3 * q];
                s1 += m * pos[3 * q + 1];
                s2 += m * pos[3 * q + 2];
                vs0 += m * vel[3 * q];
                vs1 += m * vel[3 * q + 1];
                vs2 += m * vel[3 * q + 2];
                // Before the softening merge, whose first child ends in continue.
                if (q < gasCount && hsml[q] > hmax) {
                    hmax = hsml[q];
                }

                sofType = type[q];
                if (maxsofttype == Octree.NO_SOFT_TYPE) {
                    maxsofttype = sofType;
                    continue;
                }
            }
            if (softening.force(sofType) > softening.force(maxsofttype)) {
                maxsofttype = sofType;
                diffsoftflag = 1;
            } else if (softening.force(sofType) < softening.force(maxsofttype)) {
                diffsoftflag = 1;
            }
        }

        if (mass != 0) {
            s0 /= mass;
            s1 /= mass;
            s2 /= mass;
            vs0 /= mass;
            vs1 /= mass;
            vs2 /= mass;
        } else {
            s0 = t.cx()[k];
            s1 = t.cy()[k];
            s2 = t.cz()[k];
        }

        t.sx()[k] = s0;
        t.sy()[k] = s1;
        t.sz()[k] = s2;
        nodeMass[k] = mass;
        t.bitflags()[k] = 4 * maxsofttype + 32 * diffsoftflag;
        t.vx()[k] = vs0;
        t.vy()[k] = vs1;
        t.vz()[k] = vs2;
        t.hmax()[k] = hmax;
        t.sibling()[k] = sib;
        t.father()[k] = fatherNode;
    }

    /** Sets the {@code next} link of the previously visited index to {@code no}. */
    private void link(int no) {
        if (last >= 0) {
            if (last >= t.pseudoBase()) {
                t.nextNode()[last - t.maxNodes()] = no;
            } else if (last >= t.firstNode()) {
                t.next()[last - t.firstNode()] = no;
            } else {
                t.nextNode()[last] = no;
            }
        }
        last = no;
    }
}
