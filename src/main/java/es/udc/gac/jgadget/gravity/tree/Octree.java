// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c, domain.c; predict.c: move_particles; timestep.c: advance_and_find_timesteps; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Local gravitational oct-tree in structure-of-arrays form (Gadget-2's {@code Nodes},
 * {@code Extnodes}, {@code Nextnode} and {@code Father}).
 *
 * <p>Index convention, as in Gadget-2: an index {@code no < firstNode()} is a particle;
 * {@code no >= firstNode()} is a tree node, stored at position {@code no - firstNode()} of the
 * node arrays ({@link #cx()}, {@link #len()}, {@link #next()}, ...). {@code firstNode()} is the
 * particle store capacity ({@code All.MaxPart}), so node indices do not depend on the current
 * particle count. The root is {@link #rootNode()} {@code == firstNode()}. An index
 * {@code no >= pseudoBase()} ({@code All.MaxPart + MaxNodes}) is the pseudo particle of top leaf
 * {@code no - pseudoBase()}, which stands for a top leaf of another rank; its successor in the
 * walk is {@code nextNode()[no - maxNodes()]}.
 *
 * <p>Tree walk: start at the root and follow {@code next} (the node array {@link #next()} for
 * nodes, {@link #nextNode()} for particles) to open a node, or {@link #sibling()} to skip it;
 * {@code -1} ends the walk.
 *
 * <p>The root cube and the top nodes come from a {@link TopLevel}: the top tree of the domain
 * decomposition is created first as empty nodes ({@code force_create_empty_nodes}), the local
 * particles are inserted below their top leaf, and every top leaf of another rank gets a pseudo
 * particle of mass 0 ({@code force_insert_pseudo_particles}). Bits 0 and 1 of {@link #bitflags()}
 * flag the top nodes and those on the path of a local top leaf ({@code force_flag_localnodes}).
 * {@link TopLevel#single} gives the one-process tree with a single top leaf at the root. Leaves
 * are individual particles. Arrays are allocated once; {@link #rebuild} and {@link #updateLen} do
 * not allocate.
 */
public final class Octree {

    /** Sentinel of {@link #maxSoftType} for nodes without particles. */
    public static final int NO_SOFT_TYPE = 7;

    /** Maximum number of top leaves, hence of pseudo particles ({@code MAXTOPNODES}). */
    public static final int MAXTOPNODES = 200000;

    private final Softening softening;
    private final int firstNode;
    private final int maxNodes;
    private int numNodes;
    private int numTopLeaves;
    private TopLevel topLevel;
    /** Particles of the last build ({@code P}); read by {@link #kickNodes} and {@link #updateLen()}. */
    private Particles particles;
    /** Number of particles of the last build ({@code NumPart}). */
    private int numPart;

    private final double[] cx;
    private final double[] cy;
    private final double[] cz;
    private final double[] len;
    private final double[] mass;
    private final double[] sx;
    private final double[] sy;
    private final double[] sz;
    private final double[] vx;
    private final double[] vy;
    private final double[] vz;
    private final double[] hmax;
    private final int[] suns;
    private final int[] next;
    private final int[] sibling;
    private final int[] father;
    private final int[] bitflags;

    private final int[] nextNode;
    private final int[] particleFather;
    private final int[] domainNodeIndex;

    private final TreeBuilder builder;

    private Octree(Softening softening, int maxPart, int maxNodes) {
        this.softening = softening;
        this.firstNode = maxPart;
        this.maxNodes = maxNodes;
        int n = maxNodes + 1; // as force_treeallocate: MaxNodes + 1 nodes
        cx = new double[n];
        cy = new double[n];
        cz = new double[n];
        len = new double[n];
        mass = new double[n];
        sx = new double[n];
        sy = new double[n];
        sz = new double[n];
        vx = new double[n];
        vy = new double[n];
        vz = new double[n];
        hmax = new double[n];
        suns = new int[8 * n];
        next = new int[n];
        sibling = new int[n];
        father = new int[n];
        bitflags = new int[n];
        // Pseudo particle no >= firstNode + maxNodes uses nextNode[no - maxNodes], as C's Nextnode
        // of All.MaxPart + MAXTOPNODES entries.
        nextNode = new int[maxPart + MAXTOPNODES];
        particleFather = new int[maxPart];
        domainNodeIndex = new int[MAXTOPNODES];
        builder = new TreeBuilder(this);
    }

    /**
     * Allocates and builds a one-process tree: {@link #build(Particles, Softening, int, double,
     * TopLevel)} with {@link TopLevel#single}.
     *
     * @throws RankLocalException if the tree needs more than {@code MaxNodes} nodes
     */
    public static Octree build(Particles p, Softening softening, int numPart, double treeAllocFactor) {
        return build(p, softening, numPart, treeAllocFactor, TopLevel.single(p, numPart));
    }

    /**
     * Allocates a tree for {@code p} ({@code force_treeallocate} with
     * {@code MaxNodes = max(1, treeAllocFactor * MaxPart)}, where {@code MaxPart = p.capacity()}) and
     * builds it from the first {@code numPart} particles below the top level {@code top}.
     *
     * @throws RankLocalException if the tree needs more than {@code MaxNodes} nodes or the top
     *     level has more than {@link #MAXTOPNODES} leaves
     */
    public static Octree build(Particles p, Softening softening, int numPart, double treeAllocFactor,
            TopLevel top) {
        Octree t = new Octree(softening, p.capacity(), maxNodes(treeAllocFactor, p.capacity()));
        t.rebuild(p, numPart, top);
        return t;
    }

    private static int maxNodes(double treeAllocFactor, int maxPart) {
        if (!(treeAllocFactor > 0)) {
            throw new IllegalArgumentException("treeAllocFactor must be positive: " + treeAllocFactor);
        }
        // At least one node, the root: with MaxNodes = 0 the root index would coincide with the
        // first pseudo-particle index (All.MaxPart + MaxNodes) and be treated as one.
        return Math.max(1, (int) (treeAllocFactor * maxPart));
    }

    /**
     * Writes the tree as it is now, drifted and kicked since its build ({@code Nodes}, {@code Extnodes}, {@code Father},
     * {@code Nextnode}, {@code DomainNodeIndex}). The particles and the top level are saved by their owners.
     *
     * <p>The links are written without the capacities ({@code MaxPart}, {@code MaxNodes}) that the indices contain, so
     * that they may change when the run is resumed: {@code -1} for none, {@code i} for particle {@code i},
     * {@code numPart + k} for the node at position {@code k} ({@code no - firstNode()}), and
     * {@code numPart + numNodes + leaf} for the pseudo particle of {@code leaf} ({@code no - pseudoBase()}). C saves the
     * indices and shifts them when it reads, wrongly for {@code Nextnode} of the particles (restart.c:219).
     *
     * <p>The pseudo particles of the local top leaves are not part of the walk: their {@code nextNode} is whatever an
     * earlier build left there, so it is not written.
     */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(numPart);
        out.writeInt(numNodes);
        out.writeInt(numTopLeaves);
        for (double[] a : nodeDoubles()) {
            StateIo.writeDoubles(out, a, numNodes);
        }
        StateIo.writeInts(out, bitflags, numNodes);
        writeLinks(out, next, numNodes);
        writeLinks(out, sibling, numNodes);
        writeLinks(out, father, numNodes);
        writeLinks(out, nextNode, numPart);
        writeLinks(out, particleFather, numPart);
        writeLinks(out, domainNodeIndex, numTopLeaves);
        for (int leaf = 0; leaf < numTopLeaves; leaf++) {
            if (!topLevel.isLocal(leaf)) {
                out.writeInt(toSaved(nextNode[firstNode + leaf]));
            }
        }
    }

    /**
     * Reads what {@link #writeState} wrote into a new tree with the capacities of this run. Nothing is rebuilt.
     *
     * @param p               the particles saved with the tree
     * @param treeAllocFactor {@code TreeAllocFactor} of this run
     * @param top             the top level saved with the tree
     * @throws IOException if the nodes do not fit in {@code MaxNodes} ({@code endrun(221)}), or if the data are not those
     *     of a tree of {@code p} and {@code top}
     */
    public static Octree readState(DataInput in, Particles p, Softening softening, double treeAllocFactor,
            TopLevel top) throws IOException {
        int numPart = in.readInt();
        int numNodes = in.readInt();
        int numTopLeaves = in.readInt();
        if (numPart != p.count() || numTopLeaves != top.numLeaves() || numTopLeaves > MAXTOPNODES || numNodes < 1) {
            throw new IOException("damaged tree: " + numPart + " particles, " + numNodes + " nodes, " + numTopLeaves
                    + " top leaves, for " + p.count() + " particles and " + top.numLeaves() + " top leaves");
        }
        int maxNodes = maxNodes(treeAllocFactor, p.capacity());
        if (numNodes > maxNodes) {
            throw new IOException("TreeAllocFactor or PartAllocFactor is too small to load the restart file: its tree"
                    + " has " + numNodes + " nodes, more than MaxNodes=" + maxNodes);
        }
        // the largest array (suns) and the largest link (the last pseudo particle)
        if (maxNodes >= Integer.MAX_VALUE / 8 || (long) p.capacity() + maxNodes + MAXTOPNODES > Integer.MAX_VALUE) {
            throw new IOException("TreeAllocFactor or PartAllocFactor is too large: MaxNodes=" + maxNodes
                    + ", MaxPart=" + p.capacity());
        }
        Octree t = new Octree(softening, p.capacity(), maxNodes);
        t.particles = p;
        t.topLevel = top;
        t.numPart = numPart;
        t.numNodes = numNodes;
        t.numTopLeaves = numTopLeaves;
        for (double[] a : t.nodeDoubles()) {
            StateIo.readDoubles(in, a, numNodes);
        }
        StateIo.readInts(in, t.bitflags, numNodes);
        t.readLinks(in, t.next, numNodes);
        t.readLinks(in, t.sibling, numNodes);
        t.readLinks(in, t.father, numNodes);
        t.readLinks(in, t.nextNode, numPart);
        t.readLinks(in, t.particleFather, numPart);
        t.readLinks(in, t.domainNodeIndex, numTopLeaves);
        for (int leaf = 0; leaf < numTopLeaves; leaf++) {
            t.nextNode[t.firstNode + leaf] = top.isLocal(leaf) ? -1 : t.fromSaved(in.readInt());
        }
        return t;
    }

    /** The node arrays of doubles, in the order of the restart file. */
    private double[][] nodeDoubles() {
        return new double[][] {cx, cy, cz, len, mass, sx, sy, sz, vx, vy, vz, hmax};
    }

    private void writeLinks(DataOutput out, int[] links, int n) throws IOException {
        int[] saved = new int[n];
        for (int i = 0; i < n; i++) {
            saved[i] = toSaved(links[i]);
        }
        StateIo.writeInts(out, saved, n);
    }

    private void readLinks(DataInput in, int[] links, int n) throws IOException {
        StateIo.readInts(in, links, n);
        for (int i = 0; i < n; i++) {
            links[i] = fromSaved(links[i]);
        }
    }

    /** The capacity-free form of the link {@code no}, see {@link #writeState}. */
    private int toSaved(int no) {
        if (no == -1 || no >= 0 && no < numPart) {
            return no;
        }
        if (no >= firstNode && no < firstNode + numNodes) {
            return Math.addExact(numPart, no - firstNode);
        }
        if (no >= pseudoBase() && no < pseudoBase() + numTopLeaves) {
            return Math.addExact(numPart + numNodes, no - pseudoBase());
        }
        throw new IllegalStateException("tree link " + no + " is neither a particle, a node nor a pseudo particle");
    }

    /** Inverse of {@link #toSaved} with the capacities of this tree. */
    private int fromSaved(int link) throws IOException {
        if (link < -1 || link >= (long) numPart + numNodes + numTopLeaves) {
            throw new IOException("damaged tree: link " + link);
        }
        if (link < numPart) {
            return link;
        }
        return link < numPart + numNodes ? firstNode + (link - numPart) : pseudoBase() + (link - numPart - numNodes);
    }

    /**
     * Rebuilds a one-process tree from the current positions of the first {@code numPart}
     * particles ({@code domain_findExtent} followed by {@code force_treebuild}):
     * {@link #rebuild(Particles, int, TopLevel)} with {@link TopLevel#single}.
     *
     * @throws RankLocalException if the tree needs more than {@link #maxNodes()} nodes
     */
    public void rebuild(Particles p, int numPart) {
        rebuild(p, numPart, TopLevel.single(p, numPart));
    }

    /**
     * Rebuilds the tree from the current positions of the first {@code numPart} particles below
     * the top level {@code top} ({@code force_treebuild}: {@code force_treebuild_single} and
     * {@code force_flag_localnodes}; the pseudo particles keep mass 0, their moments are not
     * exchanged here). Every particle must lie in a top leaf of this rank. Coincident particles
     * may have their {@code gravCost} incremented, as in Gadget-2.
     *
     * @throws RankLocalException if the tree needs more than {@link #maxNodes()} nodes or
     *     {@code top} has more than {@link #MAXTOPNODES} leaves
     */
    public void rebuild(Particles p, int numPart, TopLevel top) {
        if (numPart < 0 || numPart > firstNode || numPart > p.capacity()) {
            throw new IllegalArgumentException("numPart " + numPart + " out of range [0, " + firstNode + "]");
        }
        if (top.numLeaves() > MAXTOPNODES) {
            throw new RankLocalException("number of top leaves " + top.numLeaves() + " exceeds MAXTOPNODES="
                    + MAXTOPNODES);
        }
        numTopLeaves = top.numLeaves();
        topLevel = top;
        particles = p;
        this.numPart = numPart;
        numNodes = builder.build(p, numPart, top);
    }

    /**
     * Top level of the last {@link #rebuild} (or of {@link #build}): the one whose leaves the
     * pseudo particles stand for. The walk maps a pseudo particle to its rank with it.
     */
    public TopLevel topLevel() {
        return topLevel;
    }

    /**
     * Moves the node centers of mass with the node velocities, {@code s += vs * dtDrift}, for every
     * node of the last build, top nodes (which hold remote mass) included: the node drift of
     * {@code move_particles} when the tree is kept (predict.c:79-82).
     */
    public void driftNodes(double dtDrift) {
        final int n = numNodes;
        for (int k = 0; k < n; k++) {
            sx[k] += vx[k] * dtDrift;
            sy[k] += vy[k] * dtDrift;
            sz[k] += vz[k] * dtDrift;
        }
    }

    /**
     * Adds the velocity change {@code dv} of particle {@code particle} (of the particles of the
     * last build) to the velocity of every ancestor node, weighted by {@code m / M_node} and rounded
     * as in C, {@code (dv * m) / M_node}: from its parent node up to the root through the top nodes,
     * whose mass includes the mass of other ranks after {@link TreeSync#updatePseudoParticles} (the
     * node kick of {@code advance_and_find_timesteps}, timestep.c:330-340).
     */
    public void kickNodes(int particle, double dvx, double dvy, double dvz) {
        final double m = particles.mass()[particle];
        for (int no = particleFather[particle]; no >= 0; no = father[no - firstNode]) {
            int k = no - firstNode;
            // C: Extnodes[no].vs[j] += dv[j] * P[i].Mass / Nodes[no].u.d.mass, i.e. (dv * m) / M.
            vx[k] += dvx * m / mass[k];
            vy[k] += dvy * m / mass[k];
            vz[k] += dvz * m / mass[k];
        }
    }

    /** {@link #updateLen(Particles, int)} on the particles of the last build. */
    void updateLen() {
        updateLen(particles, numPart);
    }

    /**
     * Enlarges node side lengths so that every node contains its particles and daughter nodes
     * again after a drift without rebuild ({@code force_update_node_len_local}): each enlarged
     * parent node of a particle propagates up the {@link #father()} chain to the root, top nodes
     * included. With a domain decomposition, {@link TreeSync#updateLengths} completes
     * {@code force_update_len} with the lengths of the remote top leaves; on one process this
     * local part is all of it.
     */
    public void updateLen(Particles p, int numPart) {
        double[] pos = p.pos();
        for (int i = 0; i < numPart; i++) {
            int no = particleFather[i] - firstNode;
            double distmax = 0;
            double dist = Math.abs(pos[3 * i] - cx[no]);
            if (dist > distmax) {
                distmax = dist;
            }
            dist = Math.abs(pos[3 * i + 1] - cy[no]);
            if (dist > distmax) {
                distmax = dist;
            }
            dist = Math.abs(pos[3 * i + 2] - cz[no]);
            if (dist > distmax) {
                distmax = dist;
            }
            if (distmax + distmax > len[no]) {
                len[no] = distmax + distmax;
                int f = father[no];
                while (f >= 0) {
                    int pk = f - firstNode;
                    // As in C, only the x offset is used: a daughter's center is shifted by the
                    // same amount along every axis.
                    double d = Math.abs(cx[pk] - cx[no]);
                    d = d + d + len[no];
                    if (0.999999 * d > len[pk]) {
                        len[pk] = d;
                        no = pk;
                        f = father[pk];
                    } else {
                        break;
                    }
                }
            }
        }
    }

    /** Softening table used for the coincident-particle threshold and the node softening flags. */
    Softening softening() {
        return softening;
    }

    /** Index of the first tree node ({@code All.MaxPart}). */
    public int firstNode() {
        return firstNode;
    }

    /** Index of the root node. */
    public int rootNode() {
        return firstNode;
    }

    /**
     * Index of the pseudo particle of top leaf 0 ({@code All.MaxPart + MaxNodes}); top leaf
     * {@code i} has pseudo particle {@code pseudoBase() + i}.
     */
    public int pseudoBase() {
        return firstNode + maxNodes;
    }

    /** Number of top leaves of the last build ({@code NTopleaves}). */
    public int numTopLeaves() {
        return numTopLeaves;
    }

    /**
     * Node index of every top leaf ({@code DomainNodeIndex}); the first {@link #numTopLeaves()}
     * entries are valid. The live array.
     */
    public int[] domainNodeIndex() {
        return domainNodeIndex;
    }

    /** Node budget ({@code MaxNodes}). */
    public int maxNodes() {
        return maxNodes;
    }

    /** Number of nodes used by the last build ({@code Numnodestree}). */
    public int numNodes() {
        return numNodes;
    }

    /** Side length of node {@code no} (a node index, not an array position). */
    public double nodeLen(int no) {
        return len[no - firstNode];
    }

    /** Geometric centers of the nodes ({@code Nodes[].center}). */
    public double[] cx() {
        return cx;
    }

    public double[] cy() {
        return cy;
    }

    public double[] cz() {
        return cz;
    }

    /** Node side lengths ({@code Nodes[].len}). */
    public double[] len() {
        return len;
    }

    /** Node masses ({@code Nodes[].u.d.mass}). */
    public double[] mass() {
        return mass;
    }

    /** Centers of mass ({@code Nodes[].u.d.s}); the geometric center for empty nodes. */
    public double[] sx() {
        return sx;
    }

    public double[] sy() {
        return sy;
    }

    public double[] sz() {
        return sz;
    }

    /** Mass-weighted node velocities ({@code Extnodes[].vs}); zero for empty nodes. */
    public double[] vx() {
        return vx;
    }

    public double[] vy() {
        return vy;
    }

    public double[] vz() {
        return vz;
    }

    /**
     * Largest smoothing length {@code Hsml} of the gas particles below each node
     * ({@code Extnodes[].hmax}), indexed like the other node arrays; 0 for nodes without gas. Every
     * build sets it from the {@code hsml} of the particles {@code i < gasCount()}; the top leaves of
     * other ranks (and their pseudo particles) contribute nothing until
     * {@link TreeSync#updateHmax}, which only raises it. That call is required after every rebuild and before
     * this array is read: a rebuild resets the remote top leaves and their ancestors to what the local gas implies.
     */
    public double[] hmax() {
        return hmax;
    }

    /** Particles of the last build. */
    Particles particles() {
        return particles;
    }

    /** Number of particles of the last build ({@code NumPart}). */
    int numPart() {
        return numPart;
    }

    /** Daughter slots during construction, {@code 8 * position + subnode} ({@code u.suns}). */
    int[] suns() {
        return suns;
    }

    /** Next index in the walk when node is opened ({@code Nodes[].u.d.nextnode}). */
    public int[] next() {
        return next;
    }

    /** Next index in the walk when the node is skipped ({@code Nodes[].u.d.sibling}). */
    public int[] sibling() {
        return sibling;
    }

    /** Parent node index of each node, {@code -1} for the root ({@code Nodes[].u.d.father}). */
    public int[] father() {
        return father;
    }

    /**
     * Node flags, as Gadget-2 with {@code UNEQUALSOFTENINGS}:
     * {@code 4 * maxSoftType + 32 * (mixed ? 1 : 0)} plus bit 0 for top nodes and bit 1 for top
     * nodes on the path of a local top leaf. Decode with {@link #maxSoftType(int)},
     * {@link #mixedSoftening(int)}, {@link #isTopNode(int)} and {@link #hasLocalLeaf(int)}.
     * Always computed; whether they are used is up to the walk.
     */
    public int[] bitflags() {
        return bitflags;
    }

    /**
     * Next index in the walk after particle {@code i} ({@code Nextnode[i]}), or after pseudo
     * particle {@code no} at {@code no - maxNodes()}. Holds {@code capacity + MAXTOPNODES} entries.
     */
    public int[] nextNode() {
        return nextNode;
    }

    /** Parent node index of each particle ({@code Father[i]}). */
    public int[] particleFather() {
        return particleFather;
    }

    /** Whether the node belongs to the top tree of the domain decomposition (bit 0). */
    public static boolean isTopNode(int bitflags) {
        return (bitflags & 1) != 0;
    }

    /** Whether the top node is the ancestor of (or is) a local top leaf, empty or not (bit 1). */
    public static boolean hasLocalLeaf(int bitflags) {
        return (bitflags & 2) != 0;
    }

    /** Particle type with the largest softening in the node, or {@link #NO_SOFT_TYPE} if empty. */
    public static int maxSoftType(int bitflags) {
        return (bitflags >> 2) & 7;
    }

    /** Whether the node holds particles with a softening other than that of {@link #maxSoftType}. */
    public static boolean mixedSoftening(int bitflags) {
        return ((bitflags >> 5) & 1) != 0;
    }
}
