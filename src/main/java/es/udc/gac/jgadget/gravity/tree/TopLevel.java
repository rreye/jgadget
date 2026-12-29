// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_findExtent), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.domain.DomainExtent;
import es.udc.gac.jgadget.domain.LoadBalance;
import es.udc.gac.jgadget.domain.TopTree;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Top level of an {@link Octree}: the root cube ({@code DomainLen}, {@code DomainCenter}), the
 * top tree of the domain decomposition ({@code TopTree}, {@code NTopleaves}) and the segment of
 * top leaves of this rank ({@code DomainMyStart}..{@code DomainMyLast}).
 *
 * <p>{@link #single} is the tree of one process without domain decomposition: one local top leaf
 * covering the root, which is the cube of the local particles.
 */
public final class TopLevel {

    private final double rootLen;
    private final double[] rootCenter;
    private final TopTree topTree;
    private final int[] leafTask;
    private final int[] startList;
    private final int[] endList;
    private final int myStart;
    private final int myLast;
    private final int numLeaves;
    private final DomainExtent extent;

    private TopLevel(double rootLen, double[] rootCenter, TopTree topTree, int[] leafTask, int[] startList,
            int[] endList, int myStart, int myLast, int numLeaves, DomainExtent extent) {
        this.rootLen = rootLen;
        this.rootCenter = rootCenter;
        this.topTree = topTree;
        this.leafTask = leafTask;
        this.startList = startList;
        this.endList = endList;
        this.myStart = myStart;
        this.myLast = myLast;
        this.numLeaves = numLeaves;
        this.extent = extent;
    }

    /**
     * Top level of rank {@code rank} after a domain decomposition with extent {@code e}, top tree
     * {@code t} and split {@code s}.
     */
    public static TopLevel of(DomainExtent e, TopTree t, LoadBalance.Split s, int rank) {
        int[] start = s.startList();
        if (rank < 0 || rank >= start.length) {
            throw new IllegalArgumentException("rank " + rank + " outside [0, " + start.length + ")");
        }
        if (s.leafTask().length < t.numLeaves()) {
            throw new IllegalArgumentException("split has " + s.leafTask().length + " leaves, top tree "
                    + t.numLeaves());
        }
        return new TopLevel(e.len(), e.center(), t, s.leafTask(), start.clone(), s.endList().clone(),
                start[rank], s.endList()[rank], t.numLeaves(), e);
    }

    /**
     * Single local top leaf whose root cube encloses the first {@code numPart} particles of
     * {@code p} ({@code domain_findExtent} on one process): side {@code 1.001} times the largest
     * extent, centred on the bounding box; side 0 at the origin if {@code numPart == 0}.
     */
    public static TopLevel single(Particles p, int numPart) {
        final double[] pos = p.pos();
        double xmin0 = Double.MAX_VALUE;
        double xmin1 = Double.MAX_VALUE;
        double xmin2 = Double.MAX_VALUE;
        double xmax0 = -Double.MAX_VALUE;
        double xmax1 = -Double.MAX_VALUE;
        double xmax2 = -Double.MAX_VALUE;
        for (int i = 0; i < numPart; i++) {
            double x = pos[3 * i];
            double y = pos[3 * i + 1];
            double z = pos[3 * i + 2];
            xmin0 = Math.min(xmin0, x);
            xmax0 = Math.max(xmax0, x);
            xmin1 = Math.min(xmin1, y);
            xmax1 = Math.max(xmax1, y);
            xmin2 = Math.min(xmin2, z);
            xmax2 = Math.max(xmax2, z);
        }
        double len = 0;
        if (numPart > 0) {
            len = Math.max(Math.max(xmax0 - xmin0, xmax1 - xmin1), xmax2 - xmin2);
            len *= 1.001;
        } else {
            xmin0 = xmax0 = xmin1 = xmax1 = xmin2 = xmax2 = 0;
        }
        double[] center = {0.5 * (xmin0 + xmax0), 0.5 * (xmin1 + xmax1), 0.5 * (xmin2 + xmax2)};
        return new TopLevel(len, center, null, null, new int[] {0}, new int[] {0}, 0, 0, 1, null);
    }

    /**
     * Number of ranks the leaf segments are given for ({@code DomainStartList} and
     * {@code DomainEndList} entries); 1 for {@link #single}.
     */
    public int numTasks() {
        return startList.length;
    }

    /** Number of top leaves ({@code NTopleaves}). */
    public int numLeaves() {
        return numLeaves;
    }

    /**
     * Whether top leaf {@code leaf} belongs to this rank, i.e. lies in
     * {@code [myStart(), myLast()]}, the test of {@code force_insert_pseudo_particles}.
     */
    public boolean isLocal(int leaf) {
        return leaf >= myStart && leaf <= myLast;
    }

    /** Rank owning top leaf {@code leaf} ({@code DomainTask}). */
    public int task(int leaf) {
        return leafTask == null ? 0 : leafTask[leaf];
    }

    /** First local top leaf ({@code DomainMyStart}). */
    public int myStart() {
        return myStart;
    }

    /** Last local top leaf ({@code DomainMyLast}). */
    public int myLast() {
        return myLast;
    }

    /**
     * First top leaf of rank {@code task} ({@code DomainStartList[task]}); for a rank without
     * leaves {@code lastOf(task) == startOf(task) - 1}.
     */
    public int startOf(int task) {
        return startList[task];
    }

    /** Last top leaf of rank {@code task}, inclusive ({@code DomainEndList[task]}). */
    public int lastOf(int task) {
        return endList[task];
    }

    /** Side of the root cube ({@code DomainLen}). */
    public double rootLen() {
        return rootLen;
    }

    /** Centre of the root cube ({@code DomainCenter}); a copy. */
    public double[] rootCenter() {
        return rootCenter.clone();
    }

    /** Top tree of the decomposition, or {@code null} for {@link #single}. */
    public TopTree topTree() {
        return topTree;
    }

    /** Centre coordinate {@code k} of the root cube, without copying. */
    double rootCenter(int k) {
        return rootCenter[k];
    }

    /**
     * Top leaf holding the point {@code pos[3*i..3*i+2]}: its Peano-Hilbert key in the domain cube
     * located in the top tree (as {@code force_treebuild_single}); always 0 for {@link #single}.
     */
    int leafOf(double[] pos, int i) {
        if (topTree == null) {
            return 0;
        }
        return topTree.leafOf(extent.keyOf(pos, i));
    }
}
