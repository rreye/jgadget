// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (ngb.c: ngb_treefind_variable, ngb_treefind_pairs, ngb_clear_buf), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.numeric.Periodic;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Neighbour searches of Gadget-2 on the gravity tree: {@link #findVariable} (density) collects the gas particles in the
 * cube of half side {@code hsml} around a point, and {@link #findPairs} (hydro force) those in the cube widened per
 * particle to half side {@code max(Hsml_j, hsml)}, opening the nodes widened by their {@code hmax}. The reduction to
 * the sphere or to the pairs is up to the caller. In a periodic box the cubes are taken around the nearest image of
 * each particle and node, and every particle is still listed at most once per search. Owns the scratch list
 * ({@code Ngblist}), so an instance is not thread safe.
 */
public final class NeighbourSearch {

    /** Capacity of the neighbour list ({@code MAX_NGB}). */
    public static final int MAX_NGB = 20000;

    private final Octree tree;
    private final Particles particles;
    private final double boxSize;
    private final double boxHalf;
    private final int maxNgb;
    private final int[] list;

    /** A search without periodic boundaries. */
    public NeighbourSearch(Octree tree, Particles p) {
        this(tree, p, 0.0);
    }

    /**
     * @param periodicBox side of the periodic box, {@code 0} for no periodic boundaries; each coordinate
     *        difference between a search centre and a particle or node must be at most 1.5 box sides in absolute
     *        value (one shift), so particles may drift slightly outside the box between decompositions
     */
    public NeighbourSearch(Octree tree, Particles p, double periodicBox) {
        this(tree, p, periodicBox, MAX_NGB);
    }

    NeighbourSearch(Octree tree, Particles p, double periodicBox, int maxNgb) {
        this.tree = tree;
        this.particles = p;
        this.boxSize = periodicBox;
        this.boxHalf = 0.5 * periodicBox;
        this.maxNgb = maxNgb;
        this.list = new int[maxNgb];
    }

    /** The candidate indices of the last search; the first {@code findVariable} or {@code findPairs} result entries are valid. */
    public int[] list() {
        return list;
    }

    /**
     * {@code ngb_treefind_variable}: collects the gas particles inside the cube {@code center +- hsml}.
     *
     * @param start in: node to start from ({@link Octree#rootNode()} to begin); out: {@code -1} if the walk
     *        finished, else the node to resume from because the list was full
     * @param exportFlag set for the owner rank of every pseudo particle reached; may be null (imported mode)
     * @return the number of candidates now in {@link #list()}
     */
    public int findVariable(double cx, double cy, double cz, double hsml, int[] start, boolean[] exportFlag) {
        final double[] pos = particles.pos();
        final byte[] type = particles.type();
        final int[] nextNode = tree.nextNode();
        final int[] next = tree.next();
        final int[] sibling = tree.sibling();
        final double[] ncx = tree.cx();
        final double[] ncy = tree.cy();
        final double[] ncz = tree.cz();
        final double[] nlen = tree.len();
        final int base = tree.firstNode();
        final int pseudoBase = tree.pseudoBase();
        final int maxNodes = tree.maxNodes();
        final boolean periodic = boxSize > 0;

        final double minX = cx - hsml;
        final double minY = cy - hsml;
        final double minZ = cz - hsml;
        final double maxX = cx + hsml;
        final double maxY = cy + hsml;
        final double maxZ = cz + hsml;

        int numngb = 0;
        int no = start[0];
        while (no >= 0) {
            if (no < base) { // single particle
                final int p = no;
                no = nextNode[no];
                if (type[p] > 0) {
                    continue;
                }
                final double x = pos[3 * p];
                final double y = pos[3 * p + 1];
                final double z = pos[3 * p + 2];
                if (periodic) {
                    if (outside(x - cx, hsml) || outside(y - cy, hsml) || outside(z - cz, hsml)) {
                        continue;
                    }
                } else if (x < minX || x > maxX || y < minY || y > maxY || z < minZ || z > maxZ) {
                    continue;
                }
                list[numngb++] = p;
                if (numngb == maxNgb) {
                    numngb = clearBuf(cx, cy, cz, hsml, numngb);
                    if (numngb == maxNgb) {
                        start[0] = no;
                        return numngb;
                    }
                }
            } else if (no >= pseudoBase) { // pseudo particle
                if (exportFlag != null) {
                    exportFlag[tree.topLevel().task(no - pseudoBase)] = true;
                }
                no = nextNode[no - maxNodes];
            } else {
                final int k = no - base;
                no = sibling[k]; // in case the node can be discarded
                final double half = 0.5 * nlen[k];
                if (periodic) {
                    if (outside(ncx[k] - cx, half, hsml) || outside(ncy[k] - cy, half, hsml)
                            || outside(ncz[k] - cz, half, hsml)) {
                        continue;
                    }
                } else if (ncx[k] + half < minX || ncx[k] - half > maxX
                        || ncy[k] + half < minY || ncy[k] - half > maxY
                        || ncz[k] + half < minZ || ncz[k] - half > maxZ) {
                    continue;
                }
                no = next[k]; // open the node
            }
        }
        start[0] = -1;
        return numngb;
    }

    /**
     * {@code ngb_treefind_pairs}: collects the gas particles {@code j} inside the cube
     * {@code center +- max(Hsml_j, hsml)}, i.e. every pair with {@code r < hsml} or {@code r < Hsml_j} is found.
     * The nodes are widened by their {@code hmax}, so
     * {@link Octree#hmax()} must be at least the largest {@code Hsml} below each node. The reduction to the
     * pairs is up to the caller. Unlike {@link #findVariable} the list is never cleaned: when it is full the
     * search returns at once, so no candidate is dropped.
     *
     * @param start in: node to start from ({@link Octree#rootNode()} to begin); out: {@code -1} if the walk
     *        finished, else the node to resume from because the list was full
     * @param exportFlag set for the owner rank of every pseudo particle reached; may be null (imported mode)
     * @return the number of candidates now in {@link #list()}
     */
    public int findPairs(double cx, double cy, double cz, double hsml, int[] start, boolean[] exportFlag) {
        final double[] pos = particles.pos();
        final byte[] type = particles.type();
        final double[] sphHsml = particles.hsml();
        final int[] nextNode = tree.nextNode();
        final int[] next = tree.next();
        final int[] sibling = tree.sibling();
        final double[] ncx = tree.cx();
        final double[] ncy = tree.cy();
        final double[] ncz = tree.cz();
        final double[] nlen = tree.len();
        final double[] hmax = tree.hmax();
        final int base = tree.firstNode();
        final int pseudoBase = tree.pseudoBase();
        final int maxNodes = tree.maxNodes();
        final boolean periodic = boxSize > 0;

        final double minX = cx - hsml;
        final double minY = cy - hsml;
        final double minZ = cz - hsml;
        final double maxX = cx + hsml;
        final double maxY = cy + hsml;
        final double maxZ = cz + hsml;

        int numngb = 0;
        int no = start[0];
        while (no >= 0) {
            if (no < base) { // single particle
                final int p = no;
                no = nextNode[no];
                if (type[p] > 0) {
                    continue;
                }
                double hdiff = sphHsml[p] - hsml;
                if (hdiff < 0) {
                    hdiff = 0;
                }
                final double x = pos[3 * p];
                final double y = pos[3 * p + 1];
                final double z = pos[3 * p + 2];
                if (periodic) {
                    final double h = hsml + hdiff;
                    if (outside(x - cx, h) || outside(y - cy, h) || outside(z - cz, h)) {
                        continue;
                    }
                } else if (x < minX - hdiff || x > maxX + hdiff
                        || y < minY - hdiff || y > maxY + hdiff
                        || z < minZ - hdiff || z > maxZ + hdiff) {
                    continue;
                }
                list[numngb++] = p;
                if (numngb == maxNgb) {
                    start[0] = no;
                    return numngb;
                }
            } else if (no >= pseudoBase) { // pseudo particle
                if (exportFlag != null) {
                    exportFlag[tree.topLevel().task(no - pseudoBase)] = true;
                }
                no = nextNode[no - maxNodes];
            } else {
                final int k = no - base;
                double hdiff = hmax[k] - hsml;
                if (hdiff < 0) {
                    hdiff = 0;
                }
                no = sibling[k]; // in case the node can be discarded
                final double half = 0.5 * nlen[k];
                if (periodic) {
                    final double h = hsml + hdiff;
                    if (outside(ncx[k] - cx, half, h) || outside(ncy[k] - cy, half, h)
                            || outside(ncz[k] - cz, half, h)) {
                        continue;
                    }
                } else if (ncx[k] + half < minX - hdiff || ncx[k] - half > maxX + hdiff
                        || ncy[k] + half < minY - hdiff || ncy[k] - half > maxY + hdiff
                        || ncz[k] + half < minZ - hdiff || ncz[k] - half > maxZ + hdiff) {
                    continue;
                }
                no = next[k]; // open the node
            }
        }
        start[0] = -1;
        return numngb;
    }

    /**
     * {@code ngb_clear_buf}: drops the entries outside the inscribed sphere of radius {@code hsml} by
     * swapping in the last one.
     */
    private int clearBuf(double cx, double cy, double cz, double hsml, int numngb) {
        final double[] pos = particles.pos();
        int n = numngb;
        for (int i = 0; i < n; i++) {
            final int p = list[i];
            double dx = pos[3 * p] - cx;
            double dy = pos[3 * p + 1] - cy;
            double dz = pos[3 * p + 2] - cz;
            if (boxSize > 0) {
                dx = nearest(dx);
                dy = nearest(dy);
                dz = nearest(dz);
            }
            final double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > hsml * hsml) {
                list[i] = list[n - 1];
                i--;
                n--;
            }
        }
        return n;
    }

    /** {@code NGB_PERIODIC_X}; only called in a periodic box. */
    private double nearest(double d) {
        return Periodic.nearest(d, boxSize, boxHalf);
    }

    /** Whether the nearest image of the particle offset {@code d} lies outside {@code +- h}. */
    private boolean outside(double d, double h) {
        final double x = nearest(d);
        return x < -h || x > h;
    }

    /** Whether the nearest image of a node, centre offset {@code d} and half side {@code half}, misses {@code +- h}. */
    private boolean outside(double d, double half, double h) {
        final double x = nearest(d);
        return x + half < -h || x - half > h;
    }
}
