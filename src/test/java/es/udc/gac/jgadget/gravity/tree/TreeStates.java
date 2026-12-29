// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Comparison of a tree read from a restart file with the one written, whatever their capacities. */
public final class TreeStates {

    private TreeStates() {
    }

    /**
     * Every node field and the softening table bit for bit, and every link by what it points to. The {@code nextNode} of the pseudo particles of
     * the local top leaves is not compared: no walk reads it.
     */
    public static void assertSameTree(Octree want, Octree got, String what) {
        int n = want.numNodes();
        int numPart = want.numPart();
        assertEquals(n, got.numNodes(), what + " nodes");
        assertEquals(numPart, got.numPart(), what + " particles");
        assertEquals(want.numTopLeaves(), got.numTopLeaves(), what + " top leaves");
        for (int type = 0; type < 6; type++) {
            assertEquals(want.softening().force(type), got.softening().force(type), what + " softening " + type);
        }
        String[] names = {"cx", "cy", "cz", "len", "mass", "sx", "sy", "sz", "vx", "vy", "vz", "hmax"};
        double[][] a = nodeDoubles(want);
        double[][] b = nodeDoubles(got);
        for (int f = 0; f < names.length; f++) {
            for (int k = 0; k < n; k++) {
                assertEquals(Double.doubleToRawLongBits(a[f][k]), Double.doubleToRawLongBits(b[f][k]),
                        what + " " + names[f] + " of node " + k);
            }
        }
        for (int k = 0; k < n; k++) {
            assertEquals(want.bitflags()[k], got.bitflags()[k], what + " bitflags of node " + k);
        }
        assertSameLinks(want, want.next(), 0, got, got.next(), 0, n, what + " next of node ");
        assertSameLinks(want, want.sibling(), 0, got, got.sibling(), 0, n, what + " sibling of node ");
        assertSameLinks(want, want.father(), 0, got, got.father(), 0, n, what + " father of node ");
        assertSameLinks(want, want.nextNode(), 0, got, got.nextNode(), 0, numPart, what + " nextNode of particle ");
        assertSameLinks(want, want.particleFather(), 0, got, got.particleFather(), 0, numPart,
                what + " father of particle ");
        assertSameLinks(want, want.domainNodeIndex(), 0, got, got.domainNodeIndex(), 0, want.numTopLeaves(),
                what + " node of top leaf ");
        for (int leaf = 0; leaf < want.numTopLeaves(); leaf++) {
            assertEquals(want.topLevel().isLocal(leaf), got.topLevel().isLocal(leaf), what + " owner of leaf " + leaf);
            assertEquals(want.topLevel().task(leaf), got.topLevel().task(leaf), what + " task of leaf " + leaf);
            if (!want.topLevel().isLocal(leaf)) {
                assertSameLinks(want, want.nextNode(), want.pseudoBase() - want.maxNodes() + leaf, got,
                        got.nextNode(), got.pseudoBase() - got.maxNodes() + leaf, 1, what + " nextNode of leaf " + leaf);
            }
        }
    }

    private static double[][] nodeDoubles(Octree t) {
        return new double[][] {t.cx(), t.cy(), t.cz(), t.len(), t.mass(), t.sx(), t.sy(), t.sz(), t.vx(), t.vy(),
            t.vz(), t.hmax()};
    }

    private static void assertSameLinks(Octree t, int[] a, int aFrom, Octree u, int[] b, int bFrom, int n,
            String what) {
        for (int i = 0; i < n; i++) {
            assertEquals(target(t, a[aFrom + i]), target(u, b[bFrom + i]), what + i);
        }
    }

    /** What the link {@code no} of {@code t} points to. */
    static String target(Octree t, int no) {
        if (no < 0) {
            return "none " + no;
        }
        if (no < t.firstNode()) {
            return "particle " + no;
        }
        return no < t.pseudoBase() ? "node " + (no - t.firstNode()) : "leaf " + (no - t.pseudoBase());
    }
}
