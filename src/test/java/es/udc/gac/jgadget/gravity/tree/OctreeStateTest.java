// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** The state of the domain and of the tree, written and read with other capacities. */
class OctreeStateTest {

    private static byte[] bytes(Particles p, DomainDecomposition d, Octree t) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(bytes);
        p.writeState(out);
        d.writeState(out);
        t.writeState(out);
        return bytes.toByteArray();
    }

    private static Octree read(byte[] state, int maxPart, double treeAllocFactor, Softening softening, int nTask,
            int rank) throws IOException {
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(state));
        Particles p = Particles.readState(in, maxPart, 0);
        DomainDecomposition.State d = DomainDecomposition.readState(in, nTask);
        Octree t = Octree.readState(in, p, softening, treeAllocFactor,
                TopLevel.of(d.extent(), d.topTree(), d.split(), rank));
        assertEquals(0, in.available());
        return t;
    }

    @Test
    void roundTripWithOtherCapacities() throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        Softening softening = Softening.create(params);
        for (int np : new int[] {1, 3}) {
            ThreadCommunicator.run(np, c -> {
                LoadedIcs ics = IcLoader.load(c, params);
                Particles p = ics.particles();
                DomainDecomposition d = new DomainDecomposition(c, params, ics.totNumPart());
                d.decompose(p);
                TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
                Octree t = Octree.build(p, softening, p.count(), 0.8, top);
                // what a build cannot give back: any value in every field that changes afterwards
                Random rnd = new Random(c.rank());
                for (double[] a : new double[][] {t.len(), t.mass(), t.sx(), t.sy(), t.sz(), t.vx(), t.vy(), t.vz(),
                    t.hmax()}) {
                    for (int k = 0; k < t.numNodes(); k++) {
                        a[k] = Double.longBitsToDouble(rnd.nextLong());
                    }
                }
                boolean pseudo = false;
                for (int k = 0; k < t.numNodes(); k++) {
                    pseudo |= t.next()[k] >= t.pseudoBase();
                }
                assertEquals(np > 1, pseudo, "links to pseudo particles");

                byte[] state = bytes(p, d, t);
                for (double[] f : new double[][] {{1, 1}, {1.3, 0.9}, {0.95, 2.5}}) {
                    int maxPart = Math.max(p.count(), (int) (f[0] * p.capacity()));
                    Octree u = read(state, maxPart, 0.8 * f[1], softening, np, c.rank());
                    assertEquals(maxPart, u.firstNode());
                    TreeStates.assertSameTree(t, u, "np " + np + " rank " + c.rank());
                }

                // MaxNodes exactly enough is accepted, as in C, and one less is not
                int cap = p.capacity();
                assertEquals(t.numNodes(),
                        read(state, cap, (t.numNodes() + 0.5) / cap, softening, np, c.rank()).maxNodes());
                String m = assertThrows(IOException.class,
                        () -> read(state, cap, (t.numNodes() - 0.5) / cap, softening, np, c.rank())).getMessage();
                assertEquals("TreeAllocFactor or PartAllocFactor is too small to load the restart file: its tree has "
                        + t.numNodes() + " nodes, more than MaxNodes=" + (t.numNodes() - 1), m);
            });
        }
    }

    /** The walk never reads the {@code nextNode} of a local top leaf, so what it holds must not reach the file. */
    @Test
    void staleLinksOfLocalLeavesAreNotWritten() throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString());
        ThreadCommunicator.run(2, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Particles p = ics.particles();
            DomainDecomposition d = new DomainDecomposition(c, params, ics.totNumPart());
            d.decompose(p);
            TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
            Octree t = Octree.build(p, Softening.create(params), p.count(), 0.8, top);
            byte[] before = bytes(p, d, t);
            assertTrue(top.myLast() >= top.myStart());
            t.nextNode()[t.firstNode() + top.myStart()] = Integer.MAX_VALUE;
            assertEquals(-1, Arrays.mismatch(before, bytes(p, d, t)));
        });
    }
}
