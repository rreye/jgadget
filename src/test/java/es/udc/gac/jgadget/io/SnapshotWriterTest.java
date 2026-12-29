// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (io.c: savepositions, write_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.Particles;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SnapshotWriterTest {

    private static Parameters params(Path ic, int format) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, ic.toString())
                .withOverride(Param.ICFormat, Integer.toString(format));
    }

    /** Synthetic particles: gas first, then types 1..5, counts per type; masses 1+i, entropy 10+i. */
    private static Particles synthetic(int... counts) {
        int n = 0;
        for (int c : counts) {
            n += c;
        }
        Particles p = Particles.allocate(n, counts[0]);
        int i = 0;
        for (int t = 0; t < counts.length; t++) {
            for (int k = 0; k < counts[t]; k++, i++) {
                p.type()[i] = (byte) t;
                p.id()[i] = 1000 + i;
                p.mass()[i] = 1.0 + i;
                for (int c = 0; c < 3; c++) {
                    p.pos()[3 * i + c] = 0.25 * i + c;
                    p.vel()[3 * i + c] = -0.5 * i - c;
                }
                if (t == 0) {
                    p.entropy()[i] = 10 + i;
                    p.density()[i] = 20 + i;
                    p.hsml()[i] = 30 + i;
                }
            }
        }
        p.setCounts(n, counts[0]);
        return p;
    }

    private static GadgetHeader header(double... masses) {
        GadgetHeader h = new GadgetHeader();
        System.arraycopy(masses, 0, h.mass, 0, masses.length);
        h.time = 1.0;
        h.boxSize = 123.0;
        h.omega0 = 0.3;
        return h;
    }

    private static float[] floats(double[] a, int n) {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = (float) a[i];
        }
        return f;
    }

    @Test
    void roundTripGassphere(@TempDir Path dir) throws Exception {
        LoadedIcs ics = IcLoader.load(params(TestResources.path("ics/gassphere_littleendian.dat"), 1));
        Particles p = ics.particles();
        SnapshotWriter.write(dir, "snap", 7, 1, 1, ics.header(), p);
        SnapshotFile f = SnapshotFile.open(dir.resolve("snap_007"), 1);
        int n = p.count();
        assertEquals(ByteOrder.LITTLE_ENDIAN, f.order());
        assertEquals(n, f.header().npart[0]);
        assertEquals(n, f.header().npartTotal[0]);
        assertEquals(1, f.header().numFiles);
        assertFalse(f.has(Block.MASS) && f.header().mass[0] != 0);
        assertArrayEquals(floats(p.pos(), 3 * n), f.readFloats(Block.POS));
        assertArrayEquals(floats(p.vel(), 3 * n), f.readFloats(Block.VEL));
        assertArrayEquals(java.util.Arrays.copyOf(p.id(), n), f.readIds());
        assertArrayEquals(floats(p.entropy(), n), f.readFloats(Block.U));
        assertTrue(f.has(Block.RHO));
        assertTrue(f.has(Block.HSML));
        // the result is itself loadable
        LoadedIcs again = IcLoader.load(params(dir.resolve("snap_007"), 1));
        assertArrayEquals(floats(p.pos(), 3 * n), floats(again.particles().pos(), 3 * n));
    }

    @Test
    void format2RoundTrip(@TempDir Path dir) throws Exception {
        Particles p = synthetic(5, 4, 3);
        SnapshotWriter.write(dir, "snap", 0, 1, 2, header(0, 0.5, 0), p);
        SnapshotFile f = SnapshotFile.open(dir.resolve("snap_000"), 2);
        assertArrayEquals(new int[] {5, 4, 3, 0, 0, 0}, f.header().npart);
        assertEquals(123.0, f.header().boxSize);
        assertArrayEquals(floats(p.pos(), 36), f.readFloats(Block.POS));
        assertArrayEquals(floats(p.vel(), 36), f.readFloats(Block.VEL));
        assertArrayEquals(java.util.Arrays.copyOf(p.id(), 12), f.readIds());
        assertArrayEquals(floats(p.entropy(), 5), f.readFloats(Block.U));
        assertArrayEquals(floats(p.hsml(), 5), f.readFloats(Block.HSML));
        assertArrayEquals(floats(p.density(), 5), f.readFloats(Block.RHO));
        // MASS holds the gas and type 2 (header mass 0 for them), not type 1
        float[] m = f.readFloats(Block.MASS);
        assertEquals(8, m.length);
        assertEquals((float) p.mass()[0], m[0]);
        assertEquals((float) p.mass()[9], m[5]);
        // raw layout: HEAD label record, then the header record
        ByteBuffer raw = ByteBuffer.wrap(Files.readAllBytes(dir.resolve("snap_000"))).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(8, raw.getInt(0));
        assertEquals("HEAD", new String(raw.array(), 4, 4, java.nio.charset.StandardCharsets.US_ASCII));
        assertEquals(256 + 8, raw.getInt(8));
        assertEquals(8, raw.getInt(12));
        assertEquals(256, raw.getInt(16));
    }

    @Test
    void partialMassBlock(@TempDir Path dir) throws Exception {
        Particles p = synthetic(0, 3, 2, 2);
        SnapshotWriter.write(dir, "snap", 1, 1, 1, header(0, 0.5, 0, 0), p);
        SnapshotFile f = SnapshotFile.open(dir.resolve("snap_001"), 1);
        assertTrue(f.has(Block.MASS));
        assertFalse(f.has(Block.U));
        assertFalse(f.has(Block.RHO));
        assertFalse(f.has(Block.HSML));
        float[] m = f.readFloats(Block.MASS);
        assertEquals(4, m.length);
        for (int k = 0; k < 4; k++) {
            assertEquals((float) p.mass()[3 + k], m[k]);
        }
    }

    @Test
    void multiFileSplitAndReload(@TempDir Path dir) throws Exception {
        Particles p = synthetic(8, 5, 4, 3);
        GadgetHeader h = header(0, 0.5, 0, 0);
        SnapshotWriter.write(dir, "m", 0, 3, 1, h, p);
        for (int i = 0; i < 3; i++) {
            assertTrue(Files.exists(dir.resolve("m_000." + i)), "m_000." + i);
        }
        assertFalse(Files.exists(dir.resolve("m_000")));
        // 20 particles in type order over 3 files: ranges of 7, 7 and 6
        SnapshotFile f0 = SnapshotFile.open(dir.resolve("m_000.0"), 1);
        SnapshotFile f2 = SnapshotFile.open(dir.resolve("m_000.2"), 1);
        SnapshotFile f1 = SnapshotFile.open(dir.resolve("m_000.1"), 1);
        assertArrayEquals(new int[] {7, 0, 0, 0, 0, 0}, f0.header().npart);
        assertArrayEquals(new int[] {1, 5, 1, 0, 0, 0}, f1.header().npart);
        assertArrayEquals(new int[] {0, 0, 3, 3, 0, 0}, f2.header().npart);
        assertFalse(f2.has(Block.U));
        assertArrayEquals(new long[] {8, 5, 4, 3, 0, 0}, f2.header().npartTotal);
        assertEquals(3, f2.header().numFiles);

        SnapshotWriter.write(dir, "s", 0, 1, 1, h, p);
        Particles single = IcLoader.load(params(dir.resolve("s_000"), 1)).particles();
        LoadedIcs multiIcs = IcLoader.load(params(dir.resolve("m_000"), 1));
        Particles multi = multiIcs.particles();
        assertEquals(20, multiIcs.totNumPart());
        assertEquals(8, multiIcs.totNumGas());
        assertEquals(20, multi.count());
        assertEquals(8, multi.gasCount());
        for (int i = 0; i < 20; i++) {
            assertEquals(i < 8 ? 0 : 1 + (i >= 13 ? 1 : 0) + (i >= 17 ? 1 : 0), multi.type()[i]);
        }
        assertArrayEquals(single.type(), multi.type());
        assertArrayEquals(single.id(), multi.id());
        assertArrayEquals(single.pos(), multi.pos());
        assertArrayEquals(single.vel(), multi.vel());
        assertArrayEquals(single.mass(), multi.mass());
        assertArrayEquals(single.entropy(), multi.entropy());
        // ids are the synthetic ones, in original order
        for (int i = 0; i < 20; i++) {
            assertEquals(1000 + i, multi.id()[i]);
        }
    }

    @Test
    void totalsComeFromParticles(@TempDir Path dir) throws Exception {
        // the writer fills npartTotal from the particles, never from the caller's header
        GadgetHeader h = header();
        h.npartTotal[1] = 99;
        SnapshotWriter.write(dir, "t", 0, 1, 1, h, synthetic(0, 2));
        ByteBuffer raw = ByteBuffer.wrap(Files.readAllBytes(dir.resolve("t_000"))).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(2, raw.getInt(4 + 6 * 4 + 6 * 8 + 16 + 8 + 4)); // npartTotal[1] (low word)
        assertEquals(99, h.npartTotal[1]); // caller's header is not modified
    }

    @Test
    void rejectsBadArguments(@TempDir Path dir) {
        Particles p = synthetic(1, 1);
        assertThrows(IllegalArgumentException.class, () -> SnapshotWriter.write(dir, "x", 0, 0, 1, header(), p));
        assertThrows(IllegalArgumentException.class, () -> SnapshotWriter.write(dir, "x", 0, 1, 3, header(), p));
    }

    @Test
    void writeFileWritesTheGivenHeaderAndParticles(@TempDir Path dir) throws Exception {
        Particles p = synthetic(2, 3, 0, 1);
        SnapshotWriter.write(dir, "ref", 0, 1, 2, header(0, 0, 0, 5.0), p);
        GadgetHeader h = header(0, 0, 0, 5.0);
        h.npart = new int[] {2, 3, 0, 1, 0, 0};
        h.npartTotal = new long[] {2, 3, 0, 1, 0, 0};
        h.numFiles = 1;
        Path file = dir.resolve("single");
        SnapshotWriter.writeFile(file, 2, h, p);
        assertArrayEquals(Files.readAllBytes(dir.resolve("ref_000")), Files.readAllBytes(file));
    }

    @Test
    void writeFileTakesTotalsAndNumFilesFromTheHeader(@TempDir Path dir) throws Exception {
        GadgetHeader h = header();
        h.npart[1] = 2;
        h.npartTotal[1] = (1L << 32) + 7;
        h.numFiles = 5;
        Path file = dir.resolve("part");
        SnapshotWriter.writeFile(file, 1, h, synthetic(0, 2));
        GadgetHeader back = SnapshotFile.open(file, 1).header();
        assertEquals((1L << 32) + 7, back.npartTotal[1]);
        assertEquals(5, back.numFiles);
        assertEquals(2, back.npart[1]);
    }

    @Test
    void writeFileRejectsCountMismatchAndBadFormat(@TempDir Path dir) {
        GadgetHeader h = header();
        h.npart[1] = 3;
        assertThrows(IllegalArgumentException.class,
                () -> SnapshotWriter.writeFile(dir.resolve("x"), 1, h, synthetic(0, 2)));
        h.npart[1] = 2;
        assertThrows(IllegalArgumentException.class,
                () -> SnapshotWriter.writeFile(dir.resolve("x"), 3, h, synthetic(0, 2)));
        assertFalse(Files.exists(dir.resolve("x")));
    }
}
