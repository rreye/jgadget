// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class IcLoaderTest {

    private static Parameters params(String paramFile, Path ic) throws Exception {
        return ParameterFile.parse(TestResources.path("params/" + paramFile))
                .withOverride(Param.InitCondFile, ic.toString());
    }

    private static Path ic(String name) {
        return TestResources.path("ics/" + name);
    }

    @Test
    void gassphereFixesZeroTotals() throws Exception {
        LoadedIcs ics = IcLoader.load(params("galaxy.param", ic("gassphere_littleendian.dat")));
        assertEquals(1472, ics.totNumGas());
        assertEquals(1472, ics.totNumPart());
        assertEquals(1472, ics.particles().count());
        assertEquals(1472, ics.particles().gasCount());
        assertTrue(ics.particles().capacity() >= 1472);
    }

    @Test
    void bigEndianEqualsLittleEndian() throws Exception {
        Particles le = IcLoader.load(params("galaxy.param", ic("gassphere_littleendian.dat"))).particles();
        Particles be = IcLoader.load(params("galaxy.param", ic("gassphere_bigendian.dat"))).particles();
        int n = le.count();
        assertEquals(n, be.count());
        assertArrayEquals(Arrays.copyOf(le.pos(), 3 * n), Arrays.copyOf(be.pos(), 3 * n));
        assertArrayEquals(Arrays.copyOf(le.entropy(), n), Arrays.copyOf(be.entropy(), n));
    }

    @Test
    void galaxyMassFromHeaderTable() throws Exception {
        Particles p = IcLoader.load(params("galaxy.param", ic("galaxy_littleendian.dat"))).particles();
        int[] n = new int[6];
        for (int i = 0; i < p.count(); i++) {
            int t = p.type()[i];
            n[t]++;
            if (t == 1) {
                assertEquals(0.0010463387006893754, p.mass()[i]);
            } else if (t == 2) {
                assertEquals(0.00023251971288118511, p.mass()[i]);
            }
        }
        assertEquals(40000, n[1]);
        assertEquals(20000, n[2]);
        assertEquals(60000, p.count());
    }

    @Test
    void lcdmGasHasGasFirstAndIgnoresHeaderBoxSize() throws Exception {
        LoadedIcs ics = IcLoader.load(params("lcdm_gas.param", ic("lcdm_gas_littleendian.dat")));
        Particles p = ics.particles();
        assertEquals(65536, ics.totNumPart());
        assertEquals(32768, ics.totNumGas());
        assertEquals(32768, p.gasCount());
        for (int i = 0; i < p.count(); i++) {
            assertEquals(i < 32768 ? 0 : 1, p.type()[i]);
        }
        assertEquals(27.52799650181371, p.mass()[40000]);
    }

    @Test
    void corruptMarkerReportsBlock(@TempDir Path dir) throws Exception {
        byte[] all = Files.readAllBytes(ic("galaxy_littleendian.dat"));
        // header record: 4+256+4 = 264; POS block: 4 + 12*60000 + 4; cut inside VEL.
        int cut = 264 + 8 + 12 * 60000 + 4 + 1000;
        Path bad = dir.resolve("galaxy_truncated.dat");
        Files.write(bad, Arrays.copyOf(all, cut));
        GadgetFormatException e = assertThrows(GadgetFormatException.class,
                () -> IcLoader.load(params("galaxy.param", bad)));
        assertTrue(e.getMessage().contains("VEL"), e.getMessage());
    }

    @Test
    void missingFileIsIoError(@TempDir Path dir) throws Exception {
        Parameters p = params("galaxy.param", dir.resolve("nope.dat"));
        assertThrows(IOException.class, () -> IcLoader.load(p));
    }

    // ---------------------------------------------------------------- distributed loading (read_ic.c)

    private static List<LoadedIcs> loadOn(int np, Parameters p) {
        return ThreadCommunicator.map(np, c -> IcLoader.load(c, p));
    }

    private static void assertSameParticle(Particles a, int i, Particles b, int j) {
        for (int k = 0; k < 3; k++) {
            assertEquals(a.pos()[3 * i + k], b.pos()[3 * j + k]);
            assertEquals(a.vel()[3 * i + k], b.vel()[3 * j + k]);
        }
        assertEquals(a.mass()[i], b.mass()[j]);
        assertEquals(a.id()[i], b.id()[j]);
        assertEquals(a.type()[i], b.type()[j]);
    }

    /** Every rank's particles, matched by ID, equal the serial load; each ID appears exactly once. */
    private static void assertUnionEqualsSerial(List<LoadedIcs> ranks, LoadedIcs serial) {
        Particles s = serial.particles();
        Map<Integer, Integer> byId = new HashMap<>();
        for (int i = 0; i < s.count(); i++) {
            byId.put(s.id()[i], i);
        }
        int total = 0;
        for (LoadedIcs r : ranks) {
            Particles p = r.particles();
            for (int i = 0; i < p.count(); i++) {
                Integer j = byId.remove(p.id()[i]);
                assertTrue(j != null, "unknown or duplicated ID " + p.id()[i]);
                assertSameParticle(p, i, s, j);
            }
            total += p.count();
            assertEquals(serial.totNumPart(), r.totNumPart());
            assertEquals(serial.totNumGas(), r.totNumGas());
        }
        assertEquals(s.count(), total);
        assertTrue(byId.isEmpty());
    }

    /** Per rank: exactly the particles TestDistributions.cStyle assigns, in the same order. */
    private static void assertCStyle(List<LoadedIcs> ranks, LoadedIcs serial) {
        int np = ranks.size();
        for (int r = 0; r < np; r++) {
            int[] idx = TestDistributions.cStyle(serial, r, np);
            Particles p = ranks.get(r).particles();
            assertEquals(idx.length, p.count(), "rank " + r);
            for (int i = 0; i < idx.length; i++) {
                assertSameParticle(p, i, serial.particles(), idx[i]);
            }
        }
    }

    @Test
    void distributedLoadEqualsCStyleDistribution() throws Exception {
        Parameters p = params("galaxy.param", ic("galaxy_littleendian.dat"));
        LoadedIcs serial = IcLoader.load(p);
        for (int np = 2; np <= 4; np++) {
            List<LoadedIcs> ranks = loadOn(np, p);
            assertCStyle(ranks, serial);
            assertUnionEqualsSerial(ranks, serial);
            for (LoadedIcs r : ranks) {
                assertArrayEquals(serial.massTable(), r.massTable());
                assertArrayEquals(serial.header().npartTotal, r.header().npartTotal);
                assertEquals(0, r.particles().gasCount());
            }
        }
    }

    /**
     * A synthetic IC without gas: {@code n1} type-1 particles with masses in the MASS block and {@code n2}
     * type-2 particles with header mass 0.5, IDs 1..n; written by SnapshotWriter as {@code dir/syn_000[.f]}.
     */
    private static Path synthetic(Path dir, int n1, int n2, int numFiles) throws IOException {
        int n = n1 + n2;
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        for (int i = 0; i < n; i++) {
            p.type()[i] = (byte) (i < n1 ? 1 : 2);
            p.id()[i] = i + 1;
            p.mass()[i] = i < n1 ? 0.125 * (1 + i % 7) : 0.5;
            p.pos()[3 * i] = 0.5 * i;
            p.pos()[3 * i + 1] = -i;
            p.pos()[3 * i + 2] = i % 13;
            p.vel()[3 * i] = i % 5;
            p.vel()[3 * i + 1] = 2.0 * i;
            p.vel()[3 * i + 2] = -0.25 * i;
        }
        GadgetHeader h = new GadgetHeader();
        h.mass[2] = 0.5;
        SnapshotWriter.write(dir, "syn", 0, numFiles, 1, h, p);
        return dir.resolve("syn_000");
    }

    /** IDs of file {@code f} of a synthetic IC and its per-type counts. */
    private record FileIds(int[] ids, int[] npart) {
        static FileIds of(Path base, int f) throws IOException {
            SnapshotFile s = SnapshotFile.open(Path.of(base + "." + f), 1);
            return new FileIds(s.readIds(), s.header().npart.clone());
        }

        /** The IDs read_file gives to task {@code k} of a group of {@code ntask}: per type n/ntask (+1). */
        List<Integer> share(int k, int ntask) {
            List<Integer> out = new ArrayList<>();
            int typeStart = 0;
            for (int t = 0; t < 6; t++) {
                int nt = npart[t];
                int lo = typeStart;
                for (int q = 0; q < k; q++) {
                    lo += nt / ntask + (q < nt % ntask ? 1 : 0);
                }
                int cnt = nt / ntask + (k < nt % ntask ? 1 : 0);
                for (int i = lo; i < lo + cnt; i++) {
                    out.add(ids[i]);
                }
                typeStart += nt;
            }
            return out;
        }

        List<Integer> all() {
            return share(0, 1);
        }
    }

    private static List<Integer> ids(LoadedIcs r) {
        List<Integer> out = new ArrayList<>();
        for (int i = 0; i < r.particles().count(); i++) {
            out.add(r.particles().id()[i]);
        }
        return out;
    }

    @SafeVarargs
    private static List<Integer> concat(List<Integer>... parts) {
        List<Integer> out = new ArrayList<>();
        for (List<Integer> l : parts) {
            out.addAll(l);
        }
        return out;
    }

    /**
     * Expected per-rank order (read_ic.c): each file read goes in front of the particles read before
     * (the memmove gap at N_gas), extra files (while rest_files > NTask) are read first.
     * 3 files, np=2: rank r reads file r+1 alone, then file 0 is split over ranks 0..1.
     * 3 files, np=4: DistributeFile layouts (0,0,1), (0,0,1), (1,2,2), (2,3,3).
     * 3 files, np=5: layouts (0,0,1), (0,0,1), (1,2,2), (2,3,4), (2,3,4).
     * 5 files, np=2: round 1 ranks read files 3, 4; round 2 files 1, 2; then file 0 split.
     */
    @Test
    void multiFileIcsLoad(@TempDir Path dir) throws Exception {
        Path base3 = synthetic(Files.createDirectory(dir.resolve("three")), 1000, 37, 3);
        Path base5 = synthetic(Files.createDirectory(dir.resolve("five")), 1000, 37, 5);
        FileIds[] f3 = {FileIds.of(base3, 0), FileIds.of(base3, 1), FileIds.of(base3, 2)};
        FileIds[] f5 = new FileIds[5];
        for (int f = 0; f < 5; f++) {
            f5[f] = FileIds.of(base5, f);
        }
        for (String nfwip : new String[] {"1", "2"}) {
            // a whole file of 346 on one rank of 5 exceeds MaxPart = 1.5 * (1037 / 5) = 310, as in C: allow 3
            Parameters p3 = params("galaxy.param", base3).withOverride(Param.NumFilesWrittenInParallel, nfwip)
                    .withOverride(Param.PartAllocFactor, "3");
            Parameters p5 = params("galaxy.param", base5).withOverride(Param.NumFilesWrittenInParallel, nfwip);
            LoadedIcs serial3 = IcLoader.load(p3);
            assertEquals(1037, serial3.particles().count());
            for (int np : new int[] {1, 2, 4, 5}) {
                assertUnionEqualsSerial(loadOn(np, p3), serial3);
            }
            List<LoadedIcs> r2 = loadOn(2, p3);
            assertEquals(concat(f3[0].share(0, 2), f3[1].all()), ids(r2.get(0)));
            assertEquals(concat(f3[0].share(1, 2), f3[2].all()), ids(r2.get(1)));
            List<LoadedIcs> r4 = loadOn(4, p3);
            assertEquals(f3[0].share(0, 2), ids(r4.get(0)));
            assertEquals(f3[0].share(1, 2), ids(r4.get(1)));
            assertEquals(f3[1].all(), ids(r4.get(2)));
            assertEquals(f3[2].all(), ids(r4.get(3)));
            List<LoadedIcs> r5 = loadOn(5, p3);
            assertEquals(f3[0].share(0, 2), ids(r5.get(0)));
            assertEquals(f3[0].share(1, 2), ids(r5.get(1)));
            assertEquals(f3[1].all(), ids(r5.get(2)));
            assertEquals(f3[2].share(0, 2), ids(r5.get(3)));
            assertEquals(f3[2].share(1, 2), ids(r5.get(4)));

            LoadedIcs serial5 = IcLoader.load(p5);
            List<LoadedIcs> q2 = loadOn(2, p5);
            assertUnionEqualsSerial(q2, serial5);
            assertEquals(concat(f5[0].share(0, 2), f5[1].all(), f5[3].all()), ids(q2.get(0)));
            assertEquals(concat(f5[0].share(1, 2), f5[2].all(), f5[4].all()), ids(q2.get(1)));
        }
    }

    @Test
    void tinyBufferSizeChunksIdentical() throws Exception {
        Parameters p = params("galaxy.param", ic("galaxy_littleendian.dat"));
        Parameters tiny = p.withOverride(Param.BufferSize, "1");
        LoadedIcs serial = IcLoader.load(p);
        // BufferSize=1: 1048576 / 136-byte records = 7710 records per chunk; with np=2 each rank gets
        // 20000 type-1 particles, so every rank's type-1 share travels in 3 chunks.
        assertTrue(20000 > (1024 * 1024) / es.udc.gac.jgadget.particles.ParticleCodec.RECORD_BYTES);
        List<LoadedIcs> big = loadOn(2, p);
        List<LoadedIcs> small = loadOn(2, tiny);
        for (int r = 0; r < 2; r++) {
            Particles a = big.get(r).particles();
            Particles b = small.get(r).particles();
            assertEquals(a.count(), b.count());
            for (int i = 0; i < a.count(); i++) {
                assertSameParticle(a, i, b, i);
            }
        }
        assertCStyle(small, serial);
        // explicit chunk of 7 records (divides no share): thousands of chunks per rank
        for (int np : new int[] {2, 3}) {
            assertCStyle(ThreadCommunicator.map(np, c -> IcLoader.load(c, p, 7)), serial);
        }
    }

    @Test
    void capacityIsMaxPart() throws Exception {
        Parameters p = params("galaxy.param", ic("galaxy_littleendian.dat"));
        for (int np = 2; np <= 4; np++) {
            for (LoadedIcs r : loadOn(np, p)) {
                assertEquals(Particles.maxPart(1.5, 60000, np), r.particles().capacity());
            }
        }
        assertEquals(30000, Particles.maxPart(1.5, 60000, 3));
    }

    // ---------------------------------------------------------------- gas (read_ic.c: gas share, InitGasTemp, MinEgySpec)

    /**
     * A synthetic IC with gas: {@code nGas} gas particles (IDs 1..nGas, U = 1 + 0.25*id, RHO and HSML non-zero in
     * the file) then {@code nHalo} type-1 particles (header mass table 0.5), written as {@code dir/syn_000[.f]}.
     * {@code zeroU} makes U = 0 for the gas particles whose ID is even.
     */
    private static Path syntheticGas(Path dir, int nGas, int nHalo, int numFiles, boolean zeroU)
            throws IOException {
        return syntheticGas(dir, nGas, nHalo, numFiles, zeroU, 1);
    }

    private static Path syntheticGas(Path dir, int nGas, int nHalo, int numFiles, boolean zeroU, int format)
            throws IOException {
        int n = nGas + nHalo;
        Particles p = Particles.allocate(n, nGas);
        p.setCounts(n, nGas);
        for (int i = 0; i < n; i++) {
            p.type()[i] = (byte) (i < nGas ? 0 : 1);
            p.id()[i] = i + 1;
            p.mass()[i] = i < nGas ? 0.25 : 0.5;
            p.pos()[3 * i] = 0.5 * i;
            p.pos()[3 * i + 1] = -i;
            p.pos()[3 * i + 2] = i % 13;
            p.vel()[3 * i] = i % 5;
            if (i < nGas) {
                p.entropy()[i] = zeroU && p.id()[i] % 2 == 0 ? 0.0 : 1 + 0.25 * p.id()[i];
                p.density()[i] = 7 + i;
                p.hsml()[i] = 3 + i;
            }
        }
        GadgetHeader h = new GadgetHeader();
        h.mass[1] = 0.5;
        SnapshotWriter.write(dir, "syn", 0, numFiles, format, h, p);
        return dir.resolve("syn_000");
    }

    @Test
    void gasLoadsAtNp3KeepsGasFirstAndTotals(@TempDir Path dir) throws Exception {
        // 100 gas + 61 halo on np=3: gas 34,33,33 (n/ntask, +1 for the first n%ntask), halo 21,20,20
        Parameters p = params("galaxy.param", syntheticGas(dir, 100, 61, 1, false));
        LoadedIcs serial = IcLoader.load(p);
        assertEquals(100, serial.particles().gasCount());
        for (int np : new int[] {2, 3}) {
            List<LoadedIcs> ranks = loadOn(np, p);
            int gasTotal = 0;
            for (int r = 0; r < np; r++) {
                Particles q = ranks.get(r).particles();
                int wantGas = 100 / np + (r < 100 % np ? 1 : 0);
                int wantHalo = 61 / np + (r < 61 % np ? 1 : 0);
                assertEquals(wantGas, q.gasCount(), "rank " + r);
                assertEquals(wantGas + wantHalo, q.count(), "rank " + r);
                for (int i = 0; i < q.count(); i++) {
                    assertEquals(i < wantGas ? 0 : 1, q.type()[i], "rank " + r + " index " + i);
                }
                for (int i = 0; i < wantGas; i++) {
                    assertEquals(1 + 0.25 * q.id()[i], q.entropy()[i]);
                }
                assertEquals(Particles.maxPart(1.5, 100, np), q.sphCapacity());
                assertEquals(Particles.maxPart(1.5, 161, np), q.capacity());
                assertEquals(100, ranks.get(r).totNumGas());
                assertEquals(161, ranks.get(r).totNumPart());
                gasTotal += q.gasCount();
            }
            assertEquals(100, gasTotal);
            assertUnionEqualsSerial(ranks, serial);
        }
    }

    @Test
    void gasMultiFileOrderIsGasInReadingOrderThenOthersReversed(@TempDir Path dir) throws Exception {
        // 3 files, np=2: file 0 is split over ranks 0,1; rank 0 also reads file 1, rank 1 file 2, each alone
        // first. read_file puts the gas of a later read after the earlier gas (N_gas grows), the other types
        // of a later read in front of the earlier ones.
        Path base = syntheticGas(dir, 50, 40, 3, false);
        Parameters p = params("galaxy.param", base).withOverride(Param.PartAllocFactor, "3");
        FileIds f0 = FileIds.of(base, 0);
        FileIds f1 = FileIds.of(base, 1);
        List<LoadedIcs> r = loadOn(2, p);
        // rank 0: first the whole file 1, then its half of file 0
        List<Integer> got = ids(r.get(0));
        int gas0 = r.get(0).particles().gasCount();
        List<Integer> expGas = new ArrayList<>();
        List<Integer> expOther = new ArrayList<>();
        for (FileIds f : List.of(f1, f0)) {
            List<Integer> share = f == f0 ? f.share(0, 2) : f.all();
            int ng = f == f0 ? f.npart[0] / 2 + (0 < f.npart[0] % 2 ? 1 : 0) : f.npart[0];
            expGas.addAll(share.subList(0, ng));
            expOther.addAll(0, share.subList(ng, share.size()));
        }
        assertEquals(expGas.size(), gas0);
        assertEquals(concat(expGas, expOther), got);
    }

    @Test
    void initGasTempFillsOnlyZeroU(@TempDir Path dir) throws Exception {
        Parameters base = params("galaxy.param", syntheticGas(dir, 100, 61, 1, true));
        // set_units: UnitMass/UnitEnergy = 1/UnitVelocity^2 = 1e-10; u = kB/mp * T * 1e-10 * 1.5 / molecular weight
        double kbOverMp = 1.3806e-16 / 1.6726e-24;
        for (double[] tm : new double[][] {{100, 4 / (1 + 3 * 0.76)}, {2e4, 4 / (8 - 5 * (1 - 0.76))}}) {
            double expected = kbOverMp * tm[0] * 1e-10 * 1.5 / tm[1];
            Parameters p = base.withOverride(Param.InitGasTemp, Double.toString(tm[0]));
            List<LoadedIcs> serial = List.of(IcLoader.load(p));
            for (List<LoadedIcs> ranks : List.of(serial, loadOn(3, p))) {
                int seen = 0;
                for (LoadedIcs r : ranks) {
                    Particles q = r.particles();
                    for (int i = 0; i < q.gasCount(); i++) {
                        double want = q.id()[i] % 2 == 0 ? expected : 1 + 0.25 * q.id()[i];
                        assertEquals(want, q.entropy()[i], Math.abs(want) * 1e-14, "T=" + tm[0]);
                        seen++;
                    }
                }
                assertEquals(100, seen);
            }
        }
        // InitGasTemp = 0: zeros stay zero (MinGasTemp is 0 in galaxy.param)
        Particles q = IcLoader.load(base).particles();
        for (int i = 0; i < q.gasCount(); i++) {
            assertEquals(q.id()[i] % 2 == 0 ? 0.0 : 1 + 0.25 * q.id()[i], q.entropy()[i]);
        }
    }

    @Test
    void minEgySpecFloorsU(@TempDir Path dir) throws Exception {
        Parameters base = params("galaxy.param", syntheticGas(dir, 100, 61, 1, true));
        // MinGasTemp = 50 gives MinEgySpec = 0.50763422216907...; U = 1 + 0.25*id is above it (kept), U = 0 below
        Parameters p = base.withOverride(Param.MinGasTemp, "50");
        double floor = 0.50763422216907808;
        for (List<LoadedIcs> ranks : List.of(List.of(IcLoader.load(p)), loadOn(3, p))) {
            for (LoadedIcs r : ranks) {
                Particles q = r.particles();
                for (int i = 0; i < q.gasCount(); i++) {
                    double want = q.id()[i] % 2 == 0 ? floor : 1 + 0.25 * q.id()[i];
                    assertEquals(want, q.entropy()[i], 1e-14);
                }
            }
        }
        // a floor above some non-zero U raises those too (floor = 0.5076 * 20 -> U < 10.15 are floored)
        Parameters high = base.withOverride(Param.MinGasTemp, "1000");
        double hi = floor * 20;
        Particles q = IcLoader.load(high).particles();
        for (int i = 0; i < q.gasCount(); i++) {
            double u = q.id()[i] % 2 == 0 ? 0.0 : 1 + 0.25 * q.id()[i];
            assertEquals(Math.max(hi, u), q.entropy()[i], hi * 1e-14);
        }
    }

    @Test
    void icDensityAndHsmlAreIgnored(@TempDir Path dir) throws Exception {
        Path ic = syntheticGas(dir, 100, 61, 1, false);
        assertTrue(SnapshotFile.open(ic, 1).has(Block.RHO), "the file must carry RHO");
        assertTrue(SnapshotFile.open(ic, 1).has(Block.HSML), "the file must carry HSML");
        Parameters p = params("galaxy.param", ic);
        for (List<LoadedIcs> ranks : List.of(List.of(IcLoader.load(p)), loadOn(3, p))) {
            for (LoadedIcs r : ranks) {
                Particles q = r.particles();
                for (int i = 0; i < q.gasCount(); i++) {
                    assertEquals(0.0, q.density()[i]);
                    assertEquals(0.0, q.hsml()[i]);
                }
            }
        }
    }

    /** Deadlock timeout of the failure tests: a hang shows up as a quick failure, not after the 60 s default. */
    private static final Duration SHORT = Duration.ofSeconds(3);

    /**
     * Runs {@code IcLoader.load} on {@code np} ranks, each catching what its own call throws, as Main does: a
     * failure must be raised on every rank, without any rank left waiting (no {@link CommException}).
     */
    private static Throwable[] failuresOn(int np, Parameters p) {
        return failuresOn(np, p, false);
    }

    private static Throwable[] failuresOn(int np, Parameters p, boolean fromSnapshot) {
        Throwable[] failures = new Throwable[np];
        ThreadCommunicator.run(np, SHORT, c -> {
            try {
                IcLoader.load(c, p, fromSnapshot);
            } catch (IOException | ParameterException e) {
                failures[c.rank()] = e;
            }
        });
        return failures;
    }

    @Test
    void capacityOverflowOnOneRankFailsEveryRank() throws Exception {
        // galaxy at np=7: rank 0 gets 8573 particles, rank 1 8572, the others fewer; with PartAllocFactor
        // 1.0002 MaxPart = (int) (1.0002 * 8571) = 8572, so only rank 0 overflows
        Parameters p = params("galaxy.param", ic("galaxy_littleendian.dat"))
                .withOverride(Param.PartAllocFactor, "1.0002");
        assertEquals(8572, Particles.maxPart(1.0002, 60000, 7));
        Throwable[] f = failuresOn(7, p);
        for (int r = 0; r < 7; r++) {
            assertTrue(f[r] instanceof IOException, "rank " + r + ": " + f[r]);
        }
        assertTrue(f[0].getMessage().contains("too many particles: 8573 exceed MaxPart 8572 on task 0"),
                f[0].getMessage());
        assertTrue(f[3].getMessage().contains("too many particles: 8573 exceed MaxPart 8572 on task 0"),
                f[3].getMessage());
    }

    @Test
    void extraFileFailureOnOneRankFailsEveryRank(@TempDir Path dir) throws Exception {
        // 5 files, np=2: in the while(rest > NTask) loop rank 0 reads file 3 and rank 1 file 4, each alone
        Path base = synthetic(dir, 1000, 37, 5);
        Files.delete(Path.of(base + ".4"));
        Throwable[] f = failuresOn(2, params("galaxy.param", base));
        for (int r = 0; r < 2; r++) {
            assertTrue(f[r] instanceof IOException, "rank " + r + ": " + f[r]);
        }
        // rank 0 read its own file fine: it reports rank 1's failure, naming the file
        assertTrue(f[0].getMessage().contains("task 1"), f[0].getMessage());
        assertTrue(f[0].getMessage().contains("syn_000.4"), f[0].getMessage());
    }

    @Test
    void groupMasterFailureFailsEveryGroup(@TempDir Path dir) throws Exception {
        // 3 files, np=4: groups (file 0: ranks 0,1), (file 1: rank 2), (file 2: rank 3); a truncated file 2
        // fails its master (rank 3) alone while the other groups read and reach the barrier
        Path base = synthetic(dir, 1000, 37, 3);
        Path f2 = Path.of(base + ".2");
        byte[] b = Files.readAllBytes(f2);
        Files.write(f2, Arrays.copyOf(b, b.length - 100));
        Parameters p = params("galaxy.param", base).withOverride(Param.PartAllocFactor, "3");
        for (String nfwip : new String[] {"1", "3"}) {
            Throwable[] f = failuresOn(4, p.withOverride(Param.NumFilesWrittenInParallel, nfwip));
            for (int r = 0; r < 4; r++) {
                assertTrue(f[r] instanceof IOException, "nfwip=" + nfwip + " rank " + r + ": " + f[r]);
            }
            assertTrue(f[0].getMessage().contains("task 3"), f[0].getMessage());
        }
    }

    @Test
    void ranksWithZeroParticles(@TempDir Path dir) throws Exception {
        // 1000 type-1 + 3 type-2 on np=4: MaxPart = 1.5 * (1003 / 4) = 375; rank 3 gets no type-2 particle
        Parameters p = params("galaxy.param", synthetic(dir, 1000, 3, 1));
        LoadedIcs serial = IcLoader.load(p);
        List<LoadedIcs> ranks = loadOn(4, p);
        assertCStyle(ranks, serial);
        assertUnionEqualsSerial(ranks, serial);
        for (int r = 0; r < 4; r++) {
            Particles q = ranks.get(r).particles();
            int n2 = 0;
            for (int i = 0; i < q.count(); i++) {
                if (q.type()[i] == 2) {
                    n2++;
                    assertEquals(0.5, q.mass()[i]);
                }
            }
            assertEquals(r < 3 ? 1 : 0, n2);
            assertEquals(250 + (r < 3 ? 1 : 0), q.count());
        }
    }

    // ---------------------------------------------------------------- start from a snapshot (RestartFlag 2)

    private static List<LoadedIcs> snapshotOn(int np, Parameters p) {
        return ThreadCommunicator.map(np, c -> IcLoader.load(c, p, true));
    }

    @Test
    void snapshotStartReadsDensityAndHsml(@TempDir Path dir) throws Exception {
        for (int format : new int[] {1, 2}) {
            Path file = syntheticGas(Files.createDirectory(dir.resolve("f" + format)), 100, 61, 1, false, format);
            SnapshotFile f = SnapshotFile.open(file, format);
            float[] u = f.readFloats(Block.U);
            float[] rho = f.readFloats(Block.RHO);
            float[] hsml = f.readFloats(Block.HSML);
            Parameters params = params("galaxy.param", file)
                    .withOverride(Param.ICFormat, Integer.toString(format));
            LoadedIcs ics = IcLoader.load(new SerialCommunicator(), params, true);
            Particles p = ics.particles();
            assertEquals(100, p.gasCount());
            for (int i = 0; i < 100; i++) {
                assertEquals((double) u[i], p.entropy()[i]);
                assertEquals((double) rho[i], p.density()[i]);
                assertEquals((double) hsml[i], p.hsml()[i]);
            }
        }
    }

    @Test
    void loadedIcsSayWhetherTheyComeFromASnapshot(@TempDir Path dir) throws Exception {
        Parameters p = params("galaxy.param", syntheticGas(dir, 100, 61, 1, false));
        for (int np : new int[] {1, 3}) {
            for (int r = 0; r < np; r++) {
                assertTrue(snapshotOn(np, p).get(r).fromSnapshot());
                assertFalse(loadOn(np, p).get(r).fromSnapshot());
            }
        }
        assertFalse(IcLoader.load(p).fromSnapshot());
    }

    @Test
    void snapshotStartSameParticlesAtEveryNp(@TempDir Path dir) throws Exception {
        for (int numFiles : new int[] {1, 4}) {
            Path base = syntheticGas(Files.createDirectory(dir.resolve("n" + numFiles)), 100, 61, numFiles, false);
            Parameters p = params("galaxy.param", base).withOverride(Param.PartAllocFactor, "3");
            LoadedIcs serial = IcLoader.load(new SerialCommunicator(), p, true);
            Particles s = serial.particles();
            Map<Integer, Integer> gasById = new HashMap<>();
            for (int i = 0; i < s.gasCount(); i++) {
                gasById.put(s.id()[i], i);
                assertEquals(6.0 + s.id()[i], s.density()[i]);
                assertEquals(2.0 + s.id()[i], s.hsml()[i]);
            }
            assertEquals(100, gasById.size());
            for (int np : new int[] {1, 2, 3, 5}) {
                for (int chunk : new int[] {1, 7, 1000}) {
                    List<LoadedIcs> ranks = ThreadCommunicator.map(np, c -> IcLoader.load(c, p, chunk, true));
                    assertUnionEqualsSerial(ranks, serial);
                    int gas = 0;
                    for (LoadedIcs r : ranks) {
                        Particles q = r.particles();
                        for (int i = 0; i < q.gasCount(); i++) {
                            String where = "files " + numFiles + " np " + np + " chunk " + chunk + " ID " + q.id()[i];
                            int j = gasById.get(q.id()[i]);
                            assertEquals(s.entropy()[j], q.entropy()[i], where);
                            assertEquals(s.density()[j], q.density()[i], where);
                            assertEquals(s.hsml()[j], q.hsml()[i], where);
                        }
                        gas += q.gasCount();
                    }
                    assertEquals(100, gas);
                }
            }
        }
    }

    @Test
    void snapshotStartIgnoresInitGasTemp(@TempDir Path dir) throws Exception {
        // MinGasTemp 50 K gives this MinEgySpec (see minEgySpecFloorsU); 1000 K is 20 times that
        double floor = 0.50763422216907808;
        Parameters p = params("galaxy.param", syntheticGas(dir, 100, 61, 1, true))
                .withOverride(Param.MinGasTemp, "50").withOverride(Param.InitGasTemp, "1000");
        for (int np : new int[] {1, 3}) {
            for (boolean fromSnapshot : new boolean[] {true, false}) {
                double zeroU = fromSnapshot ? floor : 20 * floor;
                int seen = 0;
                for (LoadedIcs r : ThreadCommunicator.map(np, c -> IcLoader.load(c, p, fromSnapshot))) {
                    Particles q = r.particles();
                    for (int i = 0; i < q.gasCount(); i++) {
                        double want = q.id()[i] % 2 == 0 ? zeroU : 1 + 0.25 * q.id()[i];
                        assertEquals(want, q.entropy()[i], want * 1e-14, "fromSnapshot " + fromSnapshot);
                        seen++;
                    }
                }
                assertEquals(100, seen);
            }
        }
    }

    /** Removes a block, with its label record, from a format-2 file. */
    private static void dropBlock(Path file, Block block) throws IOException {
        byte[] b = Files.readAllBytes(file);
        ByteBuffer in = ByteBuffer.wrap(b).order(SnapshotFile.open(file, 2).order());
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (int at = 0; at < b.length;) {
            int length = 16 + 8 + in.getInt(at + 16);
            if (!block.label().equals(new String(b, at + 4, 4, StandardCharsets.US_ASCII))) {
                out.write(b, at, length);
            }
            at += length;
        }
        assertTrue(out.size() < b.length, "no block " + block + " in " + file);
        Files.write(file, out.toByteArray());
    }

    /** One file split over the ranks, and three files of which only the second lacks the block. */
    private static void assertMissingBlockFailsOnEveryRank(Path dir, Block block) throws Exception {
        for (int numFiles : new int[] {1, 3}) {
            Path base = syntheticGas(Files.createDirectory(dir.resolve("n" + numFiles)), 100, 61, numFiles, false, 2);
            Path bad = numFiles == 1 ? base : Path.of(base + ".1");
            dropBlock(bad, block);
            Parameters p = params("galaxy.param", base).withOverride(Param.ICFormat, "2")
                    .withOverride(Param.PartAllocFactor, "3");
            for (int np : new int[] {1, 3}) {
                Throwable[] f = failuresOn(np, p, true);
                for (int r = 0; r < np; r++) {
                    assertTrue(f[r] instanceof IOException,
                            "files " + numFiles + " np " + np + " rank " + r + ": " + f[r]);
                    assertTrue(f[r].getMessage().contains(bad.toString()), f[r].getMessage());
                    assertTrue(f[r].getMessage().contains(block.name()), f[r].getMessage());
                }
                // initial conditions do not need it
                assertArrayEquals(new Throwable[np], failuresOn(np, p, false));
            }
        }
    }

    @Test
    void snapshotStartWithoutHsmlFailsOnEveryRank(@TempDir Path dir) throws Exception {
        assertMissingBlockFailsOnEveryRank(dir, Block.HSML);
    }

    @Test
    void snapshotStartWithoutDensityFailsOnEveryRank(@TempDir Path dir) throws Exception {
        assertMissingBlockFailsOnEveryRank(dir, Block.RHO);
    }

    @Test
    void snapshotStartWithoutGasNeedsNoDensityNorHsml(@TempDir Path dir) throws Exception {
        Path noGas = synthetic(Files.createDirectory(dir.resolve("none")), 100, 37, 1);
        // 2 gas particles over 3 files: some file has no gas, hence neither block
        Path someGas = syntheticGas(Files.createDirectory(dir.resolve("some")), 2, 61, 3, false);
        int without = 0;
        for (int f = 0; f < 3; f++) {
            without += SnapshotFile.open(Path.of(someGas + "." + f), 1).has(Block.RHO) ? 0 : 1;
        }
        assertTrue(without > 0, "every file has gas");
        for (Path base : List.of(noGas, someGas)) {
            Parameters p = params("galaxy.param", base).withOverride(Param.PartAllocFactor, "6");
            LoadedIcs serial = IcLoader.load(p);
            for (int np : new int[] {1, 2}) {
                assertUnionEqualsSerial(snapshotOn(np, p), serial);
            }
        }
    }

    @Test
    void chunkOfTheLongestRecordFitsAnIntBuffer() {
        int longest = es.udc.gac.jgadget.particles.ParticleCodec.RECORD_BYTES + 3 * Double.BYTES;
        for (int mb : new int[] {2047, 2048, 100000}) {
            assertTrue((long) IcLoader.chunkRecords(mb) * longest <= Integer.MAX_VALUE, "BufferSize " + mb);
        }
        assertEquals(7710, IcLoader.chunkRecords(1)); // 1048576 / 136
        assertEquals(1, IcLoader.chunkRecords(0));
    }
}
