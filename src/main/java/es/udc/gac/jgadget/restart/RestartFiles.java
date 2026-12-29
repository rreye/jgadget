// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.restart;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInput;
import java.io.DataInputStream;
import java.io.DataOutput;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * The restart files, one per rank ({@code restart()} of {@code restart.c}): {@code OutputDir + RestartFile + "." +
 * rank}. This class owns the names, the turns, the header and the failures; what the files hold is up to a
 * {@link Body} and a {@link Reader}.
 *
 * <p>As C, the ranks work in groups so that at most {@code NumFilesWrittenInParallel} files are accessed at the same
 * time, and the previous file of every rank ends as {@code <file>.bak}. Unlike C:
 * <ul>
 *   <li>every rank first writes {@code <file>.tmp}; only when all have succeeded do they rename the previous files
 *       to {@code .bak} and the temporaries to their final names. If writing a temporary fails, the previous files and
 *       their {@code .bak} are left as they were (while writing there are three files per rank on disk, not two). If a
 *       rename fails, every rank tries to move back the file it had renamed to {@code .bak}: the older {@code .bak}
 *       that the rename replaced is lost. Moving back can fail too: the message then also names the lowest task whose
 *       previous file is still the {@code .bak};</li>
 *   <li>before any body is read, every header is checked: format version, complete file, number of ranks, build
 *       options, and the step, which must be that of rank 0 (C compares only {@code Time}).</li>
 * </ul>
 *
 * <p>Both methods are collective and so are their failures: whatever goes wrong on a rank, every rank throws the same
 * type with the same message, which names the lowest failing task.
 *
 * <p>Format, big endian ({@link DataOutput}): the 8 bytes {@code JGRESTRT}, {@code int} version, {@code long} length
 * of the whole file, {@code int} rank, {@code int} NTask, the build options ({@code writeUTF}), {@code long} step, and
 * the body.
 */
public final class RestartFiles {

    private static final byte[] MAGIC = "JGRESTRT".getBytes(StandardCharsets.US_ASCII);
    /** Position of the file length, which is written last. */
    private static final int LENGTH_OFFSET = MAGIC.length + Integer.BYTES;
    private static final int BUFFER_BYTES = 1 << 20;

    private RestartFiles() {
    }

    /**
     * Writes the state of this rank. It runs while other ranks wait for their turn, so it <b>must not
     * communicate</b>. An {@link IOException} or unchecked exception fails the write on every rank.
     */
    @FunctionalInterface
    public interface Body {
        void write(DataOutput out) throws IOException;
    }

    /**
     * Reads what the {@link Body} of the same rank wrote, all of it: bytes left over are an error, as is reading past
     * the end. It runs while other ranks wait for their turn, so it <b>must not communicate</b>: collective set-up
     * goes before or after {@link RestartFiles#read}. An {@link IOException}, an unchecked exception or an
     * {@link OutOfMemoryError} (the sizes come from the file and from the parameters) fails the read on every rank.
     */
    @FunctionalInterface
    public interface Reader {
        void read(RestartHeader header, DataInput in) throws IOException;
    }

    /** Local work of one rank. */
    private interface Action {
        void run() throws IOException;
    }

    /**
     * Writes the restart files of all the ranks ({@code restart(0)}). Collective.
     *
     * @param params {@code OutputDir}, {@code RestartFile} and {@code NumFilesWrittenInParallel}
     * @param header the header, the same on every rank
     * @throws ParameterException       if {@code NumFilesWrittenInParallel} is below 1 or above the number of ranks
     *                                  ({@code endrun(2131)})
     * @throws IOException              if some rank could not write or rename its file. After a failed write the
     *                                  previous restart files and their {@code .bak} are untouched; after a failed
     *                                  rename a rollback is only attempted, and older {@code .bak} files may be lost;
     *                                  if the rollback fails too, the message says where the previous file is
     * @throws IllegalArgumentException if the header is for another number of ranks
     */
    public static void write(Communicator c, Parameters params, RestartHeader header, Body body)
            throws IOException, ParameterException {
        int groupSize = groupSize(c, params);
        if (header.nTask() != c.size()) {
            throw new IllegalArgumentException("header for " + header.nTask() + " tasks written by " + c.size());
        }
        Path file = file(params, c.rank());
        Path tmp = Path.of(file + ".tmp");
        Path bak = Path.of(file + ".bak");
        try {
            agree(c, inTurns(c, groupSize, () -> writeFile(tmp, c.rank(), header, body)));
        } catch (IOException e) {
            deleteQuietly(tmp, e);
            throw e;
        }

        boolean[] done = new boolean[2]; // previous file moved to .bak, new file in place
        try {
            agree(c, attempt(() -> {
                if (Files.exists(file)) {
                    Files.move(file, bak, StandardCopyOption.ATOMIC_MOVE);
                    done[0] = true;
                }
                Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE);
                done[1] = true;
            }));
        } catch (IOException e) {
            // back to the previous set on every rank: a mixture of steps could not be read
            deleteQuietly(done[1] ? file : tmp, e);
            Exception undo = done[0] ? attempt(() -> moveBack(bak, file)) : null;
            try {
                agree(c, undo); // also the ranks with nothing to undo
            } catch (IOException e2) {
                IOException both = new IOException(e.getMessage() + "; " + e2.getMessage()
                        + "; other tasks may be in the same state", e);
                both.addSuppressed(e2);
                throw both;
            }
            throw e;
        }
    }

    private static void moveBack(Path bak, Path file) throws IOException {
        try {
            Files.move(bak, file, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            throw new IOException("could not move back the previous restart file, which is in " + bak + " (" + e + ")",
                    e);
        }
    }

    /**
     * Reads the restart files of all the ranks ({@code restart(1)}). Collective. No {@code reader} is called unless
     * the headers of all the files are right.
     *
     * @param params  the parameters given to this run (not those in the file): {@code OutputDir}, {@code RestartFile}
     *                and {@code NumFilesWrittenInParallel}
     * @param options the build options of this run
     * @return the header, the same on every rank
     * @throws ParameterException as {@link #write}
     * @throws IOException        if some file is missing, incomplete, of another version, number of ranks, build
     *                            options or step, or if some {@code reader} failed or left bytes unread
     */
    public static RestartHeader read(Communicator c, Parameters params, BuildOptions options, Reader reader)
            throws IOException, ParameterException {
        int groupSize = groupSize(c, params);
        Path file = file(params, c.rank());
        RestartHeader[] header = new RestartHeader[1];
        agree(c, inTurns(c, groupSize, () -> {
            try (DataInputStream in = open(file)) {
                header[0] = readHeader(in, file, c, options);
            }
        }));

        byte[] step0 = ByteBuffer.allocate(Long.BYTES).putLong(header[0].step()).array();
        c.bcast(step0, 0, step0.length, 0);
        long step = ByteBuffer.wrap(step0).getLong();
        agree(c, attempt(() -> {
            if (header[0].step() != step) {
                throw new IOException("the restart file " + file + " is of step " + header[0].step()
                        + ", not consistent with the one on task 0, of step " + step);
            }
        }));

        agree(c, inTurns(c, groupSize, () -> {
            try (DataInputStream in = open(file)) {
                RestartHeader h = readHeader(in, file, c, options);
                try {
                    reader.read(h, in);
                } catch (OutOfMemoryError e) {
                    throw new IOException("not enough memory to read the restart file " + file + " (" + e.getMessage()
                            + "): PartAllocFactor or TreeAllocFactor may be too large for the Java heap", e);
                } catch (EOFException e) {
                    throw new IOException("the restart file " + file + " holds less than what is read from it", e);
                }
                if (in.read() >= 0) {
                    throw new IOException("the restart file " + file + " holds more than what is read from it");
                }
            }
        }));
        return header[0];
    }

    /** {@code nprocgroup}: the number of ranks that take turns. */
    private static int groupSize(Communicator c, Parameters params) throws ParameterException {
        int parallel = params.getInt(Param.NumFilesWrittenInParallel);
        if (parallel < 1) {
            throw new ParameterException("NumFilesWrittenInParallel must be at least 1, got " + parallel);
        }
        if (c.size() < parallel) {
            throw new ParameterException("Number of processors (" + c.size()
                    + ") must be larger than or equal to NumFilesWrittenInParallel (" + parallel + ")");
        }
        return (c.size() + parallel - 1) / parallel;
    }

    private static Path file(Parameters params, int rank) {
        return params.outputFile(params.getString(Param.RestartFile) + "." + rank);
    }

    /**
     * Runs {@code action} on every rank, one rank of each group at a time (restart.c:62-84). Collective: a rank that
     * fails still takes part in the remaining turns.
     *
     * @return the failure of this rank, or {@code null}
     */
    private static Exception inTurns(Communicator c, int groupSize, Action action) {
        Exception failure = null;
        for (int turn = 0; turn < groupSize; turn++) {
            if (c.rank() % groupSize == turn) {
                failure = attempt(action);
            }
            c.barrier();
        }
        return failure;
    }

    /** Runs {@code action} and returns its failure, or {@code null}. */
    private static Exception attempt(Action action) {
        try {
            action.run();
            return null;
        } catch (IOException | RuntimeException e) {
            return e;
        }
    }

    /**
     * Makes the failure of any rank the failure of all: if some rank has one, every rank throws the message of the
     * lowest such rank. Collective.
     */
    private static void agree(Communicator c, Exception failure) throws IOException {
        int[] first = new int[1];
        c.allreduce(new int[] {failure == null ? c.size() : c.rank()}, first, 1, ReduceOp.MIN);
        if (first[0] == c.size()) {
            return;
        }
        byte[] text = first[0] == c.rank() ? message(failure).getBytes(StandardCharsets.UTF_8) : null;
        int[] length = {text == null ? 0 : text.length};
        c.bcast(length, 0, 1, first[0]);
        if (text == null) {
            text = new byte[length[0]];
        }
        c.bcast(text, 0, length[0], first[0]);
        throw new IOException("task " + first[0] + ": " + new String(text, StandardCharsets.UTF_8), failure);
    }

    /** The message of a failure raised here, or the exception itself: a file system one may hold just a path. */
    private static String message(Exception e) {
        return e.getClass() == IOException.class && e.getMessage() != null ? e.getMessage() : e.toString();
    }

    private static void writeFile(Path tmp, int rank, RestartHeader header, Body body) throws IOException {
        try (FileChannel ch = FileChannel.open(tmp, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING)) {
            DataOutputStream out = new DataOutputStream(
                    new BufferedOutputStream(Channels.newOutputStream(ch), BUFFER_BYTES));
            out.write(MAGIC);
            out.writeInt(header.version());
            out.writeLong(0); // the length, below
            out.writeInt(rank);
            out.writeInt(header.nTask());
            out.writeUTF(header.options());
            out.writeLong(header.step());
            body.write(out);
            out.flush();
            ByteBuffer length = ByteBuffer.allocate(Long.BYTES).putLong(ch.position()).flip();
            for (long at = LENGTH_OFFSET; length.hasRemaining();) {
                at += ch.write(length, at);
            }
            // a full disk may only show up here (NFS), and the previous file is about to be replaced
            ch.force(true);
        }
    }

    private static DataInputStream open(Path file) throws IOException {
        try {
            return new DataInputStream(new BufferedInputStream(Files.newInputStream(file), BUFFER_BYTES));
        } catch (NoSuchFileException e) {
            throw new IOException("restart file " + file + " not found", e);
        }
    }

    /** Reads and checks everything before the body, all but the step. */
    private static RestartHeader readHeader(DataInputStream in, Path file, Communicator c, BuildOptions options)
            throws IOException {
        try {
            byte[] magic = new byte[MAGIC.length];
            in.readFully(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException(file + " is not a jgadget restart file");
            }
            int version = in.readInt();
            if (version != RestartHeader.VERSION) {
                throw new IOException("the restart file " + file + " has format version " + version
                        + ", this program reads version " + RestartHeader.VERSION);
            }
            long length = in.readLong();
            long size = Files.size(file);
            if (size < length) {
                throw new EOFException();
            }
            if (size > length) {
                throw new IOException("the restart file " + file + " is damaged: it has " + size + " bytes, not "
                        + length);
            }
            int rank = in.readInt();
            RestartHeader h = new RestartHeader(version, in.readInt(), in.readUTF(), in.readLong());
            if (h.nTask() != c.size()) {
                throw new IOException("the restart file " + file + " was written by " + h.nTask()
                        + " tasks, this run has " + c.size() + ": a restart needs the same number");
            }
            if (rank != c.rank()) {
                throw new IOException("the restart file " + file + " is that of task " + rank);
            }
            if (!h.options().equals(options.canonical())) {
                throw new IOException("the restart file " + file + " was written with the build options ["
                        + h.options() + "], this run has [" + options.canonical() + "]");
            }
            return h;
        } catch (EOFException e) {
            throw new IOException("the restart file " + file + " is truncated", e);
        }
    }

    private static void deleteQuietly(Path file, IOException primary) {
        try {
            Files.deleteIfExists(file);
        } catch (IOException e) {
            primary.addSuppressed(e);
        }
    }
}
