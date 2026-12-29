// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (begrun.c: read_parameter_file, open_outputfiles), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;

/**
 * Start-up work that only rank 0 does (reading the input files, creating the output files), with its outcome
 * broadcast so that a failure is raised on every rank alike. Collective: every rank calls each method.
 */
final class RootIo {

    private RootIo() {
    }

    /**
     * Rank 0 reads the parameter file and, if not {@code null}, the configuration file, and broadcasts their bytes
     * (a status and the lengths first, as an {@code int[]}); every rank returns the texts, decoded as UTF-8. The
     * other ranks never open the files. A failure on rank 0 is raised on every rank; a missing parameter file
     * with C's message.
     */
    static String[] readOnRoot(Communicator c, Path paramFile, Path configFile)
            throws ParameterException, IOException {
        Path[] files = configFile == null ? new Path[] {paramFile} : new Path[] {paramFile, configFile};
        int n = files.length;
        // head: status (0 ok, 1 not found, 2 other I/O error), index of the failed file, then the lengths
        int[] head = new int[2 + n];
        byte[][] bytes = new byte[n][];
        IOException failure = null;
        if (c.rank() == 0) {
            for (int i = 0; i < n && failure == null; i++) {
                try {
                    bytes[i] = Files.readAllBytes(files[i]);
                    head[2 + i] = bytes[i].length;
                } catch (IOException e) {
                    failure = e;
                    head[0] = e instanceof NoSuchFileException ? 1 : 2;
                    head[1] = i;
                }
            }
        }
        c.bcast(head, 0, head.length, 0);
        if (head[0] != 0) {
            if (head[0] == 1 && head[1] == 0) {
                throw new ParameterException(ParameterFile.notFoundMessage(paramFile));
            }
            throw failure != null ? failure : new IOException("task 0 could not read " + files[head[1]]);
        }
        String[] texts = new String[n];
        for (int i = 0; i < n; i++) {
            if (bytes[i] == null) {
                bytes[i] = new byte[head[2 + i]];
            }
            c.bcast(bytes[i], 0, head[2 + i], 0);
            // strict decoding, as Files.readString: a malformed file fails alike on every rank
            texts[i] = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes[i])).toString();
        }
        return texts;
    }

    /** Work that only rank 0 does. */
    @FunctionalInterface
    interface RootAction {
        void run() throws IOException, ParameterException;
    }

    /**
     * Runs {@code action} on rank 0 and broadcasts whether it succeeded, so that a failure is raised on every rank
     * (rank 0 rethrows its exception; the message the others raise is never printed).
     */
    static void onRoot(Communicator c, RootAction action) throws IOException, ParameterException {
        Exception failure = null;
        if (c.rank() == 0) {
            try {
                action.run();
            } catch (IOException | ParameterException | RuntimeException e) {
                failure = e;
            }
        }
        int[] status = {failure == null ? 0 : 1};
        c.bcast(status, 0, 1, 0);
        if (failure instanceof IOException e) {
            throw e;
        }
        if (failure instanceof ParameterException e) {
            throw e;
        }
        if (failure instanceof RuntimeException e) {
            throw e;
        }
        if (status[0] != 0) {
            throw new IOException("start-up failed on task 0");
        }
    }
}
