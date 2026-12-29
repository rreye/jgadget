// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (read_ic.c: read_ic, read_file, distribute_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

/**
 * Assignment of initial-conditions files to reading groups ({@code distribute_file}, read_ic.c:724-757):
 * every task gets exactly one file, and the number of tasks per file is as even as the recursive
 * halving allows.
 */
public final class DistributeFile {

    private DistributeFile() {
    }

    /**
     * The file a task takes part in.
     *
     * @param fileNr     number of the file
     * @param masterTask the task that reads the file and distributes it
     * @param lastTask   the last task of the group {@code [masterTask..lastTask]}
     */
    public record Layout(int fileNr, int masterTask, int lastTask) {
    }

    /**
     * Port of {@code distribute_file(nFiles, 0, 0, nTask-1, ...)} for task {@code rank}.
     *
     * @throws IllegalArgumentException if {@code nFiles} is not in {@code [1, nTask]} (C never calls it then: the
     *                                  extra files are read by {@code read_ic}'s {@code while(rest_files > NTask)}
     *                                  loop) or {@code rank} is not in {@code [0, nTask)}
     */
    public static Layout of(int rank, int nTask, int nFiles) {
        if (nTask < 1 || rank < 0 || rank >= nTask) {
            throw new IllegalArgumentException("rank " + rank + " out of range for " + nTask + " tasks");
        }
        if (nFiles < 1 || nFiles > nTask) {
            throw new IllegalArgumentException(
                    "nFiles must be in [1, nTask=" + nTask + "], got " + nFiles);
        }
        int firstFile = 0;
        int firstTask = 0;
        int lastTask = nTask - 1;
        // the recursion only descends into the half containing rank
        while (nFiles > 1) {
            int ntask = lastTask - firstTask + 1;
            int filesLeft = (int) (((double) (ntask / 2)) / ntask * nFiles);
            if (filesLeft <= 0) {
                filesLeft = 1;
            }
            if (filesLeft >= nFiles) {
                filesLeft = nFiles - 1;
            }
            int filesRight = nFiles - filesLeft;
            int tasksLeft = ntask / 2;
            if (rank <= firstTask + tasksLeft - 1) {
                nFiles = filesLeft;
                lastTask = firstTask + tasksLeft - 1;
            } else {
                nFiles = filesRight;
                firstFile += filesLeft;
                firstTask += tasksLeft;
            }
        }
        return new Layout(firstFile, firstTask, lastTask);
    }
}
