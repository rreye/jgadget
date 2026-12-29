// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class SerialCommunicatorTest extends CommunicatorContract {

    @Override
    int np() {
        return 1;
    }

    @Override
    void runRanks(int np, RankBody body) {
        assertEquals(1, np);
        try {
            body.run(new SerialCommunicator());
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Exception e) {
            throw new CommException("rank body failed", e);
        }
    }

    @Test
    void bcastCopiesNothingToSelf() {
        Communicator c = new SerialCommunicator();
        byte[] b = {1, 2, 3};
        double[] d = {1.5, 2.5};
        c.bcast(b, 0, 3, 0);
        c.bcast(d, 1, 1, 0);
        assertArrayEquals(new byte[] {1, 2, 3}, b);
        assertArrayEquals(new double[] {1.5, 2.5}, d, 0.0);
        assertThrows(IllegalArgumentException.class, () -> c.bcast(b, 0, 3, 1));
    }

    @Test
    void allgatherOfOneRank() {
        Communicator c = new SerialCommunicator();
        int[] out = new int[3];
        c.allgather(new int[] {4, 5}, 2, out);
        assertArrayEquals(new int[] {4, 5, 0}, out);
    }

    @Test
    void sendToSelfThrows() {
        Communicator c = new SerialCommunicator();
        byte[] b = new byte[4];
        assertThrows(CommException.class, () -> c.send(b, 0, 4, 0, 1));
        assertThrows(CommException.class, () -> c.ssend(b, 0, 4, 0, 1));
        assertThrows(CommException.class, () -> c.recv(b, 0, 4, 0, 1));
        assertThrows(CommException.class, () -> c.sendrecv(b, 0, 4, 0, 1, b, 0, 4, 0, 2));
    }

    @Test
    void sendrecvToSelfCopies() {
        Communicator c = new SerialCommunicator();
        byte[] s = {9, 8, 7};
        byte[] r = new byte[4];
        assertEquals(3, c.sendrecv(s, 0, 3, 0, 5, r, 1, 3, 0, 5));
        assertArrayEquals(new byte[] {0, 9, 8, 7}, r);
    }

    @Test
    void abortThrows() {
        assertThrows(CommException.class, () -> new SerialCommunicator().abort(3));
    }
}
