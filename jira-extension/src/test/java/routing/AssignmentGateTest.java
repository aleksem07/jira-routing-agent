package routing;

import org.junit.Test;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.concurrent.locks.*;
import static org.junit.Assert.*;

public class AssignmentGateTest {
    private final Lock lock = new ReentrantLock();
    private final ConcurrentMap<String,String> records = new ConcurrentHashMap<>();
    private final AssignmentGate.Receipts receipts = new AssignmentGate.Receipts() {
        public String get(String id) { return records.get(id); }
        public void put(String id, String value) { records.put(id, value); }
    };

    @Test public void concurrentDeliveryWritesOnce() throws Exception {
        AtomicInteger writes = new AtomicInteger();
        Callable<String> command = () -> AssignmentGate.run(lock, receipts, "operation", "anna",
                () -> { writes.incrementAndGet(); return "assigned"; });
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            Future<String> first = pool.submit(command);
            Future<String> second = pool.submit(command);
            assertEquals("assigned", first.get(5, TimeUnit.SECONDS));
            assertEquals("assigned", second.get(5, TimeUnit.SECONDS));
            assertEquals(1, writes.get());
            assertEquals("denied", AssignmentGate.run(lock, receipts, "operation", "other",
                    () -> { throw new AssertionError(); }));
        } finally { pool.shutdownNow(); }
    }

    @Test public void interruptedWriteIsNotReissued() {
        assertThrows(IllegalStateException.class, () -> AssignmentGate.run(lock, receipts, "op", "worker",
                () -> { throw new IllegalStateException(); }));
        assertEquals("unknown", AssignmentGate.run(lock, receipts, "op", "worker",
                () -> { throw new AssertionError(); }));
    }

    @Test public void evidenceBindsSourceIdentityVersionAndField() {
        String completion = "{\"worker\":\"anna\"}";
        String proof = "DEMO-11:11:123:" + AssignmentGate.sha256(completion);
        var source = AssignmentServlet.parseEvidence(new String[]{proof}, "DEMO-1").get(0);
        assertTrue(source.matches(11L, 123L, completion));
        assertFalse(source.matches(12L, 123L, completion));
        assertFalse(source.matches(11L, 124L, completion));
        assertFalse(source.matches(11L, 123L, completion.replace("anna", "ilya")));
        assertFalse(source.matches(11L, 123L, null));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(null, "DEMO-1"));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(new String[]{proof, proof}, "DEMO-1"));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(new String[]{proof}, "DEMO-11"));
    }
}
