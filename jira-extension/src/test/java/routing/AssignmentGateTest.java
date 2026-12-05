package routing;

import org.junit.Test;
import java.time.Instant;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import java.util.concurrent.locks.*;
import static org.junit.Assert.*;

public class AssignmentGateTest {
    private static final Instant TARGET_CREATED = Instant.parse("2026-12-05T12:00:00Z");
    private static final String COMPLETION = "{\"worker\":\"anna\",\"completed_at\":\"2026-12-04T10:00:00Z\","
            + "\"confirmed_at\":\"2026-12-04T12:00:00+0100\",\"label\":[\"revoke\",\"vpn\"]}";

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
        String proof = "DEMO-11:11:123:" + AssignmentGate.sha256(COMPLETION);
        var source = AssignmentServlet.parseEvidence(new String[]{proof}, "DEMO-1").get(0);
        assertTrue(source.matches(11L, 123L, COMPLETION, "anna", "revoke_vpn", TARGET_CREATED));
        assertFalse(source.matches(12L, 123L, COMPLETION, "anna", "revoke_vpn", TARGET_CREATED));
        assertFalse(source.matches(11L, 124L, COMPLETION, "anna", "revoke_vpn", TARGET_CREATED));
        assertFalse(source.matches(11L, 123L, COMPLETION.replace("anna", "ilya"), "anna", "revoke_vpn", TARGET_CREATED));
        assertFalse(source.matches(11L, 123L, null, "anna", "revoke_vpn", TARGET_CREATED));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(null, "DEMO-1"));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(new String[]{proof, proof}, "DEMO-1"));
        assertThrows(IllegalArgumentException.class,
                () -> AssignmentServlet.parseEvidence(new String[]{proof}, "DEMO-11"));
    }

    @Test public void evidenceRequiresSelectedWorkerAndConfirmationBeforeTargetCreation() {
        var source = new AssignmentGate.Evidence("DEMO-11:11:123:" + AssignmentGate.sha256(COMPLETION));
        assertFalse(source.matches(11L, 123L, COMPLETION, "ilya", "revoke_vpn", TARGET_CREATED));
        assertFalse(source.matches(11L, 123L, COMPLETION, "anna", "grant_vpn", TARGET_CREATED));
        assertFalse(source.matches(11L, 123L, COMPLETION, "anna", "revoke_vpn", Instant.parse("2026-12-04T11:00:00Z")));
        assertFalse(source.matches(11L, 123L, COMPLETION, "anna", "revoke_vpn", Instant.parse("2026-12-04T10:59:59Z")));
        assertTrue(source.matches(11L, 123L, COMPLETION, "anna", "revoke_vpn", Instant.parse("2026-12-04T11:00:00.001Z")));
    }

    @Test public void rejectsMalformedCompletionEvenWithMatchingDigest() {
        for (String invalid : new String[]{
                COMPLETION.replace("2026-12-04T12:00:00+0100", "yesterday"),
                COMPLETION.replace("2026-12-04T12:00:00+0100", "2026-12-04T09:00:00Z"),
                COMPLETION.replace("\"worker\":\"anna\"", "\"worker\":\"ilya\",\"worker\":\"anna\""),
                COMPLETION + " {}"}) {
            var source = new AssignmentGate.Evidence("DEMO-11:11:123:" + AssignmentGate.sha256(invalid));
            assertFalse(source.matches(11L, 123L, invalid, "anna", "revoke_vpn", TARGET_CREATED));
        }
    }

    @Test public void reviewedUnknownIsTerminalAndRejectsLateAssignment() {
        String original = "agent|assign|123|anna";
        assertEquals("not_applied", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "not_applied", "Reviewed issue history", () -> true));
        assertEquals("denied", AssignmentGate.run(lock, receipts, "op", original + "|digest",
                () -> { throw new AssertionError("Late assignment must not write"); }));
        assertEquals("not_applied", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "not_applied", "Reviewed issue history",
                () -> { throw new AssertionError("The same decision is already recorded"); }));
        assertEquals("conflict", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "human_override", "Different decision", () -> true));
    }

    @Test public void manualReviewChecksCurrentVersionAndPreservesKnownReceipt() {
        String original = "agent|assign|123|anna";
        assertEquals("conflict", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "assigned", "No receipt", () -> true));
        records.put("op", original + "|digest|unknown");
        assertEquals("conflict", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "assigned", "Stale issue", () -> false));
        assertEquals(original + "|digest|unknown", records.get("op"));
        assertEquals("assigned", AssignmentGate.resolveUnknown(lock, receipts, "op", original,
                "duty", "assigned", "Verified assignment", () -> true));
        records.put("other-op", original + "|digest|conflict");
        assertEquals("conflict", AssignmentGate.resolveUnknown(lock, receipts, "other-op", original,
                "duty", "not_applied", "Already resolved", () -> true));
        assertEquals(original + "|digest|conflict", records.get("other-op"));
    }

    @Test public void disabledGateBlocksOnlyAutomaticWrites() {
        AtomicBoolean enabled = new AtomicBoolean();
        AtomicInteger writes = new AtomicInteger();
        assertEquals("auto_disabled", AssignmentGate.run(lock, receipts, "auto", "agent",
                () -> AssignmentGate.writeIfEnabled(false, enabled::get, () -> {
                    writes.incrementAndGet();
                    return "assigned";
                })));
        assertEquals(0, writes.get());
        assertEquals("assigned", AssignmentGate.run(lock, receipts, "manual", "operator",
                () -> AssignmentGate.writeIfEnabled(true, enabled::get, () -> {
                    writes.incrementAndGet();
                    return "assigned";
                })));
        assertEquals(1, writes.get());
        assertTrue(records.get("auto").endsWith("|auto_disabled"));
    }

    @Test public void concurrentAutomaticCommandPreservesTheManualAssignment() throws Exception {
        AtomicReference<String> assignee = new AtomicReference<>();
        CountDownLatch manualOwnsLock = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            Future<String> manual = pool.submit(() -> AssignmentGate.run(lock, receipts, "manual", "owner", () -> {
                assignee.set("ilya");
                manualOwnsLock.countDown();
                try {
                    if (!release.await(5, TimeUnit.SECONDS)) throw new AssertionError("manual write did not resume");
                } catch (InterruptedException error) {
                    Thread.currentThread().interrupt();
                    throw new AssertionError(error);
                }
                return "assigned";
            }));
            assertTrue(manualOwnsLock.await(5, TimeUnit.SECONDS));
            Future<String> auto = pool.submit(() -> AssignmentGate.run(lock, receipts, "auto", "agent",
                    () -> assignee.compareAndSet(null, "anna") ? "assigned" : "conflict"));
            release.countDown();
            assertEquals("assigned", manual.get(5, TimeUnit.SECONDS));
            assertEquals("conflict", auto.get(5, TimeUnit.SECONDS));
            assertEquals("ilya", assignee.get());
        } finally {
            pool.shutdownNow();
        }
    }

}
