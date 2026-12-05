package routing;

import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.concurrent.locks.Lock;
import java.util.function.Supplier;

/** Both the service and the operator enter the same Jira cluster lock. */
final class AssignmentGate {
    static final class Evidence {
        final String key;
        private final String issueId;
        private final String version;
        private final String digest;

        Evidence(String proof) {
            if (!proof.matches("[A-Z][A-Z0-9_]{0,31}-[1-9][0-9]{0,15}:[0-9]{1,19}:[0-9]{1,17}:[a-f0-9]{64}")) {
                throw new IllegalArgumentException("Invalid assignment evidence");
            }
            String[] fields = proof.split(":");
            key = fields[0];
            issueId = fields[1];
            version = fields[2];
            digest = fields[3];
        }

        boolean matches(long id, long updated, Object completion) {
            return issueId.equals(Long.toString(id)) && version.equals(Long.toString(updated))
                    && completion instanceof String && digest.equals(sha256((String) completion));
        }
    }

    interface Receipts {
        String get(String operation);
        void put(String operation, String value);
    }

    static String sha256(String text) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8));
            return String.format("%064x", new BigInteger(1, digest));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 unavailable", error);
        }
    }

    static String run(Lock lock, Receipts receipts, String operation, String binding,
                      Supplier<String> checkedWrite) {
        lock.lock();
        try {
            String prefix = binding + "|";
            String previous = receipts.get(operation);
            if (previous != null) {
                return previous.startsWith(prefix) ? previous.substring(prefix.length()) : "denied";
            }
            // Persist before the side effect. A crash between these writes requires reconciliation.
            receipts.put(operation, prefix + "unknown");
            String outcome = checkedWrite.get();
            receipts.put(operation, prefix + outcome);
            return outcome;
        } finally {
            lock.unlock();
        }
    }
}
