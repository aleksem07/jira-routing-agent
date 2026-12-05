package routing;

import org.codehaus.jackson.JsonFactory;
import org.codehaus.jackson.JsonParser;
import org.codehaus.jackson.JsonToken;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.DateTimeException;
import java.time.Instant;
import java.time.OffsetDateTime;
import java.util.Base64;
import java.util.HashSet;
import java.util.concurrent.locks.Lock;
import java.util.function.Supplier;
import java.util.regex.Pattern;

/** Both the service and the operator enter the same Jira cluster lock. */
final class AssignmentGate {
    private static final JsonFactory JSON = new JsonFactory();
    private static final Pattern TIMESTAMP = Pattern.compile(
            "\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d{1,6})?(?:Z|[+-]\\d{2}:?\\d{2})");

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

        boolean matches(long id, long updated, Object completion, String candidate, Instant targetCreated) {
            return issueId.equals(Long.toString(id)) && version.equals(Long.toString(updated))
                    && completion instanceof String && ((String) completion).length() <= 1024
                    && digest.equals(sha256((String) completion))
                    && confirmationMatches((String) completion, candidate, targetCreated);
        }
    }

    private static boolean confirmationMatches(String completion, String candidate, Instant targetCreated) {
        try (JsonParser parser = JSON.createJsonParser(completion)) {
            if (parser.nextToken() != JsonToken.START_OBJECT) return false;
            var fields = new HashSet<String>();
            String worker = null;
            Instant completed = null;
            Instant confirmed = null;
            while (parser.nextToken() == JsonToken.FIELD_NAME) {
                String field = parser.getCurrentName();
                if (!fields.add(field)) return false;
                JsonToken value = parser.nextToken();
                if ("label".equals(field)) {
                    if (value != JsonToken.START_ARRAY || parser.nextToken() != JsonToken.VALUE_STRING
                            || parser.nextToken() != JsonToken.VALUE_STRING
                            || parser.nextToken() != JsonToken.END_ARRAY) return false;
                    continue;
                }
                if (value != JsonToken.VALUE_STRING) return false;
                switch (field) {
                    case "worker": worker = parser.getText(); break;
                    case "completed_at": completed = timestamp(parser.getText()); break;
                    case "confirmed_at": confirmed = timestamp(parser.getText()); break;
                    default: return false;
                }
            }
            return parser.getCurrentToken() == JsonToken.END_OBJECT && parser.nextToken() == null
                    && fields.size() == 4 && candidate.equals(worker) && completed != null && confirmed != null
                    && !confirmed.isBefore(completed) && confirmed.isBefore(targetCreated);
        } catch (IOException | DateTimeException error) {
            return false;
        }
    }

    private static Instant timestamp(String value) {
        if (!TIMESTAMP.matcher(value).matches()) throw new DateTimeException("Invalid completion timestamp");
        return OffsetDateTime.parse(value.replaceFirst("([+-]\\d{2})(\\d{2})$", "$1:$2")).toInstant();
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

    static String resolveUnknown(Lock lock, Receipts receipts, String operation, String original,
                                 String reviewer, String outcome, String reason, Supplier<Boolean> verify) {
        lock.lock();
        try {
            String prefix = original + "|";
            String review = prefix + "review|" + reviewer + "|" + sha256(outcome + "|" + reason) + "|";
            String previous = receipts.get(operation);
            if (previous != null && previous.startsWith(review)) return outcome;
            if (previous != null && (!previous.startsWith(prefix) || !previous.endsWith("|unknown"))) {
                return "conflict";
            }
            if ((previous == null && "assigned".equals(outcome)) || !verify.get()) return "conflict";
            String note = Base64.getUrlEncoder().withoutPadding().encodeToString(reason.getBytes(StandardCharsets.UTF_8));
            receipts.put(operation, review + Instant.now() + "|" + note + "|" + outcome);
            return outcome;
        } finally {
            lock.unlock();
        }
    }
}
