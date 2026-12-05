package routing;

import java.util.concurrent.locks.Lock;
import java.util.function.Supplier;

/** Both the service and the operator enter the same Jira cluster lock. */
final class AssignmentGate {
    interface Receipts {
        String get(String operation);
        void put(String operation, String value);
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
