package routing;

import com.atlassian.beehive.ClusterLockService;
import com.atlassian.jira.bc.issue.IssueService;
import com.atlassian.jira.component.ComponentAccessor;
import com.atlassian.jira.issue.Issue;
import com.atlassian.jira.issue.fields.CustomField;
import com.atlassian.jira.permission.ProjectPermissions;
import com.atlassian.jira.security.xsrf.XsrfTokenGenerator;
import com.atlassian.jira.user.ApplicationUser;
import com.atlassian.sal.api.pluginsettings.PluginSettings;
import com.atlassian.sal.api.pluginsettings.PluginSettingsFactory;

import javax.servlet.http.HttpServlet;
import javax.servlet.http.HttpServletRequest;
import javax.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.locks.Lock;

public final class AssignmentServlet extends HttpServlet {
    private static final Set<String> REVIEW_OUTCOMES = Set.of("assigned", "not_applied", "human_override");

    private static String config(String key) {
        return System.getProperty("jira.routing." + key, "");
    }

    private static boolean member(ApplicationUser user, String group) {
        return user != null && user.isActive() && !group.isEmpty()
                && ComponentAccessor.getGroupManager().isUserInGroup(user, group);
    }

    private static ApplicationUser actor() {
        return ComponentAccessor.getJiraAuthenticationContext().getLoggedInUser();
    }

    private static boolean queueOwner(ApplicationUser user) {
        return member(user, config("operatorGroup")) && user.getKey().equals(config("ownerKey"))
                && !user.getKey().equals(config("agentKey")) && !user.getKey().equals(config("readerKey"))
                && !user.getKey().equals(config("executorKey"));
    }

    private static Issue visible(String key, ApplicationUser user) {
        if (key == null || !key.matches("[A-Z][A-Z0-9_]{0,31}-[1-9][0-9]{0,15}") || user == null) {
            return null;
        }
        IssueService.IssueResult result = ComponentAccessor.getIssueService().getIssue(user, key);
        if (!result.isValid()) return null;
        Issue issue = result.getIssue();
        return key.equals(issue.getKey()) && config("project").equals(issue.getProjectObject().getKey())
                && config("issueType").equals(issue.getIssueTypeId()) ? issue : null;
    }

    private static XsrfTokenGenerator csrf() {
        return ComponentAccessor.getComponent(XsrfTokenGenerator.class);
    }

    private static String html(String value) {
        return value.replace("&", "&amp;").replace("'", "&#39;").replace("<", "&lt;").replace(">", "&gt;");
    }

    @Override protected void doGet(HttpServletRequest req, HttpServletResponse res) throws IOException {
        ApplicationUser user = actor();
        Issue issue = visible(req.getParameter("issue"), user);
        if (issue == null || !member(user, config("operatorGroup")) || user.getKey().equals(config("agentKey"))) {
            res.sendError(403);
            return;
        }
        res.setHeader("Cache-Control", "no-store");
        res.setContentType("text/html;charset=UTF-8");
        res.getWriter().write("<title>Назначить исполнителя</title><form method='post'>"
                + "<h1>" + issue.getKey() + "</h1><input type='hidden' name='action' value='manual'>"
                + "<input type='hidden' name='issue' value='" + issue.getKey() + "'>"
                + "<input type='hidden' name='operation' value='" + UUID.randomUUID() + "'>"
                + "<input type='hidden' name='version' value='" + issue.getUpdated().getTime() + "'>"
                + "<input type='hidden' name='atl_token' value='" + html(csrf().generateToken(req)) + "'>"
                + "<label>Ключ пользователя Jira <input name='candidate' required></label>"
                + "<button>Назначить</button></form>");
    }

    @Override protected void doPost(HttpServletRequest req, HttpServletResponse res) throws IOException {
        req.setCharacterEncoding("UTF-8");
        ApplicationUser user = actor();
        String key = req.getParameter("issue");
        Issue issue = visible(key, user);
        String action = req.getParameter("action");
        boolean manual = "manual".equals(action);
        boolean resolving = "resolve".equals(action);
        if (issue == null || !member(user, config("operatorGroup")) || !authorized(req, user, manual, resolving)) {
            res.sendError(403);
            return;
        }
        String op = req.getParameter("operation");
        if (op == null || !op.matches("[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")) {
            res.sendError(400);
            return;
        }
        PluginSettings store = ComponentAccessor.getOSGiComponentInstanceOfType(PluginSettingsFactory.class)
                .createGlobalSettings();
        String receiptKey = "local.routing." + issue.getId() + "." + op;
        String status;
        if ("status".equals(action)) {
            String record = (String) store.get(receiptKey);
            status = record == null ? "unknown" : record.substring(record.lastIndexOf('|') + 1);
        } else {
            String candidate = req.getParameter("candidate");
            String version = req.getParameter("version");
            if ((!manual && !resolving && !"assign".equals(action)) || candidate == null
                    || !candidate.matches("[A-Za-z0-9._@-]{1,128}") || version == null
                    || !version.matches("[0-9]{1,17}")) {
                res.sendError(400);
                return;
            }
            String label = req.getParameter("label");
            if (!manual && !resolving && !AssignmentGate.supportedLabel(label)) {
                res.sendError(400);
                return;
            }
            String[] proofs = req.getParameterValues("evidence");
            List<AssignmentGate.Evidence> evidence;
            try {
                evidence = manual || resolving ? List.of() : parseEvidence(proofs, key);
            } catch (IllegalArgumentException error) {
                res.sendError(400);
                return;
            }
            // Beehive keeps lock names in the database. Bound the number of names.
            Lock lock = ComponentAccessor.getComponent(ClusterLockService.class)
                    .getLockForName("local.routing.assignment.slot." + (issue.getId() % 64));
            AssignmentGate.Receipts receipts = new AssignmentGate.Receipts() {
                public String get(String id) { return (String) store.get(id); }
                public void put(String id, String value) { store.put(id, value); }
            };
            if (resolving) {
                String outcome = req.getParameter("outcome");
                String reason = req.getParameter("reason");
                String observedVersion = req.getParameter("observed_version");
                if (outcome == null || !REVIEW_OUTCOMES.contains(outcome) || reason == null
                        || reason.isBlank() || reason.length() > 500 || reason.codePoints().anyMatch(Character::isISOControl)
                        || observedVersion == null || !observedVersion.matches("[0-9]{1,17}")
                        || config("agentKey").isEmpty()) {
                    res.sendError(400);
                    return;
                }
                String original = config("agentKey") + "|assign|" + version + "|" + candidate;
                status = AssignmentGate.resolveUnknown(lock, receipts, receiptKey, original, user.getKey(), outcome,
                        reason, () -> reviewMatches(user, key, candidate, observedVersion, outcome));
            } else {
                String binding = user.getKey() + "|" + action + "|" + version + "|" + candidate;
                if (!manual) binding += "|" + label + "|" + AssignmentGate.sha256(String.join(",", proofs));
                status = AssignmentGate.run(lock, receipts, receiptKey, binding,
                        () -> assign(user, key, version, candidate, manual, evidence, label));
            }
        }
        res.setHeader("Cache-Control", "no-store");
        res.setContentType("application/json;charset=UTF-8");
        res.getWriter().write("{\"status\":\"" + status + "\"}");
    }

    private static boolean authorized(HttpServletRequest req, ApplicationUser user, boolean manual, boolean resolving) {
        boolean agent = user.getKey().equals(config("agentKey"));
        if (manual) return !agent && csrf().validateToken(req, req.getParameter("atl_token"));
        String authorization = req.getHeader("Authorization");
        if (!"1".equals(req.getHeader("X-Routing-Request")) || authorization == null
                || !authorization.regionMatches(true, 0, "Bearer ", 0, 7) || authorization.length() <= 7) return false;
        if (resolving) return queueOwner(user);
        return agent;
    }

    private static boolean reviewMatches(ApplicationUser reviewer, String key, String candidate,
                                         String observedVersion, String outcome) {
        Issue issue = visible(key, reviewer);
        if (issue == null || !queueOwner(reviewer)
                || !Long.toString(issue.getUpdated().getTime()).equals(observedVersion)) return false;
        ApplicationUser assignee = issue.getAssignee();
        String current = assignee == null ? null : assignee.getKey();
        if ("assigned".equals(outcome)) return candidate.equals(current);
        if ("not_applied".equals(outcome)) return current == null;
        return !candidate.equals(current);
    }

    static List<AssignmentGate.Evidence> parseEvidence(String[] proofs, String target) {
        if (proofs == null || proofs.length == 0 || proofs.length > 64) {
            throw new IllegalArgumentException("Expected 1 to 64 sources");
        }
        List<AssignmentGate.Evidence> evidence = new ArrayList<>();
        var seen = new HashSet<String>();
        seen.add(target);
        for (String proof : proofs) {
            var source = new AssignmentGate.Evidence(proof);
            if (!seen.add(source.key)) throw new IllegalArgumentException("Repeated issue in evidence");
            evidence.add(source);
        }
        return evidence;
    }

    private static boolean sourceMatches(AssignmentGate.Evidence proof, ApplicationUser user, CustomField field,
                                         String candidate, String label, Instant targetCreated) {
        Issue source = visible(proof.key, user);
        return source != null && config("completedStatus").equals(source.getStatusId())
                && field.getRelevantConfig(source) != null
                && !ComponentAccessor.getFieldLayoutManager().getFieldLayout(source).isFieldHidden(field.getId())
                && proof.matches(source.getId(), source.getUpdated().getTime(), source.getCustomFieldValue(field),
                                 candidate, label, targetCreated);
    }

    private static boolean evidenceMatches(List<AssignmentGate.Evidence> evidence, ApplicationUser actor,
                                           ApplicationUser executor, Issue issue, String candidate, String label) {
        ApplicationUser reader = ComponentAccessor.getUserManager().getUserByKey(config("readerKey"));
        CustomField field = ComponentAccessor.getCustomFieldManager().getCustomFieldObject(config("completionField"));
        if (reader == null || !reader.isActive() || reader.equals(actor) || reader.equals(executor) || field == null) {
            return false;
        }
        if (visible(issue.getKey(), reader) == null) return false;
        Instant targetCreated = issue.getCreated().toInstant();
        return evidence.stream().allMatch(source -> sourceMatches(source, actor, field, candidate, label, targetCreated)
                && sourceMatches(source, reader, field, candidate, label, targetCreated));
    }

    private static String assign(ApplicationUser actor, String key, String version, String candidate, boolean manual,
                                 List<AssignmentGate.Evidence> evidence, String label) {
        Issue issue = visible(key, actor);
        if (issue == null || !member(actor, config("operatorGroup"))) return "denied";
        if (!config("openStatus").equals(issue.getStatusId()) || (!manual && issue.getAssignee() != null)
                || !Long.toString(issue.getUpdated().getTime()).equals(version)) return "conflict";
        ApplicationUser worker = ComponentAccessor.getUserManager().getUserByKey(candidate);
        ApplicationUser executor = ComponentAccessor.getUserManager().getUserByKey(config("executorKey"));
        if (!member(worker, config("candidateGroup")) || executor == null || !executor.isActive()
                || executor.equals(actor)) return "denied";
        var permissions = ComponentAccessor.getPermissionManager();
        if (!permissions.hasPermission(ProjectPermissions.BROWSE_PROJECTS, issue, worker)
                || !permissions.hasPermission(ProjectPermissions.ASSIGN_ISSUES, issue, executor)) return "denied";
        IssueService service = ComponentAccessor.getIssueService();
        IssueService.AssignValidationResult validation = service.validateAssign(executor, issue.getId(), worker.getName());
        if (!validation.isValid()) return "denied";
        if (!manual && !evidenceMatches(evidence, actor, executor, issue, worker.getKey(), label)) return "denied";
        return AssignmentGate.writeIfEnabled(manual, () -> "true".equals(config("autoEnabled")),
                () -> service.assign(executor, validation).isValid() ? "assigned" : "denied");
    }
}
