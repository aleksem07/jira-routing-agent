package routing;

import com.atlassian.beehive.ClusterLockService;
import com.atlassian.jira.bc.issue.IssueService;
import com.atlassian.jira.component.ComponentAccessor;
import com.atlassian.jira.issue.Issue;
import com.atlassian.jira.permission.ProjectPermissions;
import com.atlassian.jira.security.xsrf.XsrfTokenGenerator;
import com.atlassian.jira.user.ApplicationUser;
import com.atlassian.sal.api.pluginsettings.PluginSettings;
import com.atlassian.sal.api.pluginsettings.PluginSettingsFactory;

import javax.servlet.http.HttpServlet;
import javax.servlet.http.HttpServletRequest;
import javax.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.util.UUID;
import java.util.concurrent.locks.Lock;

public final class AssignmentServlet extends HttpServlet {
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
        ApplicationUser user = actor();
        String key = req.getParameter("issue");
        Issue issue = visible(key, user);
        String action = req.getParameter("action");
        boolean manual = "manual".equals(action);
        if (issue == null || !member(user, config("operatorGroup"))
                || (manual ? user.getKey().equals(config("agentKey")) || !csrf().validateToken(req, req.getParameter("atl_token"))
                           : !user.getKey().equals(config("agentKey")) || !"1".equals(req.getHeader("X-Routing-Request")))) {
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
            if ((!manual && !"assign".equals(action)) || candidate == null
                    || !candidate.matches("[A-Za-z0-9._@-]{1,128}") || version == null
                    || !version.matches("[0-9]{1,17}")) {
                res.sendError(400);
                return;
            }
            Lock lock = ComponentAccessor.getComponent(ClusterLockService.class)
                    .getLockForName("local.routing.assignment." + issue.getId());
            AssignmentGate.Receipts receipts = new AssignmentGate.Receipts() {
                public String get(String id) { return (String) store.get(id); }
                public void put(String id, String value) { store.put(id, value); }
            };
            String binding = user.getKey() + "|" + action + "|" + version + "|" + candidate;
            status = AssignmentGate.run(lock, receipts, receiptKey, binding,
                    () -> assign(user, key, version, candidate, manual));
        }
        res.setHeader("Cache-Control", "no-store");
        res.setContentType("application/json;charset=UTF-8");
        res.getWriter().write("{\"status\":\"" + status + "\"}");
    }

    private static String assign(ApplicationUser actor, String key, String version, String candidate, boolean manual) {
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
        return service.assign(executor, validation).isValid() ? "assigned" : "denied";
    }
}
