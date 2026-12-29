"""Fictional support-docs corpus and labelled golden set.

"NimbusDesk" is an invented SaaS product. Every document and question here
is fictional, written for this repo — no employer or client data.
"""
from __future__ import annotations

from .chunking import Document

DOCUMENTS: list[Document] = [
    Document(
        "billing-refunds",
        "Refunds and billing",
        "NimbusDesk refunds are issued to the original payment method within "
        "5 to 10 business days after approval. Annual plans can be refunded "
        "in full within the first 30 days of purchase. After 30 days, annual "
        "plans receive a prorated credit toward future invoices instead of a "
        "cash refund. Monthly plans are not refundable, but cancelling stops "
        "the next renewal charge. To request a refund, a workspace admin "
        "opens Settings, then Billing, then Request refund, and selects the "
        "invoice. Refund requests are reviewed within two business days.",
    ),
    Document(
        "sso-saml",
        "Single sign-on with SAML",
        "NimbusDesk supports SAML 2.0 single sign-on on the Enterprise plan. "
        "Admins configure SSO under Settings, then Security, then SAML, by "
        "uploading the identity provider metadata XML or entering the entity "
        "ID and ACS URL manually. Okta, Azure AD and Google Workspace are "
        "tested identity providers. When SSO is enforced, password login is "
        "disabled for all members except workspace owners, who keep a "
        "break-glass password login. SCIM provisioning is available on "
        "Enterprise and syncs users and groups every 40 minutes.",
    ),
    Document(
        "data-export",
        "Exporting workspace data",
        "Workspace owners can export all workspace data from Settings, then "
        "Data, then Export. The export is a ZIP archive containing tickets "
        "as CSV, attachments in their original format, and a JSON manifest. "
        "Exports are prepared asynchronously and a download link is emailed "
        "to the owner when ready, usually within one hour for workspaces "
        "under 10 GB. Download links expire after 72 hours. Only one export "
        "can run per workspace at a time, and exports are rate limited to "
        "three per day.",
    ),
    Document(
        "api-rate-limits",
        "API rate limits",
        "The NimbusDesk REST API allows 600 requests per minute per API token "
        "on the Growth plan and 3000 requests per minute on Enterprise. "
        "Responses include X-RateLimit-Remaining and X-RateLimit-Reset "
        "headers. Exceeding the limit returns HTTP 429 with a Retry-After "
        "header in seconds. Bulk endpoints count as ten requests each. "
        "Webhooks are not rate limited, but failed webhook deliveries are "
        "retried with exponential backoff for up to 24 hours.",
    ),
    Document(
        "password-reset",
        "Resetting your password",
        "To reset a forgotten password, choose Forgot password on the login "
        "page and enter the account email. A reset link is emailed and "
        "expires after 60 minutes. Reset links can be used once; requesting "
        "a new link invalidates earlier links. If the email does not arrive "
        "within ten minutes, check spam filters for mail from "
        "no-reply@nimbusdesk.example. Admins cannot set passwords for other "
        "users, but they can send a password reset email from the member "
        "directory. Accounts using SSO must reset passwords at their "
        "identity provider.",
    ),
    Document(
        "ticket-automation",
        "Ticket automation rules",
        "Automation rules run when a ticket is created or updated. A rule has "
        "conditions on fields such as priority, tags and requester domain, "
        "and actions such as assign to a group, set priority, add a tag or "
        "send a notification. Rules run in the order listed, and a rule can "
        "stop later rules from running. Time-based automations run hourly "
        "and can escalate tickets that breach first-response targets. "
        "Automation changes are recorded in the ticket audit log with the "
        "rule name.",
    ),
    Document(
        "data-retention",
        "Data retention and deletion",
        "Deleted tickets are kept in a recycle bin for 30 days and can be "
        "restored by admins during that window. After 30 days, deleted "
        "tickets and their attachments are permanently erased. When a "
        "workspace is cancelled, its data is retained for 90 days to allow "
        "export, then permanently deleted. Audit logs are retained for two "
        "years on Enterprise and one year on Growth. Customers can request "
        "expedited deletion by contacting support, and erasure is completed "
        "within 14 days of identity verification.",
    ),
    Document(
        "mobile-app",
        "Mobile app and offline mode",
        "The NimbusDesk mobile app is available for iOS and Android. Agents "
        "can reply to tickets, use macros and receive push notifications for "
        "assignments and mentions. Offline mode caches the 200 most recent "
        "tickets assigned to the agent; replies composed offline are queued "
        "and sent when connectivity returns. Attachments larger than 25 MB "
        "cannot be uploaded from the mobile app. The app requires iOS 16 or "
        "Android 12 or later.",
    ),
    Document(
        "custom-fields",
        "Custom ticket fields",
        "Admins can add custom fields to tickets from Settings, then "
        "Tickets, then Fields. Supported field types are text, number, "
        "dropdown, checkbox, date and multi-select. A workspace can have up "
        "to 100 custom fields, and fields can be marked required for agents "
        "or visible to requesters on the help centre form. Custom fields are "
        "available in automation conditions, views and reporting. Deleting a "
        "field hides it immediately but historical values remain in exports.",
    ),
    Document(
        "uptime-sla",
        "Uptime SLA and status",
        "NimbusDesk commits to 99.9 percent monthly uptime on Growth and "
        "99.95 percent on Enterprise, measured excluding scheduled "
        "maintenance announced at least 72 hours ahead. If uptime falls "
        "below the commitment, customers receive service credits of 10 "
        "percent of the monthly fee for each additional 0.1 percent of "
        "downtime, capped at 50 percent. Live status and incident history "
        "are published on the public status page, and Enterprise customers "
        "receive a named incident contact.",
    ),
]


# Golden set: (question, relevant doc ids, should_abstain)
GOLDEN: list[tuple[str, tuple[str, ...], bool]] = [
    ("How long does a refund take to reach my payment method?", ("billing-refunds",), False),
    ("Can I get a full refund on an annual plan after 45 days?", ("billing-refunds",), False),
    ("Which identity providers are tested for SAML SSO?", ("sso-saml",), False),
    ("How often does SCIM sync users and groups?", ("sso-saml",), False),
    ("How do I export all workspace data and how long is the link valid?", ("data-export",), False),
    ("What is the API rate limit on the Growth plan?", ("api-rate-limits",), False),
    ("What happens when I exceed the API rate limit?", ("api-rate-limits",), False),
    ("How long is a password reset link valid?", ("password-reset",), False),
    ("Can an admin set a password for another user?", ("password-reset",), False),
    ("How long are deleted tickets kept before permanent erasure?", ("data-retention",), False),
    ("What uptime does the Enterprise SLA commit to?", ("uptime-sla",), False),
    ("How many custom fields can a workspace have?", ("custom-fields",), False),
    ("Does the mobile app work offline?", ("mobile-app",), False),
    ("What is the capital of France?", (), True),
    ("How do I configure Kubernetes ingress for my cluster?", (), True),
    ("What is the best recipe for sourdough bread?", (), True),
]
