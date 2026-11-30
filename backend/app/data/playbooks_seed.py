"""
Seed 75 SaaS retention playbooks with 384-dim embeddings into pgvector.
SEED=42 enforced. Uses sentence-transformers/all-MiniLM-L6-v2.
All resolution_outcome figures are invented examples, not real results.
"""
from __future__ import annotations

import os
import uuid
from typing import List

import numpy as np
from sqlalchemy import text
from tqdm import tqdm

from backend.app.config import get_settings
from backend.app.db.postgres import get_sync_session

SEED = 42


# ---------------------------------------------------------------------------
# 75 Playbooks (realistic SaaS retention content)
# ---------------------------------------------------------------------------
PLAYBOOKS: List[dict] = [
    # ---- Billing / Pricing (1-10) ----
    {"title": "Loyalty Discount — Annual Prepay", "target_tier": "All", "max_discount_pct": 15.0, "category": "billing",
     "content": "Offer 10-15% discount for switching to annual prepay. Emphasize budget predictability and locked-in pricing.",
     "resolution_outcome": "Recovered 68% of at-risk accounts in Q3 with avg 12% discount."},
    {"title": "Usage-Based Right-Size", "target_tier": "Growth", "max_discount_pct": 10.0, "category": "billing",
     "content": "Analyze seat utilization; propose right-sizing to a lower tier with option to scale back up. Preserves relationship.",
     "resolution_outcome": "Reduced churn by 22% when offered downgrade-with-upgrade-path."},
    {"title": "Executive Escalation — Enterprise Billing", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "billing",
     "content": "Route to VP of Revenue for custom pricing review. Prepare ROI dossier with usage + business impact.",
     "resolution_outcome": "Saved 3 Enterprise logos worth $1.2M ARR in Q4."},
    {"title": "Payment Retry Grace Period", "target_tier": "All", "max_discount_pct": 0.0, "category": "billing",
     "content": "Extend retry window to 14 days, waive late fees, send personalized dunning email from CSM.",
     "resolution_outcome": "Recovered 41% of failed payments within grace window."},
    {"title": "Competitive Price Match", "target_tier": "Growth", "max_discount_pct": 15.0, "category": "billing",
     "content": "Match verified competitor quote up to 15%. Require signed competitor invoice as proof.",
     "resolution_outcome": "Won back 14 accounts from CompetitorX in 60 days."},
    {"title": "Startup Credit Program", "target_tier": "Starter", "max_discount_pct": 15.0, "category": "billing",
     "content": "Offer $500 platform credit for VC-backed startups (<$5M raised). 6-month vesting.",
     "resolution_outcome": "Converted 31 Starter accounts to Growth within 9 months."},
    {"title": "Multi-Year Lock-In Incentive", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "billing",
     "content": "Offer 15% discount on 3-year commitment. Include dedicated success manager + quarterly exec reviews.",
     "resolution_outcome": "Secured $4.8M in multi-year ARR extensions."},
    {"title": "Invoice Dispute Fast-Track", "target_tier": "All", "max_discount_pct": 5.0, "category": "billing",
     "content": "Resolve billing disputes within 24h. Issue provisional credit while investigating.",
     "resolution_outcome": "Reduced billing-related churn tickets by 58%."},
    {"title": "Consolidation Discount", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "billing",
     "content": "For customers running multiple products, offer 15% bundle discount when consolidating to single contract.",
     "resolution_outcome": "Increased NRR by 8% across 22 Enterprise accounts."},
    {"title": "Non-Profit / Edu Pricing", "target_tier": "All", "max_discount_pct": 15.0, "category": "billing",
     "content": "Offer 15% discount for verified non-profits and accredited educational institutions.",
     "resolution_outcome": "Opened 18 new logos in edu segment with strong referral pipeline."},

    # ---- Onboarding / Activation (11-20) ----
    {"title": "White-Glove Onboarding", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Assign dedicated implementation engineer for 30 days. Weekly check-ins + migration playbook.",
     "resolution_outcome": "Reduced time-to-value from 45 to 14 days for Enterprise cohort."},
    {"title": "Competitor Migration Kit", "target_tier": "Growth", "max_discount_pct": 5.0, "category": "onboarding",
     "content": "Provide CSV import templates, data mapping guide, and 2 hours of free migration consulting.",
     "resolution_outcome": "Increased win-rate from CompetitorY by 34%."},
    {"title": "SSO / SAML Setup Assist", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Schedule 1:1 with security engineer to configure SAML/OIDC. Provide tested IdP configs.",
     "resolution_outcome": "Closed 9 Enterprise deals blocked on SSO in Q3."},
    {"title": "First-Value Accelerator", "target_tier": "Starter", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Trigger in-app guided workflow to first 'aha' metric within 48h of signup.",
     "resolution_outcome": "Increased 30-day activation from 41% to 67%."},
    {"title": "Custom Role Workshop", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Run 90-min workshop with customer admin to design RBAC model aligned to their org structure.",
     "resolution_outcome": "Reduced onboarding support tickets by 45%."},
    {"title": "Template Library Access", "target_tier": "Starter", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Unlock premium template library (50+ industry-specific configs) for first 60 days.",
     "resolution_outcome": "Increased feature adoption by 28%."},
    {"title": "Data Import Concierge", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "CSM personally runs first data import with customer on screen-share call.",
     "resolution_outcome": "Eliminated 'stuck at import' churn for 19 accounts."},
    {"title": "Executive Kickoff Call", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Schedule 30-min call between our VP Product and customer VP within first week.",
     "resolution_outcome": "Increased Enterprise NRR by 11%."},
    {"title": "30-60-90 Success Plan", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Co-create milestone-based success plan with measurable KPIs at 30/60/90 days.",
     "resolution_outcome": "Reduced 90-day churn by 19%."},
    {"title": "Integration Health Check", "target_tier": "All", "max_discount_pct": 0.0, "category": "onboarding",
     "content": "Automated weekly scan of customer integrations; alert CSM on broken webhooks or auth expirations.",
     "resolution_outcome": "Prevented 12 silent churn situations in Q4."},

    # ---- Feature Adoption (21-30) ----
    {"title": "Underutilized Feature Nudge", "target_tier": "All", "max_discount_pct": 0.0, "category": "feature",
     "content": "Identify top-3 unused high-value features; send personalized 2-min Loom walkthrough.",
     "resolution_outcome": "Increased feature breadth by 1.4 features/account avg."},
    {"title": "Power-User Office Hours", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "feature",
     "content": "Weekly 30-min drop-in with product engineer for advanced use-cases.",
     "resolution_outcome": "Created 40+ power-user advocates generating 18 referrals."},
    {"title": "API Usage Booster", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "feature",
     "content": "Offer free API office hours + sample code in customer's stack (Python/Node/Go).",
     "resolution_outcome": "Increased API MAU by 3.1x in targeted cohort."},
    {"title": "Custom Dashboard Build", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "feature",
     "content": "Solutions engineer builds 3 custom dashboards aligned to customer's exec reporting needs.",
     "resolution_outcome": "Locked in 7 Enterprise renewals worth $2.1M."},
    {"title": "Beta Feature Access", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "feature",
     "content": "Invite to private beta of upcoming features with direct Slack channel to PM.",
     "resolution_outcome": "Increased product stickiness score by 22%."},
    {"title": "Workflow Automation Templates", "target_tier": "Starter", "max_discount_pct": 0.0, "category": "feature",
     "content": "Provide 10 one-click workflow automation templates relevant to customer's industry.",
     "resolution_outcome": "Increased weekly active usage by 34%."},
    {"title": "Advanced Analytics Unlock", "target_tier": "Growth", "max_discount_pct": 5.0, "category": "feature",
     "content": "Offer 60-day free trial of Advanced Analytics tier to Growth accounts showing usage plateau.",
     "resolution_outcome": "Converted 26% of trial users to paid upgrade."},
    {"title": "Mobile App Enablement", "target_tier": "All", "max_discount_pct": 0.0, "category": "feature",
     "content": "Send personalized mobile app setup guide + push-notification config for key alerts.",
     "resolution_outcome": "Increased mobile DAU by 48%."},
    {"title": "Custom Report Builder", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "feature",
     "content": "Co-build 5 custom reports with customer analytics team; train their analysts.",
     "resolution_outcome": "Deepened integration in 11 Enterprise accounts."},
    {"title": "AI Copilot Onboarding", "target_tier": "All", "max_discount_pct": 0.0, "category": "feature",
     "content": "Schedule 20-min walkthrough of AI copilot features with focus on customer's top use-case.",
     "resolution_outcome": "Increased AI feature adoption from 12% to 41%."},

    # ---- Support / Experience (31-40) ----
    {"title": "Sev-1 War Room", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "support",
     "content": "Immediately spin up Slack war room with eng + CSM + exec sponsor. 15-min updates until resolved.",
     "resolution_outcome": "Reduced Sev-1 MTTR from 4.2h to 1.1h."},
    {"title": "Proactive Outage Credit", "target_tier": "All", "max_discount_pct": 10.0, "category": "support",
     "content": "Auto-issue service credit (5-10%) for any outage >30min affecting customer. No ticket required.",
     "resolution_outcome": "Preserved 94% of accounts through Q3 regional outage."},
    {"title": "Dedicated Slack Channel", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "support",
     "content": "Create private Slack Connect channel with named CSM, eng lead, and support lead.",
     "resolution_outcome": "Increased CSAT from 7.2 to 9.1 for Enterprise tier."},
    {"title": "Priority Queue Bypass", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "support",
     "content": "Route all Enterprise tickets to P0 queue regardless of stated priority.",
     "resolution_outcome": "Reduced Enterprise first-response time by 71%."},
    {"title": "Post-Incident Review", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "support",
     "content": "Schedule 30-min post-incident review call within 48h of any Sev-2+ incident.",
     "resolution_outcome": "Reduced post-incident churn by 38%."},
    {"title": "CSM-Led Ticket Triage", "target_tier": "All", "max_discount_pct": 0.0, "category": "support",
     "content": "CSM personally triages any ticket open >48h for their accounts.",
     "resolution_outcome": "Reduced aged-ticket backlog by 62%."},
    {"title": "Multilingual Support", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "support",
     "content": "Route to native-language support agent for EMEA/APAC Enterprise accounts.",
     "resolution_outcome": "Increased EMEA NRR by 9%."},
    {"title": "Bug Bounty Credit", "target_tier": "All", "max_discount_pct": 15.0, "category": "support",
     "content": "Offer $100-$500 account credit for verified bug reports with repro steps.",
     "resolution_outcome": "Surface 34 previously-unknown bugs; built customer goodwill."},
    {"title": "Weekend Support Add-On", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "support",
     "content": "Offer weekend/holiday support coverage as paid add-on for 24/7 operations.",
     "resolution_outcome": "Attached to 18 Enterprise contracts, +$340k ARR."},
    {"title": "Ticket Escalation Fast-Path", "target_tier": "All", "max_discount_pct": 0.0, "category": "support",
     "content": "One-click escalation button in support portal routes directly to eng on-call.",
     "resolution_outcome": "Reduced escalation time from 6h to 22min."},

    # ---- Competitive Defense (41-50) ----
    {"title": "Competitor Feature Gap Bridge", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Build 30-day custom integration or workflow to bridge the missing feature. Free of charge.",
     "resolution_outcome": "Blocked 8 competitive eval situations in Q3."},
    {"title": "Switching Cost Analysis", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Prepare detailed TCO analysis showing 18-month switching cost vs staying. Present to CFO.",
     "resolution_outcome": "Retained 4 Enterprise accounts in active CompetitorX eval."},
    {"title": "Executive Reference Network", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Connect customer exec with peer exec at similar company using our platform successfully.",
     "resolution_outcome": "Closed 6 competitive situations via peer validation."},
    {"title": "Roadmap Preview Session", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "competitive",
     "content": "VP Product presents 6-month roadmap directly addressing competitive feature gaps.",
     "resolution_outcome": "Increased confidence score by 31% in at-risk cohort."},
    {"title": "Contract Extension Lock-In", "target_tier": "All", "max_discount_pct": 15.0, "category": "competitive",
     "content": "Offer 10% discount on 18-month extension when customer is in competitive eval.",
     "resolution_outcome": "Extended 23 contracts pre-competitive-renewal."},
    {"title": "Data Portability Assurance", "target_tier": "All", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Provide written data-export guarantee + sample export to reduce lock-in fear.",
     "resolution_outcome": "Paradoxically reduced churn by 14% — trust signal."},
    {"title": "Joint Success Plan", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Co-author public-facing case study + joint press release to deepen partnership.",
     "resolution_outcome": "Retained 3 flagship Enterprise logos."},
    {"title": "Founder-Led Save Call", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "competitive",
     "content": "Founder/CEO personally calls at-risk Enterprise customer for 30-min relationship reset.",
     "resolution_outcome": "Saved 5 Enterprise logos worth $1.8M ARR."},
    {"title": "Custom SLA Upgrade", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Offer upgraded SLA (99.99% uptime, 15-min response) at current price point.",
     "resolution_outcome": "Won 11 competitive situations on reliability grounds."},
    {"title": "Ecosystem Integration Expansion", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "competitive",
     "content": "Fast-track 2 new integrations the customer needs from our ecosystem partners.",
     "resolution_outcome": "Increased platform stickiness by 2.3x."},

    # ---- Product / Strategic (51-60) ----
    {"title": "Customer Advisory Board Invite", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Invite to quarterly Customer Advisory Board with product leadership. Cover travel.",
     "resolution_outcome": "Built 12 deep strategic partnerships."},
    {"title": "Early Access to v2 Architecture", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Migrate to v2 architecture 6 months early with dedicated eng support.",
     "resolution_outcome": "Secured 8 Enterprise design-partner commitments."},
    {"title": "Co-Innovation Sprint", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "2-week dedicated eng sprint to build customer-requested feature. Free.",
     "resolution_outcome": "Delivered 7 flagship features now in core product."},
    {"title": "Annual Business Review", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Quarterly exec-level business review with ROI quantification + forward roadmap.",
     "resolution_outcome": "Increased Enterprise gross retention to 98%."},
    {"title": "Custom Training Program", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Build and deliver custom 3-session training program for customer's team.",
     "resolution_outcome": "Increased internal champion count by 2.4x."},
    {"title": "Strategic Pricing Review", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "strategic",
     "content": "Annual pricing review with option to re-bench against current market. VP approval required.",
     "resolution_outcome": "Pre-empted 6 price-driven churn situations."},
    {"title": "Dedicated Infra Tenant", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Migrate to dedicated infrastructure tenant for compliance/isolation requirements.",
     "resolution_outcome": "Closed 4 regulated-industry Enterprise deals."},
    {"title": "Product-Led Growth Pilot", "target_tier": "Starter", "max_discount_pct": 10.0, "category": "strategic",
     "content": "Offer 90-day free upgrade to Growth tier for high-potential Starter accounts showing viral usage.",
     "resolution_outcome": "Converted 41% of pilot accounts to paid Growth."},
    {"title": "Regional Data Residency", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Offer EU/APAC data residency option for regulated customers.",
     "resolution_outcome": "Unlocked 9 Enterprise deals in regulated verticals."},
    {"title": "Custom Contract Terms", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "strategic",
     "content": "Legal team fast-tracks custom DPA/MSA terms for Enterprise procurement cycles.",
     "resolution_outcome": "Reduced Enterprise sales cycle by 23 days."},

    # ---- Re-Engagement / Win-Back (61-70) ----
    {"title": "90-Day Dormant Wake-Up", "target_tier": "All", "max_discount_pct": 10.0, "category": "winback",
     "content": "Trigger personalized 'we miss you' email with 10% credit after 90 days of inactivity.",
     "resolution_outcome": "Reactivated 23% of dormant accounts."},
    {"title": "Churned Logo Win-Back", "target_tier": "Growth", "max_discount_pct": 15.0, "category": "winback",
     "content": "6-month post-churn outreach with 15% discount on first 3 months + migration assistance.",
     "resolution_outcome": "Won back 14% of churned Growth logos within 12 months."},
    {"title": "Usage Milestone Celebration", "target_tier": "All", "max_discount_pct": 5.0, "category": "winback",
     "content": "Auto-send celebratory email + small credit when customer hits usage milestones.",
     "resolution_outcome": "Increased NPS by 14 points in targeted cohort."},
    {"title": "Inactive Seat Reclaim", "target_tier": "Growth", "max_discount_pct": 0.0, "category": "winback",
     "content": "Identify seats inactive >30 days; CSM reaches out to retrain or reclaim.",
     "resolution_outcome": "Recovered 31% of at-risk seats without discount."},
    {"title": "Anniversary Check-In", "target_tier": "All", "max_discount_pct": 5.0, "category": "winback",
     "content": "Personalized anniversary email from CSM on 1-year mark with small thank-you credit.",
     "resolution_outcome": "Increased 2-year retention by 17%."},
    {"title": "Post-Downgrade Nurture", "target_tier": "Starter", "max_discount_pct": 0.0, "category": "winback",
     "content": "Quarterly check-in with recently-downgraded accounts; offer upgrade path when usage rebounds.",
     "resolution_outcome": "Re-upgraded 28% within 6 months."},
    {"title": "Feedback-Loop Close", "target_tier": "All", "max_discount_pct": 0.0, "category": "winback",
     "content": "Email customer when their feature request ships. Include personal note from PM.",
     "resolution_outcome": "Increased feature-requestor retention by 22%."},
    {"title": "Seasonal Re-Engagement", "target_tier": "All", "max_discount_pct": 10.0, "category": "winback",
     "content": "Q4 holiday-themed re-engagement campaign with 10% credit for lapsed users.",
     "resolution_outcome": "Reactivated 19% of Q3-dormant accounts."},
    {"title": "Alumni Network Invite", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "winback",
     "content": "Invite churned Enterprise contacts to alumni Slack community + product updates.",
     "resolution_outcome": "Won back 6 Enterprise logos within 18 months."},
    {"title": "Re-Onboarding Offer", "target_tier": "Growth", "max_discount_pct": 5.0, "category": "winback",
     "content": "Offer free re-onboarding session + 5% credit for accounts showing re-engagement signals.",
     "resolution_outcome": "Successfully re-onboarded 34% of targeted accounts."},

    # ---- Risk / Guardrail (71-75) ----
    {"title": "Payment Failure Intervention", "target_tier": "All", "max_discount_pct": 0.0, "category": "risk",
     "content": "Auto-escalate to CSM after 2 failed payment attempts. Offer alternative payment methods.",
     "resolution_outcome": "Reduced involuntary churn by 47%."},
    {"title": "Usage Cliff Detection", "target_tier": "All", "max_discount_pct": 0.0, "category": "risk",
     "content": "Alert CSM when usage drops >40% WoW. Trigger proactive outreach within 24h.",
     "resolution_outcome": "Caught 68% of churn situations 30+ days before cancellation."},
    {"title": "Contract Renewal Early-Warning", "target_tier": "All", "max_discount_pct": 0.0, "category": "risk",
     "content": "Flag accounts 120 days pre-renewal with health score <70 for proactive intervention.",
     "resolution_outcome": "Increased on-time renewal rate from 81% to 93%."},
    {"title": "Executive Sponsor Refresh", "target_tier": "Enterprise", "max_discount_pct": 0.0, "category": "risk",
     "content": "When champion leaves customer company, immediately identify + engage new sponsor.",
     "resolution_outcome": "Retained 8 accounts through champion turnover."},
    {"title": "Multi-Product At-Risk Bundle", "target_tier": "Enterprise", "max_discount_pct": 15.0, "category": "risk",
     "content": "When 1 of 3+ products is at risk, offer bundle discount to retain full stack.",
     "resolution_outcome": "Saved $1.4M in at-risk multi-product ARR."},
]

assert len(PLAYBOOKS) == 75, f"Expected 75 playbooks, got {len(PLAYBOOKS)}"


# ---------------------------------------------------------------------------
# Embedding + DB load
# ---------------------------------------------------------------------------
def _load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(get_settings().embedding_model)


def _embed_texts(model, texts: List[str]) -> np.ndarray:
    # deterministic batch encoding
    return model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)


def _format_vector(v: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


def seed_playbooks() -> None:
    os.environ.setdefault("SEED", str(SEED))
    print(f"[playbooks] SEED={SEED}, loading embedding model: {get_settings().embedding_model}")
    model = _load_embedding_model()

    titles = [p["title"] + ". " + p["content"] for p in PLAYBOOKS]
    print(f"[playbooks] Encoding {len(titles)} playbooks...")
    embeddings = _embed_texts(model, titles)
    assert embeddings.shape == (75, get_settings().embedding_dim)

    with get_sync_session() as sess:
        sess.execute(text("TRUNCATE retention_playbooks"))
        rows = []
        for i, p in enumerate(tqdm(PLAYBOOKS, desc="[playbooks] inserting")):
            pid = f"PB-{i+1:03d}"
            vec = _format_vector(embeddings[i])
            rows.append(
                (pid, p["title"], p["target_tier"], float(p["max_discount_pct"]),
                 p["category"], p["content"], f"[SYNTHETIC EXAMPLE] {p['resolution_outcome']}", vec)
            )
        columns = (
            "playbook_id", "title", "target_tier", "max_discount_pct",
            "category", "content", "resolution_outcome", "embedding",
        )
        sess.execute(
            text(
                "INSERT INTO retention_playbooks "
                "(playbook_id, title, target_tier, max_discount_pct, category, content, resolution_outcome, embedding) "
                "VALUES (:playbook_id, :title, :target_tier, :max_discount_pct, :category, :content, "
                ":resolution_outcome, CAST(:embedding AS vector))"
            ),
            [dict(zip(columns, r)) for r in rows],
        )
    print(f"[playbooks] Seeded {len(rows)} playbooks with {get_settings().embedding_dim}-dim embeddings.")


if __name__ == "__main__":
    seed_playbooks()
