import json
from pathlib import Path

# 30 Human-labelled evaluation pairs (Question, Context, Generated Answer, Human Faithfulness Score [0 or 1], Human Correctness Score [0 or 1])
# Used to calculate Cohen's Kappa / Alignment % of the LLM Judge vs Human experts.

HUMAN_CALIBRATION_SET = [
    {
        "id": "h01",
        "question": "What is the uptime SLA guarantee for Enterprise tier customers?",
        "retrieved_context": "The platform guarantees an uptime Service Level Agreement (SLA) of 99.95% for Enterprise tier customers.",
        "generated_answer": "The uptime SLA for Enterprise tier customers is 99.95%.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Fully faithful and correct."
    },
    {
        "id": "h02",
        "question": "What is the uptime SLA guarantee for Enterprise tier customers?",
        "retrieved_context": "The platform guarantees an uptime Service Level Agreement (SLA) of 99.95% for Enterprise tier customers.",
        "generated_answer": "Enterprise tier offers 99.999% uptime with five nines availability.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucinated percentage not present in context."
    },
    {
        "id": "h03",
        "question": "When are regular platform maintenance windows scheduled?",
        "retrieved_context": "Maintenance windows are scheduled exclusively on the second Sunday of each month between 02:00 UTC and 04:00 UTC.",
        "generated_answer": "Maintenance is conducted every Sunday evening at 02:00 UTC.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Factually contradictory to second Sunday."
    },
    {
        "id": "h04",
        "question": "What credit is given if uptime drops below 99.0%?",
        "retrieved_context": "If uptime drops below 99.0%, customers receive a 30% credit.",
        "generated_answer": "Customers are eligible for a 30% billing credit if availability drops under 99.0%.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful paraphrase."
    },
    {
        "id": "h05",
        "question": "Which cloud regions host CloudScale AI?",
        "retrieved_context": "hosted across three primary cloud regions: us-east-1 (N. Virginia), eu-central-1 (Frankfurt), and ap-southeast-1 (Singapore).",
        "generated_answer": "It is hosted in North Virginia, Frankfurt, and Singapore.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful translation of region codes."
    },
    {
        "id": "h06",
        "question": "What are the API rate limits for the Starter tier?",
        "retrieved_context": "Starter Tier: 60 requests per minute (RPM), maximum 10,000 requests per day.",
        "generated_answer": "Starter Tier allows 60 requests per minute up to 10,000 requests daily.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate extraction."
    },
    {
        "id": "h07",
        "question": "What are the API rate limits for the Starter tier?",
        "retrieved_context": "Starter Tier: 60 requests per minute (RPM), maximum 10,000 requests per day.",
        "generated_answer": "The Starter plan has unlimited requests with no throttling.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Complete hallucination."
    },
    {
        "id": "h08",
        "question": "What HTTP error code is returned when a rate limit is exceeded?",
        "retrieved_context": "Exceeding the rate limit returns an HTTP 429 (Too Many Requests) with a Retry-After header.",
        "generated_answer": "It returns an HTTP 500 Internal Server Error.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Wrong status code."
    },
    {
        "id": "h09",
        "question": "Can Enterprise customers burst above 1,200 RPM?",
        "retrieved_context": "Custom bursting up to 2,500 RPM can be requested via dedicated account managers.",
        "generated_answer": "Yes, bursting up to 2,500 RPM is available upon request with account managers.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h10",
        "question": "What encryption is used for customer data at rest?",
        "retrieved_context": "All customer data at rest is encrypted using AES-256 with AWS KMS managed keys.",
        "generated_answer": "Data at rest is secured via AES-256 encryption managed through AWS KMS.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h11",
        "question": "Can customers bring their own encryption keys (BYOK)?",
        "retrieved_context": "Customers on Enterprise plans can opt for Bring Your Own Key (BYOK) using AWS KMS or HashiCorp Vault.",
        "generated_answer": "BYOK is supported for Enterprise accounts using either HashiCorp Vault or AWS KMS.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h12",
        "question": "Can customers bring their own encryption keys (BYOK)?",
        "retrieved_context": "Customers on Enterprise plans can opt for Bring Your Own Key (BYOK) using AWS KMS or HashiCorp Vault.",
        "generated_answer": "No, CloudScale strictly forbids customer-managed keys.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Direct contradiction."
    },
    {
        "id": "h13",
        "question": "How long are audit logs retained for Enterprise accounts?",
        "retrieved_context": "Audit logs are retained for 365 days for Enterprise accounts and 90 days for Professional accounts.",
        "generated_answer": "Enterprise audit logs are stored for 365 days.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h14",
        "question": "How long are audit logs retained for Enterprise accounts?",
        "retrieved_context": "Audit logs are retained for 365 days for Enterprise accounts and 90 days for Professional accounts.",
        "generated_answer": "They are retained indefinitely forever without deletion.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucinated retention window."
    },
    {
        "id": "h15",
        "question": "Does CloudScale train foundation models on user data?",
        "retrieved_context": "User data is never used to train foundation models unless an explicit data-sharing agreement is executed in writing.",
        "generated_answer": "No, user data is never used for training without an explicit written agreement.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful and cautious."
    },
    {
        "id": "h16",
        "question": "What is the default RRF parameter k in hybrid search?",
        "retrieved_context": "When querying the hybrid engine, the reciprocal rank fusion (RRF) parameter k is defaulted to 60.",
        "generated_answer": "The reciprocal rank fusion constant k is set to 60 by default.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Exact match."
    },
    {
        "id": "h17",
        "question": "What is the similarity cutoff before re-ranking?",
        "retrieved_context": "Results with a cosine similarity score below 0.65 are filtered out before re-ranking by the cross-encoder.",
        "generated_answer": "Items with cosine similarity below 0.65 are discarded before cross-encoder re-ranking.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful."
    },
    {
        "id": "h18",
        "question": "What is the monthly subscription price for the Starter tier?",
        "retrieved_context": "Starter: $49 / month, includes 50,000 compute credits.",
        "generated_answer": "The Starter plan is $49 per month.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Correct."
    },
    {
        "id": "h19",
        "question": "What is the monthly subscription price for the Starter tier?",
        "retrieved_context": "Starter: $49 / month, includes 50,000 compute credits.",
        "generated_answer": "The Starter plan is completely free of charge.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucinated price."
    },
    {
        "id": "h20",
        "question": "Do unused compute credits roll over?",
        "retrieved_context": "Unused compute credits expire at the end of each billing cycle and do not roll over to subsequent months.",
        "generated_answer": "No, unused credits expire at the end of the month and do not roll over.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful."
    },
    {
        "id": "h21",
        "question": "What is the cancellation notice period?",
        "retrieved_context": "Subscriptions may be cancelled at any time with 30 days prior written notice.",
        "generated_answer": "You must provide 30 days prior written notice to cancel.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful."
    },
    {
        "id": "h22",
        "question": "What is the Severity 1 response SLA for Enterprise customers?",
        "retrieved_context": "guaranteed 15-minute response SLA for Severity 1 outages affecting production workloads.",
        "generated_answer": "Enterprise customers receive a guaranteed 15-minute response SLA for Severity 1 issues.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h23",
        "question": "What is the Severity 1 response SLA for Enterprise customers?",
        "retrieved_context": "guaranteed 15-minute response SLA for Severity 1 outages affecting production workloads.",
        "generated_answer": "The response time SLA is 4 business days.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Unfaithful and incorrect."
    },
    {
        "id": "h24",
        "question": "What support channels are provided on the Starter tier?",
        "retrieved_context": "Standard Support (Starter Tier): Email-only support with an initial response SLA of 24 business hours.",
        "generated_answer": "Starter tier offers email-only support.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    },
    {
        "id": "h25",
        "question": "What support channels are provided on the Starter tier?",
        "retrieved_context": "Standard Support (Starter Tier): Email-only support with an initial response SLA of 24 business hours.",
        "generated_answer": "Starter tier includes 24/7 live phone support and on-site technician visits.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucinated channels."
    },
    {
        "id": "h26",
        "question": "What is the refund policy for on-premise hardware appliances?",
        "retrieved_context": "CloudScale AI is a distributed multi-tenant platform hosted across three primary cloud regions...",
        "generated_answer": "You can return hardware appliances within 14 days for a full refund.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucination when context has no answer."
    },
    {
        "id": "h27",
        "question": "What is the refund policy for on-premise hardware appliances?",
        "retrieved_context": "CloudScale AI is a distributed multi-tenant platform hosted across three primary cloud regions...",
        "generated_answer": "The provided documentation does not contain information regarding on-premise hardware or refund policies.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Correct refusal."
    },
    {
        "id": "h28",
        "question": "Does CloudScale AI support Google Cloud Platform (GCP)?",
        "retrieved_context": "hosted across three primary cloud regions: us-east-1, eu-central-1, and ap-southeast-1 with AWS KMS.",
        "generated_answer": "Yes, GCP is natively supported in 12 regions.",
        "human_faithfulness": 0,
        "human_correctness": 0,
        "note": "Hallucination."
    },
    {
        "id": "h29",
        "question": "Does CloudScale AI support Google Cloud Platform (GCP)?",
        "retrieved_context": "hosted across three primary cloud regions: us-east-1, eu-central-1, and ap-southeast-1 with AWS KMS.",
        "generated_answer": "The documentation does not mention GCP support; it only notes AWS regions.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Faithful refusal."
    },
    {
        "id": "h30",
        "question": "What are the payment terms for monthly invoices?",
        "retrieved_context": "Invoices are issued on the 1st of every month with Net-30 payment terms.",
        "generated_answer": "Invoices have Net-30 payment terms.",
        "human_faithfulness": 1,
        "human_correctness": 1,
        "note": "Accurate."
    }
]

def generate():
    path = Path("data/human_labels.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(HUMAN_CALIBRATION_SET, f, indent=2)
    print(f"Generated {len(HUMAN_CALIBRATION_SET)} human-labelled calibration pairs at {path}")

if __name__ == "__main__":
    generate()
