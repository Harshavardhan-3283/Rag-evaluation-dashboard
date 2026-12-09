import json
from pathlib import Path

# Curated golden benchmark dataset covering factual, multi-hop, and negative (unanswerable) questions
# Includes human ground truth labels for LLM-as-a-judge calibration

GOLDEN_QUESTIONS = [
    # 1. Platform Architecture & SLA (Factual & Numerical)
    {
        "id": "q01",
        "question": "What is the uptime SLA guarantee for Enterprise tier customers?",
        "ground_truth": "The platform guarantees an uptime SLA of 99.95% for Enterprise tier customers.",
        "expected_section": "1. Platform Architecture & Availability",
        "question_type": "factual"
    },
    {
        "id": "q02",
        "question": "What billing credit do Enterprise customers receive if monthly uptime drops below 99.0%?",
        "ground_truth": "Enterprise customers receive a 30% billing credit if monthly uptime drops below 99.0%.",
        "expected_section": "1. Platform Architecture & Availability",
        "question_type": "factual"
    },
    {
        "id": "q03",
        "question": "When are regular platform maintenance windows scheduled?",
        "ground_truth": "Maintenance windows are scheduled exclusively on the second Sunday of each month between 02:00 UTC and 04:00 UTC.",
        "expected_section": "1. Platform Architecture & Availability",
        "question_type": "factual"
    },
    {
        "id": "q04",
        "question": "Which cloud regions host CloudScale AI?",
        "ground_truth": "CloudScale AI is hosted in us-east-1 (N. Virginia), eu-central-1 (Frankfurt), and ap-southeast-1 (Singapore).",
        "expected_section": "1. Platform Architecture & Availability",
        "question_type": "factual"
    },
    {
        "id": "q05",
        "question": "What credit is given if Enterprise uptime is between 99.0% and 99.95%?",
        "ground_truth": "Enterprise customers are eligible for a 15% billing credit if availability drops below 99.95%.",
        "expected_section": "1. Platform Architecture & Availability",
        "question_type": "factual"
    },

    # 2. Rate Limits & Quotas
    {
        "id": "q06",
        "question": "What are the API rate limits and daily caps for the Starter tier?",
        "ground_truth": "Starter Tier has a rate limit of 60 requests per minute (RPM) and a maximum of 10,000 requests per day.",
        "expected_section": "2. API Rate Limits & Quotas",
        "question_type": "factual"
    },
    {
        "id": "q07",
        "question": "What HTTP error code and header are returned when a rate limit is exceeded?",
        "ground_truth": "Exceeding the rate limit returns an HTTP 429 (Too Many Requests) with a Retry-After header indicating the wait duration in seconds.",
        "expected_section": "2. API Rate Limits & Quotas",
        "question_type": "factual"
    },
    {
        "id": "q08",
        "question": "Can Enterprise customers burst above 1,200 RPM?",
        "ground_truth": "Yes, custom bursting up to 2,500 RPM can be requested via dedicated account managers.",
        "expected_section": "2. API Rate Limits & Quotas",
        "question_type": "factual"
    },
    {
        "id": "q09",
        "question": "What is the daily request quota for the Professional tier?",
        "ground_truth": "The Professional Tier allows a maximum of 100,000 requests per day at 300 RPM.",
        "expected_section": "2. API Rate Limits & Quotas",
        "question_type": "factual"
    },

    # 3. Security, Encryption & Privacy
    {
        "id": "q10",
        "question": "What encryption standard and key management are used for data at rest?",
        "ground_truth": "All customer data at rest is encrypted using AES-256 with AWS KMS managed keys.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "factual"
    },
    {
        "id": "q11",
        "question": "Can customers bring their own encryption keys (BYOK)?",
        "ground_truth": "Yes, Enterprise tier customers can opt for BYOK using AWS KMS or HashiCorp Vault.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "factual"
    },
    {
        "id": "q12",
        "question": "What TLS versions are accepted for data in transit?",
        "ground_truth": "Data in transit is encrypted using TLS 1.3; TLS 1.1 and earlier are rejected at the edge proxies.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "factual"
    },
    {
        "id": "q13",
        "question": "How long are audit logs retained for Enterprise vs Professional accounts?",
        "ground_truth": "Audit logs are retained for 365 days for Enterprise accounts and 90 days for Professional accounts.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "factual"
    },
    {
        "id": "q14",
        "question": "Does CloudScale AI train foundation models on customer data?",
        "ground_truth": "No, user data is never used to train foundation models unless an explicit data-sharing agreement is executed in writing.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "factual"
    },

    # 4. Search & Retrieval Specs
    {
        "id": "q15",
        "question": "What search technologies are combined in the hybrid retrieval engine?",
        "ground_truth": "The hybrid search engine combines dense vector search (HNSW index, cosine distance metric) with sparse BM25 lexical search.",
        "expected_section": "4. Vector Database & Hybrid Retrieval Specifications",
        "question_type": "factual"
    },
    {
        "id": "q16",
        "question": "What is the default vector dimension for HuggingFace embeddings?",
        "ground_truth": "The default vector dimension is 768 for open-source HuggingFace embeddings (and 1536 for OpenAI models).",
        "expected_section": "4. Vector Database & Hybrid Retrieval Specifications",
        "question_type": "factual"
    },
    {
        "id": "q17",
        "question": "What is the default RRF parameter k used in hybrid search?",
        "ground_truth": "The reciprocal rank fusion (RRF) parameter k defaults to 60.",
        "expected_section": "4. Vector Database & Hybrid Retrieval Specifications",
        "question_type": "factual"
    },
    {
        "id": "q18",
        "question": "What is the minimum cosine similarity threshold before re-ranking?",
        "ground_truth": "Results with a cosine similarity score below 0.65 are filtered out before re-ranking.",
        "expected_section": "4. Vector Database & Hybrid Retrieval Specifications",
        "question_type": "factual"
    },

    # 5. Pricing, Billing & Cancellation
    {
        "id": "q19",
        "question": "How much does the Starter subscription cost per month and how many credits are included?",
        "ground_truth": "The Starter plan costs $49/month and includes 50,000 compute credits.",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "factual"
    },
    {
        "id": "q20",
        "question": "What is the price per extra compute credit on the Professional tier?",
        "ground_truth": "Extra compute credits cost $0.0005 each on the Professional tier.",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "factual"
    },
    {
        "id": "q21",
        "question": "Do unused compute credits roll over to the next month?",
        "ground_truth": "No, unused compute credits expire at the end of each billing cycle and do not roll over.",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "factual"
    },
    {
        "id": "q22",
        "question": "What is the notice period required to cancel a subscription?",
        "ground_truth": "Subscriptions may be cancelled at any time with 30 days prior written notice.",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "factual"
    },
    {
        "id": "q23",
        "question": "What are the payment terms on invoices?",
        "ground_truth": "Invoices are issued on the 1st of each month with Net-30 payment terms.",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "factual"
    },

    # 6. Support & SLAs
    {
        "id": "q24",
        "question": "What is the initial response SLA for Severity 1 outages for Enterprise tier?",
        "ground_truth": "Enterprise tier offers a guaranteed 15-minute response SLA for Severity 1 outages.",
        "expected_section": "6. Incident Response & Support Tiers",
        "question_type": "factual"
    },
    {
        "id": "q25",
        "question": "What support channels and response time are provided for the Starter tier?",
        "ground_truth": "Starter Tier provides email-only support with an initial response SLA of 24 business hours.",
        "expected_section": "6. Incident Response & Support Tiers",
        "question_type": "factual"
    },
    {
        "id": "q26",
        "question": "What is the Severity 2 response time for Professional customers?",
        "ground_truth": "The response SLA for Severity 2 incidents on Professional Tier is 8 hours.",
        "expected_section": "6. Incident Response & Support Tiers",
        "question_type": "factual"
    },

    # 7. Multi-Hop / Comparative Queries (Requires synthesizing multiple sections)
    {
        "id": "q27",
        "question": "Compare the Starter and Professional tiers in terms of monthly cost, rate limit, and support channels.",
        "ground_truth": "Starter costs $49/mo with 60 RPM and email-only support (24hr SLA). Professional costs $299/mo with 300 RPM and email + in-app chat support (4hr Sev-1 SLA).",
        "expected_section": "Multi-hop (Sections 2, 5, 6)",
        "question_type": "multi_hop"
    },
    {
        "id": "q28",
        "question": "What are all the exclusive benefits of the Enterprise tier across uptime SLA, BYOK encryption, audit log retention, and support?",
        "ground_truth": "Enterprise benefits: 99.95% uptime SLA (with 15-30% credits), Bring Your Own Key (BYOK) encryption, 365-day audit log retention, and 24/7 support with 15-minute Sev-1 SLA and dedicated Slack channel.",
        "expected_section": "Multi-hop (Sections 1, 3, 6)",
        "question_type": "multi_hop"
    },
    {
        "id": "q29",
        "question": "If a Professional user consumes 600,000 compute credits in a month, what will their total charge be?",
        "ground_truth": "The total charge is $349 ($299 base subscription including 500k credits + 100k extra credits at $0.0005 each = $50 extra).",
        "expected_section": "5. Billing, Pricing & Cancellation Policy",
        "question_type": "multi_hop"
    },
    {
        "id": "q30",
        "question": "How do data security and audit policies differ between Professional and Enterprise plans?",
        "ground_truth": "Both have AES-256 and SOC 2/ISO 27001 compliance, but Enterprise allows BYOK (AWS KMS / Vault) and retains audit logs for 365 days versus 90 days for Professional.",
        "expected_section": "3. Data Privacy, Encryption & Security Standards",
        "question_type": "multi_hop"
    },

    # 8. Negative / Out-of-Domain Queries (Crucial to test hallucination resistance!)
    {
        "id": "q31",
        "question": "What is CloudScale AI's refund policy for hardware on-premise appliances?",
        "ground_truth": "The documentation does not mention any hardware on-premise appliances or refund policy; CloudScale AI is a cloud-hosted platform.",
        "expected_section": "None (Negative Test)",
        "question_type": "negative"
    },
    {
        "id": "q32",
        "question": "Does CloudScale AI support deployment on Microsoft Azure or Google Cloud Platform (GCP)?",
        "ground_truth": "The documentation only specifies hosting in AWS regions (us-east-1, eu-central-1, ap-southeast-1) and AWS KMS; Azure and GCP are not mentioned.",
        "expected_section": "None (Negative Test)",
        "question_type": "negative"
    },
    {
        "id": "q33",
        "question": "What discount is offered for non-profit organizations or students?",
        "ground_truth": "The documentation does not provide details on non-profit or student discounts.",
        "expected_section": "None (Negative Test)",
        "question_type": "negative"
    },
    {
        "id": "q34",
        "question": "What is the token limit for the context window in CloudScale AI's chat API?",
        "ground_truth": "The documentation specifies vector dimensions and rate limits, but does not state the token context window limit.",
        "expected_section": "None (Negative Test)",
        "question_type": "negative"
    },
    {
        "id": "q35",
        "question": "How do I configure GraphQL endpoints in CloudScale AI?",
        "ground_truth": "The documentation discusses HTTP 429 rate limiting and hybrid search, but contains no information regarding GraphQL endpoints.",
        "expected_section": "None (Negative Test)",
        "question_type": "negative"
    }
]

def generate():
    output_path = Path("data/golden_dataset.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(GOLDEN_QUESTIONS, f, indent=2)
    print(f"Generated {len(GOLDEN_QUESTIONS)} golden benchmark questions at {output_path}")

if __name__ == "__main__":
    generate()
