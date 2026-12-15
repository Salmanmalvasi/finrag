"""Build and audit the 60-query SEC filing retrieval benchmark (benchmarks/eval_queries.json)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.config import settings

# 60 realistic financial analyst queries (4 per issuer x 15 S&P 500 companies).
# Relevance is verified directly against indexed SEC filing text via multi-concept
# evidence clauses (independent of both BM25 and Dense retrieval rankings).
QUERY_SPECS: list[dict[str, Any]] = [
    # --- AAPL ---
    {
        "id": "q01",
        "ticker": "AAPL",
        "category": "revenue_drivers",
        "query": "What drove Apple's Services net sales growth and gross margin performance?",
        "evidence_groups": [["services"], ["gross margin"], ["net sales", "increase", "higher"]],
    },
    {
        "id": "q02",
        "ticker": "AAPL",
        "category": "geography",
        "query": "How did Apple's Greater China net sales perform and what factors affected the region?",
        "evidence_groups": [["greater china"], ["net sales", "revenue"]],
    },
    {
        "id": "q03",
        "ticker": "AAPL",
        "category": "capital_allocation",
        "query": "How does Apple execute its share repurchase program and dividend capital return?",
        "evidence_groups": [["share repurchase", "repurchase"], ["dividend", "dividends"], ["billion", "authorized"]],
    },
    {
        "id": "q04",
        "ticker": "AAPL",
        "category": "supply_chain_risk",
        "query": "What supply chain concentration and tariff risks does Apple disclose for hardware manufacturing?",
        "evidence_groups": [["tariff", "tariffs"], ["supply", "manufacturing", "outsourcing"]],
    },
    # --- MSFT ---
    {
        "id": "q05",
        "ticker": "MSFT",
        "category": "segment_growth",
        "query": "What drove revenue growth in Microsoft's Intelligent Cloud segment and Azure?",
        "evidence_groups": [["intelligent cloud"], ["azure"], ["revenue", "growth", "increased"]],
    },
    {
        "id": "q06",
        "ticker": "MSFT",
        "category": "capex_ai",
        "query": "How is Microsoft scaling capital expenditures for cloud and AI data center infrastructure?",
        "evidence_groups": [["capital expenditures", "additions to property"], ["cloud"], ["ai", "data center", "infrastructure"]],
    },
    {
        "id": "q07",
        "ticker": "MSFT",
        "category": "acquisitions",
        "query": "How did the Activision Blizzard acquisition impact Microsoft's gaming and More Personal Computing segment?",
        "evidence_groups": [["activision"], ["gaming", "more personal computing", "xbox"]],
    },
    {
        "id": "q08",
        "ticker": "MSFT",
        "category": "cybersecurity_risk",
        "query": "What cybersecurity threats, nation-state cyberattacks, and security incident risks does Microsoft highlight?",
        "evidence_groups": [["cyberattacks", "cybersecurity"], ["nation-state", "unauthorized access", "security incidents", "vulnerabilities"]],
    },
    # --- NVDA ---
    {
        "id": "q09",
        "ticker": "NVDA",
        "category": "regulatory_risk",
        "query": "How do U.S. export controls targeting AI GPUs restrict NVIDIA's shipments to China?",
        "evidence_groups": [["export controls", "export control"], ["china"], ["gpu", "gpus", "ai"]],
    },
    {
        "id": "q10",
        "ticker": "NVDA",
        "category": "product_ramp",
        "query": "What does NVIDIA disclose about Blackwell architecture production ramp and Data Center demand?",
        "evidence_groups": [["blackwell"], ["data center", "architecture"], ["production", "ramp", "demand", "revenue"]],
    },
    {
        "id": "q11",
        "ticker": "NVDA",
        "category": "margins",
        "query": "What factors affected NVIDIA's gross margin including inventory provisions and product transitions?",
        "evidence_groups": [["gross margin"], ["inventory", "provisions", "blackwell"]],
    },
    {
        "id": "q12",
        "ticker": "NVDA",
        "category": "supply_risk",
        "query": "What wafer foundry and advanced packaging supply concentration risks does NVIDIA face?",
        "evidence_groups": [["foundry", "tsmc", "packaging"], ["supply", "capacity", "manufacturing"], ["wafer", "assembly", "testing", "constraints"]],
    },
    # --- AMZN ---
    {
        "id": "q13",
        "ticker": "AMZN",
        "category": "segment_profitability",
        "query": "What drove AWS segment sales and operating income margins at Amazon?",
        "evidence_groups": [["aws"], ["operating income"], ["sales", "revenue", "margin"]],
    },
    {
        "id": "q14",
        "ticker": "AMZN",
        "category": "advertising",
        "query": "How does Amazon describe its advertising services revenue growth?",
        "evidence_groups": [["advertising services"], ["sales", "revenue", "growth", "increased"]],
    },
    {
        "id": "q15",
        "ticker": "AMZN",
        "category": "capex_ai",
        "query": "How is Amazon allocating capital expenditures toward AWS technology and AI infrastructure?",
        "evidence_groups": [["capital expenditures", "purchases of property"], ["aws"], ["technology infrastructure", "infrastructure", "ai"]],
    },
    {
        "id": "q16",
        "ticker": "AMZN",
        "category": "fulfillment_costs",
        "query": "What factors affected Amazon's fulfillment and shipping costs across North America and International?",
        "evidence_groups": [["fulfillment"], ["shipping costs", "transportation"], ["north america", "international"]],
    },
    # --- GOOGL ---
    {
        "id": "q17",
        "ticker": "GOOGL",
        "category": "cloud_growth",
        "query": "What drove Alphabet's Google Cloud revenue and operating income expansion?",
        "evidence_groups": [["google cloud"], ["operating income"], ["revenues", "growth", "increased"]],
    },
    {
        "id": "q18",
        "ticker": "GOOGL",
        "category": "regulatory_risk",
        "query": "What antitrust lawsuits and Department of Justice remedies does Alphabet face regarding Search and AdTech?",
        "evidence_groups": [["antitrust"], ["department of justice", "doj"], ["search", "adtech", "remedies"]],
    },
    {
        "id": "q19",
        "ticker": "GOOGL",
        "category": "revenue_drivers",
        "query": "How did YouTube advertising and Google Search revenue perform for Alphabet?",
        "evidence_groups": [["youtube ads", "youtube"], ["google search"], ["revenues", "advertising"]],
    },
    {
        "id": "q20",
        "ticker": "GOOGL",
        "category": "capex_ai",
        "query": "How are Alphabet's capital expenditures and technical infrastructure investments trending for servers and data centers?",
        "evidence_groups": [["technical infrastructure", "capital expenditures"], ["servers"], ["data centers"]],
    },
    # --- META ---
    {
        "id": "q21",
        "ticker": "META",
        "category": "segment_losses",
        "query": "How does Meta report Reality Labs revenue and operating losses alongside Family of Apps?",
        "evidence_groups": [["reality labs"], ["family of apps"], ["from operations", "operating", "revenue"]],
    },
    {
        "id": "q22",
        "ticker": "META",
        "category": "capex_ai",
        "query": "How is Meta investing in capital expenditures for AI data centers and server infrastructure?",
        "evidence_groups": [["capital expenditures"], ["data centers"], ["servers", "ai", "infrastructure"]],
    },
    {
        "id": "q23",
        "ticker": "META",
        "category": "ad_metrics",
        "query": "What drove Meta's ad impressions delivered and average price per ad growth?",
        "evidence_groups": [["ad impressions"], ["average price per ad"]],
    },
    {
        "id": "q24",
        "ticker": "META",
        "category": "regulatory_risk",
        "query": "What European Union Digital Markets Act and GDPR regulatory compliance risks does Meta disclose?",
        "evidence_groups": [["digital markets act", "dma"], ["gdpr", "european commission", "less personalized ads", "consent"]],
    },
    # --- TSLA ---
    {
        "id": "q25",
        "ticker": "TSLA",
        "category": "segment_growth",
        "query": "How did Tesla's energy generation and storage business including Megapack perform?",
        "evidence_groups": [["energy generation and storage"], ["megapack", "gross margin"], ["revenue", "deployments", "increased"]],
    },
    {
        "id": "q26",
        "ticker": "TSLA",
        "category": "autonomy",
        "query": "What does Tesla disclose about Full Self-Driving (FSD) software deferred revenue and autonomy risks?",
        "evidence_groups": [["fsd", "full self-driving"], ["deferred revenue", "autonomous", "supervised"]],
    },
    {
        "id": "q27",
        "ticker": "TSLA",
        "category": "margins_credits",
        "query": "How do automotive regulatory credits impact Tesla's automotive revenue and gross margin?",
        "evidence_groups": [["regulatory credits", "regulatory credit"], ["automotive"], ["revenue", "margin"]],
    },
    {
        "id": "q28",
        "ticker": "TSLA",
        "category": "supply_risk",
        "query": "What battery cell manufacturing and lithium raw material supply risks does Tesla report?",
        "evidence_groups": [["battery cells", "battery cell"], ["lithium", "suppliers", "gigafactory"]],
    },
    # --- JPM ---
    {
        "id": "q29",
        "ticker": "JPM",
        "category": "banking_metrics",
        "query": "How did JPMorgan Chase's net interest income and deposit margin respond to interest rates?",
        "evidence_groups": [["net interest income"], ["deposit", "deposits"], ["interest rates", "rate"]],
    },
    {
        "id": "q30",
        "ticker": "JPM",
        "category": "credit_risk",
        "query": "What drove JPMorgan's provision for credit losses in Card Services and wholesale lending?",
        "evidence_groups": [["provision for credit losses"], ["card services", "credit card"], ["wholesale", "net charge-offs", "allowance"]],
    },
    {
        "id": "q31",
        "ticker": "JPM",
        "category": "capital_adequacy",
        "query": "What are JPMorgan Chase's CET1 capital ratio and Stress Capital Buffer under Basel III rules?",
        "evidence_groups": [["cet1"], ["stress capital buffer", "basel iii"], ["standardized", "capital ratio"]],
    },
    {
        "id": "q32",
        "ticker": "JPM",
        "category": "investment_banking",
        "query": "How did JPMorgan's Investment Banking fees perform across advisory, debt underwriting, and equity underwriting?",
        "evidence_groups": [["investment banking fees"], ["advisory", "underwriting"]],
    },
    # --- NFLX ---
    {
        "id": "q33",
        "ticker": "NFLX",
        "category": "content_accounting",
        "query": "How does Netflix capitalize and amortize its streaming content assets and content obligations?",
        "evidence_groups": [["content assets"], ["amortization", "amortized"], ["obligations", "useful life", "licensed", "produced"]],
    },
    {
        "id": "q34",
        "ticker": "NFLX",
        "category": "advertising_tier",
        "query": "How is Netflix scaling its ad-supported plan and advertising revenue monetization?",
        "evidence_groups": [["advertising"], ["ad-supported", "ads", "advertising revenue"], ["revenue", "plan", "growth"]],
    },
    {
        "id": "q35",
        "ticker": "NFLX",
        "category": "margins",
        "query": "What drove Netflix's operating margin expansion and revenue growth across regions?",
        "evidence_groups": [["operating margin", "operating income"], ["revenues", "revenue"], ["foreign exchange", "pricing", "membership", "emea", "ucan"]],
    },
    {
        "id": "q36",
        "ticker": "NFLX",
        "category": "cash_flow",
        "query": "How does Netflix manage cash flows, senior notes, and stock repurchases?",
        "evidence_groups": [["repurchase", "repurchased", "senior notes"], ["operating activities", "cash flows", "liquidity", "stockholders' equity"]],
    },
    # --- AMD ---
    {
        "id": "q37",
        "ticker": "AMD",
        "category": "product_ramp",
        "query": "What drove AMD's Data Center segment growth from EPYC processors and Instinct GPUs?",
        "evidence_groups": [["data center"], ["epyc"], ["instinct"]],
    },
    {
        "id": "q38",
        "ticker": "AMD",
        "category": "regulatory_risk",
        "query": "How do U.S. export licensing rules and tariffs affect AMD's Instinct AI accelerator shipments to China?",
        "evidence_groups": [["export", "license", "tariff"], ["china"], ["instinct", "mi308", "mi325", "mi300"]],
    },
    {
        "id": "q39",
        "ticker": "AMD",
        "category": "acquisitions",
        "query": "How did AMD account for goodwill, intangible assets, or restructuring related to Xilinx and ZT Systems?",
        "evidence_groups": [["xilinx", "zt systems"], ["goodwill", "intangible", "acquisition"]],
    },
    {
        "id": "q40",
        "ticker": "AMD",
        "category": "supply_risk",
        "query": "What manufacturing reliance does AMD have on TSMC and third-party wafer foundry partners?",
        "evidence_groups": [["tsmc"], ["wafer", "foundry", "manufacturing"]],
    },
    # --- ORCL ---
    {
        "id": "q41",
        "ticker": "ORCL",
        "category": "backlog_rpo",
        "query": "What does Oracle report for Remaining Performance Obligations (RPO) and cloud contract backlog?",
        "evidence_groups": [["remaining performance obligations"], ["cloud", "billion", "revenue"]],
    },
    {
        "id": "q42",
        "ticker": "ORCL",
        "category": "cloud_growth",
        "query": "How is Oracle Cloud Infrastructure (OCI) demand driving cloud services revenue and data center expansion?",
        "evidence_groups": [["oracle cloud infrastructure"], ["cloud", "revenue", "data center", "demand"]],
    },
    {
        "id": "q43",
        "ticker": "ORCL",
        "category": "capex_ai",
        "query": "How is Oracle funding elevated capital expenditures for AI cloud data center buildouts?",
        "evidence_groups": [["capital expenditures"], ["data center", "cloud infrastructure"], ["cash", "debt", "financing", "demand"]],
    },
    {
        "id": "q44",
        "ticker": "ORCL",
        "category": "debt_liquidity",
        "query": "What senior notes, revolving credit facilities, and debt maturities does Oracle disclose?",
        "evidence_groups": [["senior notes"], ["credit", "maturities", "interest", "billion"]],
    },
    # --- CRM ---
    {
        "id": "q45",
        "ticker": "CRM",
        "category": "product_ai",
        "query": "How is Salesforce positioning Agentforce and AI agents across its enterprise CRM platform?",
        "evidence_groups": [["agentforce"], ["ai", "autonomous", "agents"], ["revenue", "customers", "platform"]],
    },
    {
        "id": "q46",
        "ticker": "CRM",
        "category": "backlog_rpo",
        "query": "How does Salesforce define and report current and total Remaining Performance Obligation (RPO)?",
        "evidence_groups": [["remaining performance obligation"], ["current", "crpo"], ["billion", "revenue"]],
    },
    {
        "id": "q47",
        "ticker": "CRM",
        "category": "acquisitions",
        "query": "How does Salesforce integrate Slack and MuleSoft or Informatica within its cloud subscriptions?",
        "evidence_groups": [["slack"], ["mulesoft", "tableau", "informatica"]],
    },
    {
        "id": "q48",
        "ticker": "CRM",
        "category": "margins_capital",
        "query": "What drove Salesforce's operating cash flow, dividend, and share repurchase program?",
        "evidence_groups": [["operating cash flow", "operating margin"], ["share repurchase", "repurchase", "dividend"]],
    },
    # --- WMT ---
    {
        "id": "q49",
        "ticker": "WMT",
        "category": "segment_growth",
        "query": "How did Walmart's Sam's Club comparable sales and membership fee income perform?",
        "evidence_groups": [["sam's club"], ["comparable sales", "membership"], ["increased", "growth", "net sales"]],
    },
    {
        "id": "q50",
        "ticker": "WMT",
        "category": "ecommerce",
        "query": "What drove Walmart U.S. eCommerce sales growth and store-fulfilled pickup and delivery?",
        "evidence_groups": [["ecommerce"], ["walmart u.s."], ["pickup", "delivery", "store-fulfilled", "advertising"]],
    },
    {
        "id": "q51",
        "ticker": "WMT",
        "category": "inventory_margins",
        "query": "How did inventory management, merchandise mix, and markdowns affect Walmart's gross profit rate?",
        "evidence_groups": [["gross profit rate", "gross margin"], ["inventory", "merchandise", "markdowns"]],
    },
    {
        "id": "q52",
        "ticker": "WMT",
        "category": "supply_risk",
        "query": "What tariff and global merchandise sourcing risks does Walmart highlight?",
        "evidence_groups": [["tariff", "tariffs"], ["merchandise", "imports", "suppliers", "supply chain"]],
    },
    # --- GS ---
    {
        "id": "q53",
        "ticker": "GS",
        "category": "segment_revenue",
        "query": "What drove Goldman Sachs's Global Banking & Markets net revenues across FICC, Equities, and Investment Banking?",
        "evidence_groups": [["global banking & markets"], ["ficc", "equities"], ["net revenues"]],
    },
    {
        "id": "q54",
        "ticker": "GS",
        "category": "wealth_mgmt",
        "query": "How did Goldman Sachs's Asset & Wealth Management segment perform in management fees and private banking?",
        "evidence_groups": [["asset & wealth management"], ["management and other fees"], ["private banking", "incentive fees", "net revenues"]],
    },
    {
        "id": "q55",
        "ticker": "GS",
        "category": "capital_adequacy",
        "query": "What are Goldman Sachs's Standardized CET1 capital ratio and Stress Capital Buffer requirements?",
        "evidence_groups": [["cet1"], ["stress capital buffer", "scb"], ["standardized"]],
    },
    {
        "id": "q56",
        "ticker": "GS",
        "category": "platform_solutions",
        "query": "How did Goldman Sachs manage Platform Solutions, consumer credit cards, and Apple Card transition?",
        "evidence_groups": [["platform solutions"], ["credit card", "apple", "consumer"], ["provision", "net revenues", "transaction"]],
    },
    # --- V ---
    {
        "id": "q57",
        "ticker": "V",
        "category": "revenue_accounting",
        "query": "How does Visa account for client incentives as a reduction of gross revenues?",
        "evidence_groups": [["client incentives"], ["gross", "contra-revenue", "reduction"], ["revenue", "revenues"]],
    },
    {
        "id": "q58",
        "ticker": "V",
        "category": "volume_drivers",
        "query": "What drove Visa's payments volume, cross-border volume, and processed transactions growth?",
        "evidence_groups": [["cross-border"], ["payments volume"], ["processed transactions"]],
    },
    {
        "id": "q59",
        "ticker": "V",
        "category": "regulatory_risk",
        "query": "What interchange fee litigation, MDL 1720 settlement, and DOJ debit antitrust actions does Visa disclose?",
        "evidence_groups": [["mdl 1720", "interchange"], ["settlement", "department of justice", "antitrust"], ["debit", "merchant", "litigation"]],
    },
    {
        "id": "q60",
        "ticker": "V",
        "category": "value_added_services",
        "query": "How is Visa expanding Value-Added Services and Visa Direct new payment flows?",
        "evidence_groups": [["value-added services"], ["visa direct", "new flows", "revenue", "growth"]],
    },
]


def build_eval_dataset(
    db_path: Path = settings.db_path,
    output_path: Path = settings.benchmarks_dir / "eval_queries.json",
) -> list[dict[str, Any]]:
    """Verify ground-truth chunk IDs against SQLite corpus and save eval_queries.json."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    dataset: list[dict[str, Any]] = []
    for spec in QUERY_SPECS:
        rows = conn.execute(
            "SELECT chunk_id, faiss_id, filing, quarter, section, text FROM chunks WHERE ticker = ?",
            (spec["ticker"],),
        ).fetchall()

        matched: list[str] = []
        for r in rows:
            tl = r["text"].lower()
            if all(any(term.lower() in tl for term in grp) for grp in spec["evidence_groups"]):
                matched.append(str(r["chunk_id"]))

        if not matched:
            raise ValueError(f"Zero matching chunks for {spec['id']} ({spec['ticker']}): {spec['query']}")

        dataset.append(
            {
                "id": spec["id"],
                "ticker": spec["ticker"],
                "category": spec["category"],
                "query": spec["query"],
                "relevant_count": len(matched),
                "relevant_chunk_ids": matched,
            }
        )

    conn.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    counts = [d["relevant_count"] for d in dataset]
    print(
        f"Saved {len(dataset)} verified eval queries -> {output_path} "
        f"(relevant chunks/query: min={min(counts)}, median={sorted(counts)[len(counts)//2]}, max={max(counts)})"
    )
    return dataset


if __name__ == "__main__":
    build_eval_dataset()
