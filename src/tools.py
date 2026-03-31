"""
tools.py — RAG inventory retrieval + pricing tools for AutoDeal Negotiator
"""
import json
import os
from pathlib import Path
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document

DATA_DIR = Path(__file__).parent.parent / "data"


# ─── Data Loaders ────────────────────────────────────────────────────────────

def load_inventory() -> List[dict]:
    with open(DATA_DIR / "inventory.json") as f:
        return json.load(f)


def load_market_data() -> dict:
    with open(DATA_DIR / "market_pricing.json") as f:
        return json.load(f)


# ─── RAG: Inventory Vector Store ─────────────────────────────────────────────

_vectorstore = None

def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    
    inventory = load_inventory()
    docs = []
    for v in inventory:
        text = (
            f"{v['year']} {v['make']} {v['model']} {v['trim']} | "
            f"Color: {v['color']} | Condition: {v['condition']} | "
            f"Mileage: {v['mileage']:,} mi | MSRP: ${v['msrp']:,.0f} | "
            f"Days on lot: {v['days_on_lot']} | "
            f"Features: {', '.join(v['features'])} | "
            f"Stock: {v['stock_id']}"
        )
        docs.append(Document(page_content=text, metadata=v))
    
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    _vectorstore = FAISS.from_documents(docs, embeddings)
    return _vectorstore


def retrieve_vehicles(query: str, k: int = 3) -> List[dict]:
    """RAG: semantic search over inventory."""
    vs = get_vectorstore()
    results = vs.similarity_search(query, k=k)
    return [r.metadata for r in results]


# ─── Pricing Tools ────────────────────────────────────────────────────────────

def get_market_intelligence(make: str, model: str, year: int) -> dict:
    """Pull market pricing data for a specific vehicle."""
    market = load_market_data()
    key = f"{make} {model} {year}"
    data = market["market_data"].get(key, {})
    
    if not data:
        # Fallback: estimate from MSRP
        return {
            "avg_transaction_price": None,
            "incentives_available": 0,
            "market_days_supply": 30,
            "price_trend": "unknown",
            "competitor_prices": []
        }
    return data


def get_finance_rate(make: str, credit_score: int) -> dict:
    """Calculate financing rate based on make + credit score."""
    market = load_market_data()
    base = market["finance_rates"]["manufacturer_rate_programs"].get(make, {})
    mfr_rate = base.get("rate", 7.9)
    mfr_term = base.get("term_months", 60)
    
    # Credit score adjustment
    if credit_score >= 750:
        adjustment = -0.5
    elif credit_score >= 700:
        adjustment = 0.0
    elif credit_score >= 650:
        adjustment = 1.0
    elif credit_score >= 600:
        adjustment = 2.5
    else:
        adjustment = 4.0
    
    final_rate = round(mfr_rate + adjustment, 2)
    return {
        "apr": final_rate,
        "term_months": mfr_term,
        "qualified": credit_score >= 580
    }


def calculate_monthly_payment(
    price: float,
    down_payment: float,
    trade_in: float,
    apr: float,
    term_months: int
) -> float:
    """Standard amortization formula."""
    principal = price - down_payment - trade_in
    if principal <= 0:
        return 0.0
    monthly_rate = (apr / 100) / 12
    if monthly_rate == 0:
        return round(principal / term_months, 2)
    payment = principal * (monthly_rate * (1 + monthly_rate) ** term_months) / \
              ((1 + monthly_rate) ** term_months - 1)
    return round(payment, 2)


def calculate_dealer_margin(sale_price: float, dealer_cost: float) -> dict:
    """Compute gross profit and margin percentage."""
    gross = sale_price - dealer_cost
    margin_pct = (gross / sale_price) * 100 if sale_price > 0 else 0
    return {
        "gross_profit": round(gross, 2),
        "margin_pct": round(margin_pct, 2),
        "front_end_gross": round(gross, 2)
    }


def get_floor_price(vehicle: dict, min_margin_pct: float = 2.0) -> float:
    """Minimum price dealer will accept (protecting margin floor)."""
    cost = vehicle["dealer_cost"]
    return round(cost * (1 + min_margin_pct / 100), 2)


def evaluate_offer_fairness(
    offer_price: float,
    msrp: float,
    dealer_cost: float,
    market_avg: float
) -> dict:
    """Score an offer from both buyer and seller perspectives."""
    floor = dealer_cost * 1.02
    ceiling = msrp
    
    buyer_score = max(0, min(100, ((ceiling - offer_price) / (ceiling - floor)) * 100))
    seller_score = max(0, min(100, ((offer_price - floor) / (ceiling - floor)) * 100))
    fairness_score = 100 - abs(buyer_score - seller_score)
    
    vs_market = ((market_avg - offer_price) / market_avg) * 100 if market_avg else 0
    
    return {
        "buyer_score": round(buyer_score, 1),
        "seller_score": round(seller_score, 1),
        "fairness_score": round(fairness_score, 1),
        "vs_market_pct": round(vs_market, 2),
        "assessment": (
            "Great deal for buyer" if buyer_score > 70 else
            "Strong margin for seller" if seller_score > 70 else
            "Fair deal for both parties"
        )
    }
