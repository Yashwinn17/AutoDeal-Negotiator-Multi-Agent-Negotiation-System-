"""
agent.py — AutoDeal Negotiator LangGraph Agent
Week 2 Capstone: Full LangGraph system with all patterns combined
- RAG (inventory retrieval)
- Multi-agent (Buyer vs Seller vs Finance)
- Memory (full negotiation history)
- Self-improvement loop (Judge evaluator)
- Branching strategies + conditional edges
"""
import re
from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import operator

from src.models import (
    NegotiationState, NegotiationPhase, AgentRole,
    NegotiationOffer, AgentMessage, VehicleProfile, CustomerProfile
)
from src.llm_provider import get_agent_llm
from src.tools import (
    get_market_intelligence, get_finance_rate, calculate_monthly_payment,
    calculate_dealer_margin, get_floor_price, evaluate_offer_fairness,
    retrieve_vehicles
)
from src.prompts import (
    BUYER_AGENT_PROMPT, SELLER_AGENT_PROMPT, FINANCE_AGENT_PROMPT,
    JUDGE_AGENT_PROMPT
)


# ─── LangGraph State (TypedDict for annotation) ───────────────────────────────

class GraphState(TypedDict):
    vehicle: Optional[dict]
    customer: Optional[dict]
    llm_provider: str
    gemini_model: Optional[str]
    market_avg_price: float
    incentives_available: float
    market_days_supply: int
    phase: str
    round_number: int
    max_rounds: int
    current_offer: Optional[dict]
    offer_history: Annotated[list, operator.add]
    messages: Annotated[list, operator.add]
    buyer_strategy: str
    seller_strategy: str
    finance_strategy: str
    deal_reached: bool
    final_price: Optional[float]
    final_monthly: Optional[float]
    dealer_margin_pct: Optional[float]
    negotiation_summary: str
    buyer_satisfaction_score: Optional[float]
    seller_satisfaction_score: Optional[float]
    lessons_learned: Annotated[list, operator.add]
    needs_finance_input: bool
    stalemate_count: int
    error: Optional[str]


# ─── Helper: Parse agent response ────────────────────────────────────────────

def parse_price_from_response(text: str, field: str = "COUNTER_PRICE") -> Optional[float]:
    pattern = rf"{field}:\s*\$?([\d,]+\.?\d*)"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def parse_field(text: str, field: str) -> str:
    pattern = rf"{field}:\s*(.+?)(?=\n[A-Z_]+:|$)"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def normalize_llm_text(content) -> str:
    """Normalize LangChain message content into plain text for parsing."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content)


def format_history(messages: list, last_n: int = 6) -> str:
    if not messages:
        return "No previous rounds."
    recent = messages[-last_n:]
    lines = []
    for m in recent:
        role = m.get("role", "unknown").upper()
        content = normalize_llm_text(m.get("content", ""))
        rnd = m.get("round_number", 0)
        lines.append(f"[Round {rnd} - {role}]: {content[:300]}")
    return "\n".join(lines)


def format_offer(offer: Optional[dict]) -> str:
    if not offer:
        return "No offer yet — opening round."
    price = offer.get("vehicle_price", 0)
    trade = offer.get("trade_in_allowance", 0)
    rate = offer.get("financing_rate")
    notes = offer.get("notes", "")
    result = f"Price: ${price:,.0f}"
    if trade > 0:
        result += f" | Trade-in: ${trade:,.0f}"
    if rate:
        result += f" | Rate: {rate}%"
    if notes:
        result += f" | Notes: {notes}"
    return result


# ─── Node 1: Setup & RAG ──────────────────────────────────────────────────────

def setup_node(state: GraphState) -> GraphState:
    """Load market intelligence, retrieve inventory via RAG."""
    vehicle = state["vehicle"]
    customer = state["customer"]
    
    if not vehicle or not customer:
        return {**state, "error": "Missing vehicle or customer profile."}
    
    # RAG: market intelligence
    market = get_market_intelligence(
        vehicle["make"], vehicle["model"], vehicle["year"]
    )
    
    return {
        **state,
        "market_avg_price": market.get("avg_transaction_price") or vehicle["msrp"] * 0.96,
        "incentives_available": market.get("incentives_available", 0),
        "market_days_supply": market.get("market_days_supply", 30),
        "phase": NegotiationPhase.OPENING,
        "round_number": 0,
        "offer_history": [],
        "messages": [],
        "deal_reached": False,
        "stalemate_count": 0,
        "lessons_learned": [],
        "error": None,
    }


# ─── Node 2: Buyer Agent ──────────────────────────────────────────────────────

def buyer_agent_node(state: GraphState) -> GraphState:
    """Buyer agent generates counter-offer."""
    vehicle = state["vehicle"]
    customer = state["customer"]
    rnd = state["round_number"] + 1
    
    # First round: anchor low
    if rnd == 1:
        anchor = max(
            vehicle["dealer_cost"] * 1.01,
            state["market_avg_price"] * 0.93
        )
        if customer.get("competing_offers"):
            anchor = min(anchor, min(customer["competing_offers"]) * 0.99)
    else:
        # Gradual movement: concede ~30-40% of gap each round
        current_price = state["current_offer"]["vehicle_price"] if state.get("current_offer") else vehicle["msrp"]
        last_buyer_offer = next(
            (o["vehicle_price"] for o in reversed(state.get("offer_history", []))
             if o.get("offered_by") == AgentRole.BUYER), None
        )
        if last_buyer_offer:
            gap = current_price - last_buyer_offer
            anchor = last_buyer_offer + (gap * 0.35)
        else:
            anchor = state["market_avg_price"] * 0.95

    anchor = max(anchor, vehicle["dealer_cost"] * 1.005)  # Never go below cost
    
    prompt = BUYER_AGENT_PROMPT.format(
        customer_name=customer["name"],
        budget_max=customer["budget_max"],
        budget_monthly=customer.get("budget_monthly", 0),
        credit_score=customer["credit_score"],
        down_payment=customer.get("down_payment", 0),
        trade_in_value=customer.get("trade_in_value", 0),
        financing_preference=customer.get("financing_preference", "finance"),
        urgency=customer.get("urgency", "medium"),
        competing_offers=customer.get("competing_offers", []),
        pain_points=customer.get("pain_points", []),
        vehicle_info=f"{vehicle['year']} {vehicle['make']} {vehicle['model']} {vehicle['trim']} — MSRP ${vehicle['msrp']:,.0f}",
        market_avg=state["market_avg_price"],
        days_supply=state["market_days_supply"],
        incentives=state["incentives_available"],
        phase=state["phase"],
        round_number=rnd,
        strategy=state.get("buyer_strategy", "value_seeker"),
        history=format_history(state.get("messages", [])),
        current_offer=format_offer(state.get("current_offer")),
    )
    
    llm = get_agent_llm(
        "buyer",
        provider=state.get("llm_provider", "auto"),
        gemini_model=state.get("gemini_model"),
    )
    try:
        response = llm.invoke(prompt)
        text = normalize_llm_text(response.content)
    except Exception as e:
        text = f"COUNTER_PRICE: {anchor:.0f}\nMESSAGE: I'd like to offer ${anchor:,.0f} for the vehicle.\nREASONING: LLM error fallback"
    
    price = parse_price_from_response(text) or anchor
    message = parse_field(text, "MESSAGE") or f"I'm offering ${price:,.0f}."
    
    offer = {
        "round_number": rnd,
        "offered_by": AgentRole.BUYER,
        "vehicle_price": round(price, 2),
        "trade_in_allowance": customer.get("trade_in_value", 0),
        "notes": parse_field(text, "REASONING")
    }
    
    msg = {"role": AgentRole.BUYER, "content": message, "round_number": rnd, "offer": offer}
    
    return {
        **state,
        "round_number": rnd,
        "current_offer": offer,
        "offer_history": [offer],
        "messages": [msg],
        "phase": NegotiationPhase.BARGAINING if rnd > 1 else NegotiationPhase.EXPLORATION,
    }


# ─── Node 3: Seller Agent ─────────────────────────────────────────────────────

def seller_agent_node(state: GraphState) -> GraphState:
    """Seller agent responds with counter-offer."""
    vehicle = state["vehicle"]
    rnd = state["round_number"]
    floor = get_floor_price(vehicle)
    
    buyer_offer = state.get("current_offer", {})
    buyer_price = buyer_offer.get("vehicle_price", 0) if buyer_offer else 0
    
    # First seller response: start at MSRP or just below
    last_seller_offer = next(
        (o["vehicle_price"] for o in reversed(state.get("offer_history", []))
         if o.get("offered_by") == AgentRole.SELLER), None
    )
    
    if last_seller_offer is None:
        seller_price = vehicle["msrp"]
    else:
        # Concede slowly: ~25% of gap between their last and buyer's current
        gap = last_seller_offer - buyer_price
        seller_price = last_seller_offer - (gap * 0.28)
    
    seller_price = max(seller_price, floor)
    
    prompt = SELLER_AGENT_PROMPT.format(
        stock_id=vehicle["stock_id"],
        year=vehicle["year"],
        make=vehicle["make"],
        model=vehicle["model"],
        trim=vehicle["trim"],
        msrp=vehicle["msrp"],
        dealer_cost=vehicle["dealer_cost"],
        days_on_lot=vehicle["days_on_lot"],
        floor_price=floor,
        market_avg=state["market_avg_price"],
        incentives=state["incentives_available"],
        price_trend=state.get("price_trend", "stable"),
        days_supply=state["market_days_supply"],
        phase=state["phase"],
        round_number=rnd,
        strategy=state.get("seller_strategy", "margin_protector"),
        history=format_history(state.get("messages", [])),
        current_offer=format_offer(state.get("current_offer")),
    )
    
    llm = get_agent_llm(
        "seller",
        provider=state.get("llm_provider", "auto"),
        gemini_model=state.get("gemini_model"),
    )
    try:
        response = llm.invoke(prompt)
        text = normalize_llm_text(response.content)
    except Exception as e:
        text = f"COUNTER_PRICE: {seller_price:.0f}\nMESSAGE: Our best price is ${seller_price:,.0f}.\nREASONING: LLM error fallback"
    
    price = parse_price_from_response(text) or seller_price
    price = max(price, floor)  # Hard floor enforcement
    message = parse_field(text, "MESSAGE") or f"We can do ${price:,.0f}."
    
    offer = {
        "round_number": rnd,
        "offered_by": AgentRole.SELLER,
        "vehicle_price": round(price, 2),
        "incentives_applied": state["incentives_available"] if rnd > 3 else 0,
        "notes": parse_field(text, "REASONING")
    }
    
    msg = {"role": AgentRole.SELLER, "content": message, "round_number": rnd, "offer": offer}
    
    # Check for stalemate
    stalemate = state.get("stalemate_count", 0)
    if buyer_price and abs(price - buyer_price) < (vehicle["msrp"] * 0.005):
        stalemate += 1
    else:
        stalemate = 0
    
    return {
        **state,
        "current_offer": offer,
        "offer_history": [offer],
        "messages": [msg],
        "stalemate_count": stalemate,
        "needs_finance_input": rnd >= 4,  # Bring in finance after round 4
    }


# ─── Node 4: Finance Agent ────────────────────────────────────────────────────

def finance_agent_node(state: GraphState) -> GraphState:
    """Finance manager structures payment package."""
    vehicle = state["vehicle"]
    customer = state["customer"]
    rnd = state["round_number"]
    
    # Get current agreed-upon price (midpoint of last buyer/seller offers)
    recent_offers = state.get("offer_history", [])[-4:]
    buyer_prices = [o["vehicle_price"] for o in recent_offers if o.get("offered_by") == AgentRole.BUYER]
    seller_prices = [o["vehicle_price"] for o in recent_offers if o.get("offered_by") == AgentRole.SELLER]
    
    working_price = (
        (buyer_prices[-1] + seller_prices[-1]) / 2
        if buyer_prices and seller_prices
        else state.get("current_offer", {}).get("vehicle_price", vehicle["msrp"] * 0.97)
    )
    
    finance = get_finance_rate(vehicle["make"], customer["credit_score"])
    buy_rate = finance["apr"]
    term = finance["term_months"]
    
    monthly_buy = calculate_monthly_payment(
        working_price, customer.get("down_payment", 0),
        customer.get("trade_in_value", 0), buy_rate, term
    )
    monthly_max = calculate_monthly_payment(
        working_price, customer.get("down_payment", 0),
        customer.get("trade_in_value", 0), buy_rate + 2.0, term
    )
    
    prompt = FINANCE_AGENT_PROMPT.format(
        agreed_price=working_price,
        down_payment=customer.get("down_payment", 0),
        trade_in=customer.get("trade_in_value", 0),
        credit_score=customer["credit_score"],
        financing_preference=customer.get("financing_preference", "finance"),
        monthly_budget=customer.get("budget_monthly", monthly_buy * 1.1),
        buy_rate=buy_rate,
        term=term,
        buy_rate_plus_2=buy_rate + 2.0,
        monthly_buy_rate=monthly_buy,
        monthly_max_rate=monthly_max,
    )
    
    llm = get_agent_llm(
        "finance",
        provider=state.get("llm_provider", "auto"),
        gemini_model=state.get("gemini_model"),
    )
    try:
        response = llm.invoke(prompt)
        text = normalize_llm_text(response.content)
    except Exception as e:
        text = f"RECOMMENDED_RATE: {buy_rate + 1.0}\nRECOMMENDED_TERM: {term}\nMONTHLY_PAYMENT: {monthly_buy}\nFINANCE_MESSAGE: Here's your payment structure.\nFI_PROFIT_ESTIMATE: 800"
    
    rec_rate_str = parse_field(text, "RECOMMENDED_RATE")
    try:
        rec_rate = float(rec_rate_str.replace("%", "").strip())
    except:
        rec_rate = buy_rate + 1.0
    
    rec_rate = min(rec_rate, buy_rate + 2.5)  # Legal cap enforcement
    
    final_monthly = calculate_monthly_payment(
        working_price, customer.get("down_payment", 0),
        customer.get("trade_in_value", 0), rec_rate, term
    )
    
    fi_message = parse_field(text, "FINANCE_MESSAGE") or f"Your monthly payment would be ${final_monthly:,.0f}/mo."
    fi_products = parse_field(text, "FI_PRODUCTS") or "Extended Warranty recommended"
    
    offer = {
        "round_number": rnd,
        "offered_by": AgentRole.FINANCE,
        "vehicle_price": round(working_price, 2),
        "financing_rate": rec_rate,
        "financing_term": term,
        "monthly_payment": final_monthly,
        "notes": fi_products
    }
    
    msg = {
        "role": AgentRole.FINANCE,
        "content": fi_message,
        "round_number": rnd,
        "offer": offer
    }
    
    return {
        **state,
        "current_offer": offer,
        "offer_history": [offer],
        "messages": [msg],
        "needs_finance_input": False,
        "final_monthly": final_monthly,
    }


# ─── Node 5: Deal Checker ─────────────────────────────────────────────────────

def deal_checker_node(state: GraphState) -> GraphState:
    """Check if a deal should be closed."""
    recent = state.get("offer_history", [])[-4:]
    buyer_prices = [o["vehicle_price"] for o in recent if o.get("offered_by") == AgentRole.BUYER]
    seller_prices = [o["vehicle_price"] for o in recent if o.get("offered_by") == AgentRole.SELLER]
    
    if not buyer_prices or not seller_prices:
        return state
    
    gap = seller_prices[-1] - buyer_prices[-1]
    vehicle = state["vehicle"]
    gap_pct = gap / vehicle["msrp"] * 100
    
    # Close if gap < 1% of MSRP or stalemate detected
    if gap_pct < 1.0 or state.get("stalemate_count", 0) >= 2:
        # Midpoint close
        final = (seller_prices[-1] + buyer_prices[-1]) / 2
        margin = calculate_dealer_margin(final, vehicle["dealer_cost"])
        
        return {
            **state,
            "deal_reached": True,
            "final_price": round(final, 2),
            "dealer_margin_pct": margin["margin_pct"],
            "phase": NegotiationPhase.DEAL_DONE,
        }
    
    # Dead deal: max rounds exceeded + gap still large
    if state["round_number"] >= state["max_rounds"] and gap_pct > 5.0:
        return {**state, "phase": NegotiationPhase.DEAD}
    
    return state


# ─── Node 6: Judge Agent (Self-Improvement) ───────────────────────────────────

def judge_agent_node(state: GraphState) -> GraphState:
    """Evaluate completed negotiation and extract lessons."""
    vehicle = state["vehicle"]
    customer = state["customer"]
    floor = get_floor_price(vehicle)
    
    transcript_lines = []
    for m in state.get("messages", []):
        content = normalize_llm_text(m.get("content", ""))
        transcript_lines.append(f"[{m['role'].upper()}]: {content}")
    transcript = "\n".join(transcript_lines)
    
    prompt = JUDGE_AGENT_PROMPT.format(
        vehicle_info=f"{vehicle['year']} {vehicle['make']} {vehicle['model']} {vehicle['trim']}",
        msrp=vehicle["msrp"],
        dealer_cost=vehicle["dealer_cost"],
        floor_price=floor,
        market_avg=state["market_avg_price"],
        final_price=state.get("final_price", 0),
        final_monthly=state.get("final_monthly", 0),
        apr=state.get("current_offer", {}).get("financing_rate", "N/A") if state.get("current_offer") else "N/A",
        budget_max=customer["budget_max"],
        total_rounds=state["round_number"],
        transcript=transcript[-3000:],  # Truncate for context window
    )
    
    llm = get_agent_llm(
        "judge",
        provider=state.get("llm_provider", "auto"),
        gemini_model=state.get("gemini_model"),
    )
    try:
        response = llm.invoke(prompt)
        text = normalize_llm_text(response.content)
    except Exception as e:
        text = "BUYER_SCORE: 70\nSELLER_SCORE: 65\nEFFICIENCY_SCORE: 75\nLESSON_1: Anchor low early.\nLESSON_2: Use market data as leverage.\nLESSON_3: Finance manager adds deal velocity.\nSUMMARY: Deal completed within typical negotiation parameters."
    
    def safe_score(field):
        val = parse_field(text, field)
        try:
            return float(val.split()[0])
        except:
            return 70.0
    
    lessons = [
        parse_field(text, "LESSON_1"),
        parse_field(text, "LESSON_2"),
        parse_field(text, "LESSON_3"),
    ]
    lessons = [l for l in lessons if l]
    
    summary = parse_field(text, "SUMMARY") or "Negotiation completed."
    
    fairness = evaluate_offer_fairness(
        state.get("final_price", 0),
        vehicle["msrp"],
        vehicle["dealer_cost"],
        state["market_avg_price"]
    )
    
    return {
        **state,
        "buyer_satisfaction_score": safe_score("BUYER_SCORE"),
        "seller_satisfaction_score": safe_score("SELLER_SCORE"),
        "lessons_learned": lessons,
        "negotiation_summary": summary,
    }


# ─── Routing Logic ────────────────────────────────────────────────────────────

def route_after_seller(state: GraphState) -> str:
    if state.get("deal_reached"):
        return "judge"
    if state["phase"] == NegotiationPhase.DEAD:
        return "judge"
    if state.get("needs_finance_input"):
        return "finance"
    if state["round_number"] >= state["max_rounds"]:
        return "judge"
    return "buyer"


def route_after_deal_check(state: GraphState) -> str:
    if state.get("deal_reached") or state["phase"] == NegotiationPhase.DEAD:
        return "judge"
    return "seller"


def route_after_finance(state: GraphState) -> str:
    return "deal_check"


# ─── Build LangGraph ──────────────────────────────────────────────────────────

def build_negotiation_graph():
    workflow = StateGraph(GraphState)
    
    # Add all nodes
    workflow.add_node("setup", setup_node)
    workflow.add_node("buyer", buyer_agent_node)
    workflow.add_node("seller", seller_agent_node)
    workflow.add_node("finance", finance_agent_node)
    workflow.add_node("deal_check", deal_checker_node)
    workflow.add_node("judge", judge_agent_node)
    
    # Entry point
    workflow.set_entry_point("setup")
    
    # Edges
    workflow.add_edge("setup", "buyer")
    workflow.add_edge("buyer", "seller")
    
    workflow.add_conditional_edges(
        "seller",
        route_after_seller,
        {
            "buyer": "buyer",
            "finance": "finance",
            "judge": "judge",
        }
    )
    
    workflow.add_conditional_edges(
        "finance",
        route_after_finance,
        {"deal_check": "deal_check"}
    )
    
    workflow.add_conditional_edges(
        "deal_check",
        route_after_deal_check,
        {
            "judge": "judge",
            "seller": "seller",
        }
    )
    
    workflow.add_edge("judge", END)
    
    # Memory: checkpointing for human-in-the-loop support
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# ─── Run Negotiation ──────────────────────────────────────────────────────────

def run_negotiation(
    vehicle: dict,
    customer: dict,
    buyer_strategy: str = "value_seeker",
    seller_strategy: str = "margin_protector",
    finance_strategy: str = "payment_focuser",
    thread_id: str = "deal-001",
    max_rounds: int = 8,
    llm_provider: str = "auto",
    gemini_model: Optional[str] = None,
) -> dict:
    """Run a full negotiation simulation. Returns final state."""
    
    graph = build_negotiation_graph()
    
    initial_state = {
        "vehicle": vehicle,
        "customer": customer,
        "llm_provider": llm_provider,
        "gemini_model": gemini_model,
        "market_avg_price": 0.0,
        "incentives_available": 0.0,
        "market_days_supply": 30,
        "phase": NegotiationPhase.OPENING,
        "round_number": 0,
        "max_rounds": max_rounds,
        "current_offer": None,
        "offer_history": [],
        "messages": [],
        "buyer_strategy": buyer_strategy,
        "seller_strategy": seller_strategy,
        "finance_strategy": finance_strategy,
        "deal_reached": False,
        "final_price": None,
        "final_monthly": None,
        "dealer_margin_pct": None,
        "negotiation_summary": "",
        "buyer_satisfaction_score": None,
        "seller_satisfaction_score": None,
        "lessons_learned": [],
        "needs_finance_input": False,
        "stalemate_count": 0,
        "error": None,
    }
    
    config = {"configurable": {"thread_id": thread_id}}
    final_state = graph.invoke(initial_state, config=config)
    return final_state
