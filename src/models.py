"""
models.py — Pydantic schemas for AutoDeal Negotiator
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from enum import Enum


class NegotiationPhase(str, Enum):
    OPENING = "opening"
    EXPLORATION = "exploration"
    BARGAINING = "bargaining"
    CLOSING = "closing"
    DEAD = "dead"
    DEAL_DONE = "deal_done"


class AgentRole(str, Enum):
    BUYER = "buyer"
    SELLER = "seller"
    FINANCE = "finance"


class VehicleProfile(BaseModel):
    vin: str
    make: str
    model: str
    year: int
    trim: str
    color: str
    mileage: int
    msrp: float
    dealer_cost: float
    days_on_lot: int
    features: List[str]
    condition: str
    stock_id: str


class CustomerProfile(BaseModel):
    name: str
    budget_max: float
    budget_monthly: Optional[float] = None
    credit_score: int
    trade_in_value: float = 0.0
    down_payment: float = 0.0
    financing_preference: Literal["cash", "finance", "lease"] = "finance"
    urgency: Literal["low", "medium", "high"] = "medium"
    competing_offers: List[float] = []
    desired_vehicle: str = ""
    pain_points: List[str] = []


class NegotiationOffer(BaseModel):
    round_number: int
    offered_by: AgentRole
    vehicle_price: float
    trade_in_allowance: float = 0.0
    financing_rate: Optional[float] = None
    financing_term: Optional[int] = None
    monthly_payment: Optional[float] = None
    incentives_applied: float = 0.0
    add_ons_included: List[str] = []
    notes: str = ""


class AgentMessage(BaseModel):
    role: AgentRole
    content: str
    round_number: int
    offer: Optional[NegotiationOffer] = None


class NegotiationState(BaseModel):
    """Full LangGraph state object"""
    # Core context
    vehicle: Optional[VehicleProfile] = None
    customer: Optional[CustomerProfile] = None
    
    # Market intelligence
    market_avg_price: float = 0.0
    incentives_available: float = 0.0
    market_days_supply: int = 30
    
    # Negotiation tracking
    phase: NegotiationPhase = NegotiationPhase.OPENING
    round_number: int = 0
    max_rounds: int = 8
    
    # Agent offers & messages
    current_offer: Optional[NegotiationOffer] = None
    offer_history: List[NegotiationOffer] = []
    messages: List[AgentMessage] = []
    
    # Agent strategies
    buyer_strategy: str = "value_seeker"
    seller_strategy: str = "margin_protector"
    finance_strategy: str = "payment_focuser"
    
    # Outcome tracking
    deal_reached: bool = False
    final_price: Optional[float] = None
    final_monthly: Optional[float] = None
    dealer_margin_pct: Optional[float] = None
    negotiation_summary: str = ""
    
    # Self-improvement
    buyer_satisfaction_score: Optional[float] = None
    seller_satisfaction_score: Optional[float] = None
    lessons_learned: List[str] = []
    
    # Control flow
    needs_finance_input: bool = False
    stalemate_count: int = 0
    error: Optional[str] = None
