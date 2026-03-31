"""
app.py — AutoDeal Negotiator Streamlit UI
Week 2 Capstone | Day 14 | Agentic AI Engineer Blueprint
"""
import os
import streamlit as st
import json
import time
from pathlib import Path
from src.agent import run_negotiation
from src.tools import (
    load_inventory, calculate_monthly_payment, get_finance_rate,
    get_floor_price, evaluate_offer_fairness
)
from src.models import AgentRole

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
HAS_GOOGLE_API_KEY = bool(os.getenv("GOOGLE_API_KEY"))

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoDeal Negotiator",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    :root {
        --bg: #0d0f14;
        --card: #161920;
        --border: #252830;
        --accent: #00d4aa;
        --accent2: #ff6b35;
        --text: #e8eaf0;
        --muted: #7a7f8e;
    }
    
    .stApp { background: var(--bg); color: var(--text); }
    
    .agent-bubble {
        padding: 14px 18px;
        border-radius: 12px;
        margin: 8px 0;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.92rem;
        line-height: 1.5;
        border-left: 3px solid;
        animation: fadeIn 0.4s ease;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
    
    .buyer-bubble  { background: #0a1a2a; border-color: #4d9fff; color: #c8e0ff; }
    .seller-bubble { background: #1a0a0a; border-color: #ff5555; color: #ffc8c8; }
    .finance-bubble{ background: #0a1a0a; border-color: var(--accent); color: #c8ffe8; }
    
    .metric-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-family: 'Space Grotesk', sans-serif;
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--accent);
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-card .label {
        font-size: 0.78rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 4px;
    }
    
    .phase-badge {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .phase-opening    { background: #1a2030; color: #7aabff; }
    .phase-bargaining { background: #2a1500; color: #ffa040; }
    .phase-closing    { background: #001a15; color: var(--accent); }
    .phase-dead       { background: #2a0000; color: #ff4040; }
    .phase-done       { background: #001a15; color: #00ff88; }
    
    .offer-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 0;
        border-bottom: 1px solid var(--border);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }
    
    .vehicle-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 12px;
    }
    .vehicle-title { font-size: 1.1rem; font-weight: 700; color: var(--text); }
    .vehicle-meta  { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
    
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }
    
    div[data-testid="stSidebar"] {
        background: #0a0c10;
        border-right: 1px solid var(--border);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa, #00a87e);
        color: #000;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 0.95rem;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #00e8bc, #00c491);
        transform: translateY(-1px);
    }
    
    .lesson-item {
        background: #0a1510;
        border-left: 3px solid var(--accent);
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
        font-size: 0.88rem;
        color: #b0d4c8;
    }
    
    .winner-banner {
        background: linear-gradient(135deg, #001a15, #002a20);
        border: 1px solid var(--accent);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .dead-banner {
        background: linear-gradient(135deg, #1a0000, #2a0000);
        border: 1px solid #ff4040;
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Header ───────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_title:
    st.markdown("# 🤝 AutoDeal Negotiator")
    st.markdown("<p style='color:#7a7f8e;font-family:Space Grotesk;margin-top:-8px;'>Week 2 Capstone · Multi-Agent Negotiation System · Day 14</p>", unsafe_allow_html=True)

st.divider()

# ─── Load Inventory ───────────────────────────────────────────────────────────
inventory = load_inventory()
vehicle_options = {
    f"{v['year']} {v['make']} {v['model']} {v['trim']} ({v['stock_id']}) — ${v['msrp']:,.0f}": v
    for v in inventory
}

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🚗 Vehicle Selection")
    selected_label = st.selectbox("Inventory", list(vehicle_options.keys()))
    vehicle = vehicle_options[selected_label]
    
    st.markdown(f"""
    <div class="vehicle-card">
        <div class="vehicle-title">{vehicle['year']} {vehicle['make']} {vehicle['model']}</div>
        <div class="vehicle-meta">{vehicle['trim']} · {vehicle['color']} · {vehicle['condition']}</div>
        <div style="margin-top:12px;">
            <div class="offer-row"><span>MSRP</span><span style="color:#4d9fff">${vehicle['msrp']:,.0f}</span></div>
            <div class="offer-row"><span>Days on Lot</span><span style="color:{'#ff8040' if vehicle['days_on_lot'] > 30 else '#00d4aa'}">{vehicle['days_on_lot']} days</span></div>
            <div class="offer-row"><span>Mileage</span><span>{vehicle['mileage']:,} mi</span></div>
        </div>
        <div style="margin-top:10px;font-size:0.78rem;color:#7a7f8e;">
            {"✅ " + " · ".join(vehicle['features'][:3])}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 👤 Customer Profile")
    customer_name = st.text_input("Name", "Alex Chen")
    budget_max = st.number_input("Max Budget ($)", value=35000, step=500)
    budget_monthly = st.number_input("Monthly Target ($/mo)", value=550, step=25)
    credit_score = st.slider("Credit Score", 550, 850, 720)
    down_payment = st.number_input("Down Payment ($)", value=3000, step=500)
    trade_in_value = st.number_input("Trade-in Value ($)", value=0, step=500)
    financing_pref = st.selectbox("Financing Preference", ["finance", "cash", "lease"])
    urgency = st.select_slider("Urgency", ["low", "medium", "high"], value="medium")
    
    competing_offer = st.number_input("Competing Offer (0 = none)", value=0, step=500)
    competing_offers = [competing_offer] if competing_offer > 0 else []
    
    st.markdown("### 🎭 Agent Strategies")
    buyer_strategy = st.selectbox("Buyer Strategy", [
        "value_seeker", "payment_focused", "cash_buyer", "urgency_player"
    ])
    seller_strategy = st.selectbox("Seller Strategy", [
        "margin_protector", "volume_closer", "payment_shifter", "feature_seller"
    ])
    finance_strategy = st.selectbox("Finance Strategy", [
        "payment_focuser", "rate_maximizer", "product_pusher"
    ])
    
    max_rounds = st.slider("Max Rounds", 4, 12, 8)
    
    st.markdown("### LLM Settings")
    llm_provider = st.selectbox(
        "LLM Provider",
        ["auto", "ollama", "gemini"],
        help="Auto uses Gemini when GOOGLE_API_KEY is set, otherwise Ollama.",
    )
    gemini_model = st.text_input(
        "Gemini Model",
        value=DEFAULT_GEMINI_MODEL,
        disabled=llm_provider == "ollama",
        help="Used when provider is Gemini, or Auto with a Google API key.",
    )
    if not HAS_GOOGLE_API_KEY:
        st.caption("No GOOGLE_API_KEY detected. Gemini settings will be ignored unless you add one.")
    
    st.divider()
    run_button = st.button("🚀 Start Negotiation", use_container_width=True)


# ─── Main Content ─────────────────────────────────────────────────────────────

if "result" not in st.session_state:
    st.session_state.result = None

if run_button:
    customer = {
        "name": customer_name,
        "budget_max": budget_max,
        "budget_monthly": budget_monthly,
        "credit_score": credit_score,
        "down_payment": down_payment,
        "trade_in_value": trade_in_value,
        "financing_preference": financing_pref,
        "urgency": urgency,
        "competing_offers": competing_offers,
        "pain_points": ["monthly payment sensitivity", "wants best market price"],
        "desired_vehicle": f"{vehicle['year']} {vehicle['make']} {vehicle['model']}",
    }
    
    with st.spinner("⚡ Negotiation agents activated..."):
        progress = st.progress(0, text="Setting up market intelligence...")
        time.sleep(0.5)
        progress.progress(15, text="Buyer agent analyzing position...")
        
        result = run_negotiation(
            vehicle=vehicle,
            customer=customer,
            buyer_strategy=buyer_strategy,
            seller_strategy=seller_strategy,
            finance_strategy=finance_strategy,
            thread_id=f"deal-{int(time.time())}",
            max_rounds=max_rounds,
            llm_provider=llm_provider,
            gemini_model=gemini_model.strip() or DEFAULT_GEMINI_MODEL,
        )
        
        progress.progress(100, text="Negotiation complete!")
        time.sleep(0.3)
        progress.empty()
        
        st.session_state.result = result


# ─── Display Results ──────────────────────────────────────────────────────────

if st.session_state.result:
    r = st.session_state.result
    
    # Deal outcome banner
    if r.get("deal_reached"):
        floor = get_floor_price(vehicle)
        fairness = evaluate_offer_fairness(
            r["final_price"], vehicle["msrp"], vehicle["dealer_cost"], r["market_avg_price"]
        )
        savings = vehicle["msrp"] - r["final_price"]
        
        st.markdown(f"""
        <div class="winner-banner">
            <div style="font-size:2.2rem;margin-bottom:8px;">🎉</div>
            <div style="font-size:1.4rem;font-weight:700;color:#00ff88;font-family:Space Grotesk;">DEAL CLOSED</div>
            <div style="font-size:2.8rem;font-weight:700;color:#00d4aa;font-family:JetBrains Mono;margin:8px 0;">
                ${r['final_price']:,.0f}
            </div>
            <div style="color:#7a7f8e;font-size:0.9rem;">
                {fairness['assessment']} · Buyer saved ${savings:,.0f} from MSRP
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        c1, c2, c3, c4, c5 = st.columns(5)
        metrics = [
            (c1, f"${r['final_price']:,.0f}", "Final Price"),
            (c2, f"${r.get('final_monthly', 0):,.0f}/mo", "Monthly Payment"),
            (c3, f"{r.get('dealer_margin_pct', 0):.1f}%", "Dealer Margin"),
            (c4, f"{r.get('buyer_satisfaction_score', 0):.0f}/100", "Buyer Score"),
            (c5, f"{r.get('seller_satisfaction_score', 0):.0f}/100", "Seller Score"),
        ]
        for col, val, label in metrics:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value">{val}</div>
                    <div class="label">{label}</div>
                </div>
                """, unsafe_allow_html=True)
    
    else:
        st.markdown("""
        <div class="dead-banner">
            <div style="font-size:2rem;">💔</div>
            <div style="font-size:1.3rem;font-weight:700;color:#ff4040;font-family:Space Grotesk;">NO DEAL REACHED</div>
            <div style="color:#aa6060;font-size:0.9rem;margin-top:6px;">Agents could not bridge the gap within the round limit.</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["💬 Negotiation Transcript", "📊 Offer Timeline", "🧠 AI Insights"])
    
    with tab1:
        st.markdown("#### Live Negotiation Feed")
        messages = r.get("messages", [])
        if not messages:
            st.info("No messages recorded.")
        
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            rnd = msg.get("round_number", 0)
            offer = msg.get("offer")
            
            role_config = {
                AgentRole.BUYER:   ("buyer-bubble",   "👤 BUYER",   "Alex Chen"),
                AgentRole.SELLER:  ("seller-bubble",  "🏢 SELLER",  "Dealer"),
                AgentRole.FINANCE: ("finance-bubble", "💰 FINANCE", "Finance Manager"),
            }
            css, role_label, name = role_config.get(role, ("buyer-bubble", role.upper(), role))
            
            price_line = ""
            if offer:
                price_line = f"<div style='margin-top:8px;font-family:JetBrains Mono;font-size:0.8rem;opacity:0.7;'>Offer: ${offer.get('vehicle_price', 0):,.0f}</div>"
            
            st.markdown(f"""
            <div class="agent-bubble {css}">
                <div style="font-size:0.72rem;font-weight:700;opacity:0.6;margin-bottom:6px;text-transform:uppercase;letter-spacing:0.1em;">
                    Round {rnd} · {role_label}
                </div>
                {content}
                {price_line}
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("#### Offer Price Timeline")
        offers = r.get("offer_history", [])
        
        if offers:
            # Build timeline table
            rows = []
            for o in offers:
                role = o.get("offered_by", "")
                emoji = {"buyer": "👤", "seller": "🏢", "finance": "💰"}.get(role, "")
                rows.append({
                    "Round": o.get("round_number", 0),
                    "Agent": f"{emoji} {role.title()}",
                    "Offer ($)": f"${o.get('vehicle_price', 0):,.0f}",
                    "Monthly": f"${o.get('monthly_payment', 0):,.0f}/mo" if o.get("monthly_payment") else "—",
                    "Rate": f"{o.get('financing_rate', '')}%" if o.get("financing_rate") else "—",
                })
            
            # Display as styled table
            for row in rows:
                col_r, col_a, col_p, col_m, col_rate = st.columns([1, 2, 2, 2, 1.5])
                col_r.markdown(f"**{row['Round']}**")
                col_a.write(row["Agent"])
                col_p.markdown(f"**{row['Offer ($)']}**")
                col_m.write(row["Monthly"])
                col_rate.write(row["Rate"])
            
            # Summary stats
            st.divider()
            buyer_offers = [o["vehicle_price"] for o in offers if o.get("offered_by") == AgentRole.BUYER]
            seller_offers = [o["vehicle_price"] for o in offers if o.get("offered_by") == AgentRole.SELLER]
            
            if buyer_offers and seller_offers:
                opening_gap = seller_offers[0] - buyer_offers[0]
                closing_gap = abs((seller_offers[-1] if seller_offers else 0) - (buyer_offers[-1] if buyer_offers else 0))
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Opening Gap", f"${opening_gap:,.0f}")
                c2.metric("Closing Gap", f"${closing_gap:,.0f}", delta=f"-${opening_gap - closing_gap:,.0f}")
                c3.metric("Total Rounds", r.get("round_number", 0))
        else:
            st.info("No offer history recorded.")
    
    with tab3:
        st.markdown("#### Market Intelligence Used")
        c1, c2, c3 = st.columns(3)
        c1.metric("Market Avg Price", f"${r.get('market_avg_price', 0):,.0f}")
        c2.metric("Incentives Available", f"${r.get('incentives_available', 0):,.0f}")
        c3.metric("Market Days Supply", f"{r.get('market_days_supply', 0)} days")
        
        st.divider()
        st.markdown("#### 🧠 AI Judge Lessons Learned")
        lessons = r.get("lessons_learned", [])
        if lessons:
            for i, lesson in enumerate(lessons, 1):
                st.markdown(f'<div class="lesson-item">💡 <strong>Lesson {i}:</strong> {lesson}</div>', unsafe_allow_html=True)
        else:
            st.info("No lessons extracted yet.")
        
        if r.get("negotiation_summary"):
            st.divider()
            st.markdown("#### 📝 Deal Summary")
            st.markdown(f"> {r['negotiation_summary']}")
        
        st.divider()
        st.markdown("#### Agent Strategy Used")
        sc1, sc2, sc3 = st.columns(3)
        sc1.info(f"👤 **Buyer:** {r.get('buyer_strategy', 'N/A')}")
        sc2.warning(f"🏢 **Seller:** {r.get('seller_strategy', 'N/A')}")
        sc3.success(f"💰 **Finance:** {r.get('finance_strategy', 'N/A')}")

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:60px 0;color:#7a7f8e;font-family:Space Grotesk;">
        <div style="font-size:3.5rem;margin-bottom:20px;">🤝</div>
        <div style="font-size:1.3rem;font-weight:600;color:#b0b5c0;margin-bottom:12px;">
            Configure your deal in the sidebar
        </div>
        <div style="font-size:0.9rem;max-width:500px;margin:0 auto;line-height:1.7;">
            Select a vehicle from inventory, configure the customer profile and negotiation strategies, 
            then hit <strong style="color:#00d4aa;">Start Negotiation</strong> to watch 3 AI agents 
            (Buyer · Seller · Finance) negotiate in real-time.
        </div>
        <div style="margin-top:32px;display:flex;justify-content:center;gap:24px;flex-wrap:wrap;">
            <div style="background:#161920;border:1px solid #252830;border-radius:10px;padding:16px 24px;">
                <div style="font-size:1.5rem;">📦</div>
                <div style="font-size:0.8rem;margin-top:6px;">RAG Inventory</div>
            </div>
            <div style="background:#161920;border:1px solid #252830;border-radius:10px;padding:16px 24px;">
                <div style="font-size:1.5rem;">🧠</div>
                <div style="font-size:0.8rem;margin-top:6px;">3 AI Agents</div>
            </div>
            <div style="background:#161920;border:1px solid #252830;border-radius:10px;padding:16px 24px;">
                <div style="font-size:1.5rem;">🔁</div>
                <div style="font-size:0.8rem;margin-top:6px;">Self-Improvement Loop</div>
            </div>
            <div style="background:#161920;border:1px solid #252830;border-radius:10px;padding:16px 24px;">
                <div style="font-size:1.5rem;">💰</div>
                <div style="font-size:0.8rem;margin-top:6px;">F&I Optimization</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
