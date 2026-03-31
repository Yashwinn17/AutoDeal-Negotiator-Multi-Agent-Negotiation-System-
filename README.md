# 🤝 AutoDeal Negotiator

**Week 2 Capstone | Day 14 | 84-Day Agentic AI Engineer Blueprint**

> An AI-powered multi-agent negotiation system for automotive dealerships — combining RAG, memory, multi-agent architecture, branching strategies, and a self-improvement loop in a single LangGraph system.

---

## 🎯 Problem Statement

Car dealerships lose margin daily due to **inconsistent negotiation**. Salespeople have varying skill levels, market knowledge, and emotional discipline. This leads to:
- Giving away margin on easy closes
- Losing deals that could have been saved with better financing structure
- No institutional learning from past negotiations

**AutoDeal Negotiator** standardizes and optimizes the entire negotiation process using three specialized AI agents that operate autonomously.

---

## 🏗️ Architecture

```
Customer Profile + Vehicle Selection
            │
            ▼
    ┌───────────────┐
    │  Setup Node   │  ← RAG (FAISS inventory search)
    │  Market Intel │  ← Pricing tools + market data
    └──────┬────────┘
           │
           ▼
    ┌───────────────┐
    │  BUYER AGENT  │  ← Anchors low, uses market leverage
    │  (LLM)        │  ← Competing offers, urgency signals
    └──────┬────────┘
           │
           ▼
    ┌───────────────┐     stalemate or     ┌─────────────────┐
    │  SELLER AGENT │ ──── round 4+ ──────►│  FINANCE AGENT  │
    │  (LLM)        │                      │  (LLM)          │
    └──────┬────────┘                      │  Rate + F&I     │
           │                               └────────┬────────┘
           │◄──────── gap > 1% ──────────────────────┘
           │
    ┌──────▼────────┐
    │  DEAL CHECKER │  ← gap < 1% MSRP → close at midpoint
    └──────┬────────┘
           │
    ┌──────▼────────┐
    │  JUDGE AGENT  │  ← Self-improvement: scores + lessons
    └───────────────┘
```

### LangGraph Patterns Used
| Pattern | Implementation |
|---------|----------------|
| **StateGraph** | Full negotiation state machine |
| **Conditional Edges** | Dynamic routing (buyer→seller→finance or judge) |
| **Memory (Checkpointer)** | MemorySaver for human-in-the-loop support |
| **RAG** | FAISS vector search over dealership inventory |
| **Multi-Agent** | 3 specialized LLMs with different roles/temps |
| **Self-Improvement Loop** | Judge agent evaluates and extracts lessons |
| **Tool Integration** | Pricing tools, finance calculators, margin analysis |

---

## 🤖 The Three Agents

### 👤 Buyer Agent
- Anchors aggressively below market average
- Uses competing offers and days-on-lot as leverage
- Moves up gradually (~35% gap concession per round)
- Strategy variants: `value_seeker`, `payment_focused`, `cash_buyer`, `urgency_player`
- LLM: `mistral:7b` (temp: 0.5) — creative, human-like

### 🏢 Seller Agent  
- Starts at MSRP, protects hard floor (dealer cost + 2%)
- Slow to concede (~28% gap per round)
- Triggers Finance Manager at round 4+
- Strategy variants: `margin_protector`, `volume_closer`, `payment_shifter`, `feature_seller`
- LLM: `llama3.1:8b` (temp: 0.2) — strategic, consistent

### 💰 Finance Manager
- Enters when price gap narrows
- Structures APR (buy rate + spread within legal limits)
- Recommends F&I products (warranty, GAP, protection)
- Shifts conversation to monthly payment
- LLM: `qwen2.5:7b` (temp: 0.1) — precise, deterministic

### ⚖️ Judge Agent
- Evaluates completed negotiation (0-100 scores)
- Extracts 3 actionable lessons learned
- Provides buyer/seller/efficiency scores
- Enables self-improvement across sessions

---

## 📦 Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph (StateGraph + MemorySaver) |
| LLM Primary | Ollama (llama3.1:8b, qwen2.5:7b, mistral:7b) |
| LLM Fallback | Google Gemini 3.1 Flash Lite Preview (free tier) |
| RAG Embeddings | nomic-embed-text via Ollama |
| Vector Store | FAISS (in-memory) |
| UI | Streamlit |
| Data Models | Pydantic v2 |
| Budget | $0 |

---

## 🚀 Quick Start

### 1. Prerequisites
```bash
# Ollama running with required models
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull mistral:7b
ollama pull nomic-embed-text
```

### 2. Install
```bash
pip install -r requirements.txt
```

### 3. Environment (optional — Gemini fallback)
```bash
cp .env.example .env
# Add GOOGLE_API_KEY for Gemini fallback
# Optional: set GEMINI_MODEL=gemini-3.1-flash-lite-preview
```

### 4. Run
```bash
streamlit run app.py
```

---

## 📁 Folder Structure

```
autodeal-negotiator/
├── src/
│   ├── models.py          # Pydantic schemas (NegotiationState, all models)
│   ├── llm_provider.py    # LLM factory (Ollama + Gemini, per-agent config)
│   ├── tools.py           # RAG retrieval + pricing tools
│   ├── prompts.py         # All agent system prompts
│   └── agent.py           # LangGraph graph definition + all nodes
├── data/
│   ├── inventory.json     # Vehicle inventory (5 vehicles)
│   └── market_pricing.json # Market data + finance rates
├── tests/
│   └── test_tools.py      # Unit tests for pricing tools
├── app.py                 # Streamlit UI
├── requirements.txt
└── README.md
```

---

## 💡 Key Engineering Decisions

1. **Hard floor enforcement in seller node** — Never go below dealer cost regardless of LLM output. Business logic overrides AI.

2. **Graduated concession math** — Each agent moves ~28-35% of the remaining gap per round, creating realistic negotiation dynamics without overshooting.

3. **Finance agent timing** — Finance enters at round 4+ when price gap is narrowing, mirroring real dealership workflow (agree on price first, then structure deal).

4. **Model-per-agent strategy** — Different temperature configs per agent role: Finance at 0.1 (precise), Seller at 0.2 (strategic), Buyer at 0.5 (human-like).

5. **Judge as system memory** — Lessons extracted per deal can be fed back into future system prompts, enabling continuous improvement.

---

## 🔮 Week 3 Extension Ideas

- [ ] Persistent lesson memory (ChromaDB) across negotiation sessions
- [ ] Real-time human-in-the-loop (pause at round 4 for manager approval)
- [ ] Lease vs. finance vs. cash comparative scenarios
- [ ] Multi-vehicle comparison negotiation
- [ ] CRM integration (write deal outcome to Salesforce)

---

## 📊 Business Impact

This system addresses a real problem: dealerships lose **$400-$1,200 per vehicle** in unnecessary margin giveaways due to inconsistent negotiation. A standardized AI system:
- Sets consistent floor prices
- Ensures market intelligence is always referenced
- Captures and reuses lessons from every deal
- Optimizes F&I attachment rates

---

*Part of the 84-Day Agentic AI Engineer Blueprint by Yashwin Vasanth Srinivasan*  
*GitHub: Yashwinn17 | LinkedIn: linkedin.com/in/yashwin-vasanth*
