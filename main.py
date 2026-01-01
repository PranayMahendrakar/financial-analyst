#!/usr/bin/env python3
"""
Financial Market Analyst - Llama-Based Financial AI
Analyzes financial news and predicts potential market impacts
Author: Pranay M
"""

import ollama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, IntPrompt
from rich.markdown import Markdown
import json
from datetime import datetime

console = Console()

MARKET_SECTORS = {
    1: "Technology", 2: "Healthcare", 3: "Finance", 4: "Energy",
    5: "Consumer Goods", 6: "Industrial", 7: "Real Estate",
    8: "Utilities", 9: "Materials", 10: "Communications"
}

ANALYSIS_TYPES = ["sentiment", "impact", "trend", "risk", "opportunity"]

class FinancialMarketAnalyst:
    def __init__(self, model: str = "llama3.2"):
        self.model = model
        self.watchlist = []
        self.analysis_history = []
    
    def analyze_news(self, news_text: str) -> dict:
        prompt = f"""Analyze this financial news for market impact.

News:
{news_text}

Return JSON:
{{
    "headline_summary": "brief summary",
    "sentiment": {{
        "overall": "bullish/bearish/neutral",
        "confidence": 85,
        "reasoning": "why this sentiment"
    }},
    "affected_sectors": [
        {{
            "sector": "sector name",
            "impact": "positive/negative/neutral",
            "magnitude": "high/medium/low"
        }}
    ],
    "affected_stocks": [
        {{
            "ticker": "SYMBOL",
            "company": "company name",
            "expected_impact": "up/down/neutral",
            "reasoning": "why affected"
        }}
    ],
    "market_implications": {{
        "short_term": "1-7 days outlook",
        "medium_term": "1-3 months outlook",
        "long_term": "6+ months outlook"
    }},
    "key_metrics_to_watch": ["metrics"],
    "risk_factors": ["potential risks"],
    "opportunities": ["potential opportunities"],
    "confidence_score": 75
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        result = self._parse_json(response['message']['content'])
        self.analysis_history.append({"timestamp": datetime.now().isoformat(), "analysis": result})
        return result
    
    def analyze_earnings(self, company: str, earnings_data: str) -> dict:
        prompt = f"""Analyze earnings report for {company}.

Earnings Data:
{earnings_data}

Return JSON:
{{
    "company": "{company}",
    "earnings_summary": {{
        "eps_actual": "reported EPS",
        "eps_expected": "consensus estimate",
        "beat_miss": "beat/miss/inline",
        "revenue_actual": "reported revenue",
        "revenue_expected": "estimate"
    }},
    "key_highlights": ["positive highlights"],
    "concerns": ["negative points"],
    "guidance": {{
        "direction": "raised/lowered/maintained",
        "details": "guidance specifics"
    }},
    "stock_impact_prediction": {{
        "direction": "up/down/flat",
        "magnitude": "percentage range",
        "confidence": 70
    }},
    "peer_comparison": "how this compares to sector",
    "analyst_perspective": "what analysts might think",
    "trading_recommendation": {{
        "action": "buy/hold/sell",
        "reasoning": "why",
        "risk_level": "high/medium/low"
    }}
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def sector_analysis(self, sector: str) -> dict:
        prompt = f"""Provide comprehensive sector analysis for: {sector}

Return JSON:
{{
    "sector": "{sector}",
    "current_outlook": "bullish/bearish/neutral",
    "key_drivers": ["what's driving the sector"],
    "headwinds": ["challenges facing sector"],
    "tailwinds": ["positive factors"],
    "top_performers": [
        {{
            "company": "name",
            "ticker": "SYMBOL",
            "why_outperforming": "reason"
        }}
    ],
    "underperformers": [
        {{
            "company": "name",
            "ticker": "SYMBOL",
            "why_underperforming": "reason"
        }}
    ],
    "key_metrics": {{
        "average_pe": "sector P/E",
        "growth_rate": "expected growth",
        "dividend_yield": "average yield"
    }},
    "upcoming_catalysts": ["events to watch"],
    "risks": ["sector-specific risks"],
    "investment_thesis": "overall investment case"
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def macro_analysis(self, indicators: str) -> dict:
        prompt = f"""Analyze macroeconomic indicators and market impact.

Indicators:
{indicators}

Return JSON:
{{
    "economic_outlook": "expansion/contraction/stable",
    "indicator_analysis": [
        {{
            "indicator": "indicator name",
            "current_value": "value",
            "trend": "improving/declining/stable",
            "market_impact": "how it affects markets"
        }}
    ],
    "fed_policy_implications": {{
        "rate_outlook": "hike/cut/hold",
        "timing": "expected timing",
        "market_reaction": "expected reaction"
    }},
    "inflation_assessment": {{
        "current_state": "hot/cooling/stable",
        "trajectory": "rising/falling/stable",
        "impact": "market implications"
    }},
    "sector_rotations": [
        {{
            "from_sector": "sector losing favor",
            "to_sector": "sector gaining favor",
            "reason": "why rotating"
        }}
    ],
    "asset_allocation_suggestion": {{
        "equities": "percentage",
        "bonds": "percentage",
        "cash": "percentage",
        "alternatives": "percentage"
    }},
    "risk_assessment": "overall market risk level"
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def technical_analysis(self, stock: str, price_data: str) -> dict:
        prompt = f"""Provide technical analysis for {stock}.

Price Data/Description:
{price_data}

Return JSON:
{{
    "stock": "{stock}",
    "trend": {{
        "short_term": "bullish/bearish/neutral",
        "medium_term": "bullish/bearish/neutral",
        "long_term": "bullish/bearish/neutral"
    }},
    "support_levels": ["price levels"],
    "resistance_levels": ["price levels"],
    "key_indicators": {{
        "rsi": {{
            "value": "estimated",
            "signal": "overbought/oversold/neutral"
        }},
        "macd": {{
            "signal": "bullish/bearish crossover"
        }},
        "moving_averages": {{
            "50_day": "above/below price",
            "200_day": "above/below price",
            "golden_cross": true
        }}
    }},
    "chart_patterns": ["identified patterns"],
    "volume_analysis": "volume trend assessment",
    "price_targets": {{
        "bullish_target": "price",
        "bearish_target": "price",
        "base_case": "price"
    }},
    "trade_setup": {{
        "entry": "suggested entry",
        "stop_loss": "stop loss level",
        "take_profit": "profit target"
    }}
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def risk_assessment(self, portfolio: str) -> dict:
        prompt = f"""Assess portfolio risk.

Portfolio:
{portfolio}

Return JSON:
{{
    "risk_score": 65,
    "risk_level": "moderate",
    "concentration_risk": {{
        "sector_concentration": ["overweight sectors"],
        "stock_concentration": ["overweight positions"],
        "recommendation": "diversification advice"
    }},
    "correlation_analysis": "how correlated positions are",
    "volatility_assessment": {{
        "portfolio_beta": "estimated beta",
        "high_volatility_positions": ["volatile stocks"]
    }},
    "downside_scenarios": [
        {{
            "scenario": "scenario name",
            "probability": "likelihood",
            "estimated_loss": "percentage"
        }}
    ],
    "hedging_suggestions": [
        {{
            "strategy": "hedge approach",
            "instruments": ["what to use"],
            "cost": "estimated cost"
        }}
    ],
    "rebalancing_recommendations": ["suggested changes"]
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def generate_report(self, topic: str, data: str) -> str:
        prompt = f"""Generate a professional financial analysis report.

Topic: {topic}
Data/Context:
{data}

Create a comprehensive report including:
1. Executive Summary
2. Market Context
3. Detailed Analysis
4. Risk Factors
5. Recommendations
6. Conclusion

Use professional financial writing style."""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return response['message']['content']
    
    def compare_investments(self, investments: list) -> dict:
        prompt = f"""Compare these investment options: {investments}

Return JSON:
{{
    "comparison_matrix": [
        {{
            "investment": "name",
            "risk_level": "high/medium/low",
            "return_potential": "high/medium/low",
            "liquidity": "high/medium/low",
            "time_horizon": "short/medium/long",
            "pros": ["advantages"],
            "cons": ["disadvantages"]
        }}
    ],
    "best_for_growth": "which investment",
    "best_for_income": "which investment",
    "best_for_safety": "which investment",
    "recommendation": {{
        "aggressive_investor": "recommendation",
        "moderate_investor": "recommendation",
        "conservative_investor": "recommendation"
    }},
    "ranking": ["ranked by overall attractiveness"]
}}"""

        response = ollama.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return self._parse_json(response['message']['content'])
    
    def _parse_json(self, content: str) -> dict:
        try:
            start = content.find('{')
            end = content.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(content[start:end])
        except:
            pass
        return {"raw_response": content}


def display_menu():
    table = Table(title="📈 Financial Market Analyst", show_header=True)
    table.add_column("Option", style="cyan", width=6)
    table.add_column("Feature", style="green")
    table.add_column("Description", style="white")
    
    table.add_row("1", "Analyze News", "Analyze financial news impact")
    table.add_row("2", "Earnings Analysis", "Analyze earnings reports")
    table.add_row("3", "Sector Analysis", "Deep dive into sector")
    table.add_row("4", "Macro Analysis", "Analyze economic indicators")
    table.add_row("5", "Technical Analysis", "Chart and price analysis")
    table.add_row("6", "Risk Assessment", "Portfolio risk analysis")
    table.add_row("7", "Compare Investments", "Compare options")
    table.add_row("8", "Generate Report", "Create analysis report")
    table.add_row("0", "Exit", "Close application")
    
    console.print(table)


def main():
    console.print(Panel.fit(
        "[bold blue]📈 Financial Market Analyst[/bold blue]\n"
        "[green]AI-Powered Market Analysis & Predictions[/green]\n"
        "[dim]Author: Pranay M[/dim]",
        border_style="blue"
    ))
    
    analyst = FinancialMarketAnalyst()
    
    while True:
        display_menu()
        choice = Prompt.ask("\n[cyan]Select option[/cyan]", default="0")
        
        if choice == "0":
            console.print("[yellow]Goodbye! Happy investing! 📈[/yellow]")
            break
        
        with console.status("[bold green]Analyzing..."):
            if choice == "1":
                console.print("[dim]Paste financial news (end with 'EOF'):[/dim]")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "EOF":
                        break
                    lines.append(line)
                result = analyst.analyze_news("\n".join(lines))
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="📰 News Analysis"))
            
            elif choice == "2":
                company = Prompt.ask("Company name/ticker")
                console.print("[dim]Paste earnings data (end with 'EOF'):[/dim]")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "EOF":
                        break
                    lines.append(line)
                result = analyst.analyze_earnings(company, "\n".join(lines))
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="💰 Earnings Analysis"))
            
            elif choice == "3":
                console.print("\n[bold]Sectors:[/bold]")
                for sid, name in MARKET_SECTORS.items():
                    console.print(f"  {sid}: {name}")
                sector = MARKET_SECTORS.get(IntPrompt.ask("Sector", default=1), "Technology")
                result = analyst.sector_analysis(sector)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="🏭 Sector Analysis"))
            
            elif choice == "4":
                console.print("[dim]Paste economic indicators (end with 'EOF'):[/dim]")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "EOF":
                        break
                    lines.append(line)
                result = analyst.macro_analysis("\n".join(lines))
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="🌍 Macro Analysis"))
            
            elif choice == "5":
                stock = Prompt.ask("Stock ticker")
                price_data = Prompt.ask("Price description/data")
                result = analyst.technical_analysis(stock, price_data)
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="📊 Technical Analysis"))
            
            elif choice == "6":
                console.print("[dim]Describe portfolio (end with 'EOF'):[/dim]")
                lines = []
                while True:
                    line = input()
                    if line.strip() == "EOF":
                        break
                    lines.append(line)
                result = analyst.risk_assessment("\n".join(lines))
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="⚠️ Risk Assessment"))
            
            elif choice == "7":
                investments = Prompt.ask("Investments to compare (comma-separated)").split(",")
                result = analyst.compare_investments([i.strip() for i in investments])
                console.print(Panel(Markdown(f"```json\n{json.dumps(result, indent=2)}\n```"),
                                   title="⚖️ Comparison"))
            
            elif choice == "8":
                topic = Prompt.ask("Report topic")
                data = Prompt.ask("Key data/context")
                report = analyst.generate_report(topic, data)
                console.print(Panel(Markdown(report), title="📋 Analysis Report"))
        
        console.print("\n" + "="*50)


if __name__ == "__main__":
    main()
