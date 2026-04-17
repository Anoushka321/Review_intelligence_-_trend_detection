"""
dashboard.py
============
Builds an interactive Plotly Dash dashboard for beauty brand intelligence.

WHY PLOTLY DASH?
-----------------
Charlotte Tilbury uses Looker as their BI platform (stated in job spec).
Looker ingests data from BigQuery/CSV exports. Plotly Dash gives us a
self-contained interactive dashboard that:
1. Works immediately without Looker/GCP setup
2. Produces Looker-compatible CSV exports
3. Demonstrates the same analytical thinking a Looker dashboard would

WHAT THE DASHBOARD SHOWS:
---------------------------
Tab 1 — Brand Health Overview
    - Overall sentiment distribution (positive/neutral/negative %)
    - Brand health score over time (rolling 30-day average)
    - Comparison to competitors

Tab 2 — Topic Intelligence
    - Top discovered topics with review counts
    - Topic type classification (Quality Issue, Shade/Inclusivity, etc.)
    - Topics over time (trend chart)

Tab 3 — Quality Alerts
    - Active quality alerts sorted by severity
    - Products with rising negative sentiment
    - Keyword flag details

Tab 4 — Product Deep-Dive
    - Sentiment breakdown per product
    - Sample reviews for selected product
    - Rating distribution

TO RUN:
-------
    python src/visualization/dashboard.py
Then open http://localhost:8050 in your browser

TO EXPORT FOR LOOKER:
---------------------
    from dashboard import export_looker_csvs
    export_looker_csvs("data/processed/looker_exports/")
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Colour palette aligned to Charlotte Tilbury brand aesthetic
CT_COLORS = {
    "positive": "#C8956C",    # Warm terracotta — CT's signature warm tone
    "neutral": "#D4B896",     # Sand
    "negative": "#8B4513",    # Deep brown
    "primary": "#1A1A1A",     # Near-black for text
    "background": "#FAF8F5",  # Cream background
    "accent": "#B8860B",      # Gold accent
    "high_alert": "#CC3333",  # Alert red
    "medium_alert": "#E8A000" # Warning amber
}


def load_data(processed_dir: str = "data/processed") -> dict:
    """Load all processed data files into a dictionary of DataFrames."""
    processed_dir = Path(processed_dir)
    data = {}

    file_map = {
        "reviews": "reviews_with_sentiment.csv",
        "topics": "reviews_with_topics.csv",
        "topic_summary": "topic_summary.csv",
        "brand_scores": "brand_sentiment_scores.csv",
        "product_stats": "product_sentiment_stats.csv",
        "alerts": "quality_alerts.csv",
        "topics_over_time": "topics_over_time.csv",
    }

    for key, filename in file_map.items():
        path = processed_dir / filename
        if path.exists():
            data[key] = pd.read_csv(path)
            logger.info(f"Loaded {key}: {len(data[key]):,} rows")
        else:
            logger.warning(f"File not found: {path}")

    return data


def create_sentiment_donut(df: pd.DataFrame, title: str = "Overall Sentiment") -> go.Figure:
    """
    Create a donut chart showing positive/neutral/negative distribution.

    A donut chart is cleaner than a pie chart for dashboards —
    the centre hole allows for a summary stat (e.g., health score).
    """
    if "sentiment_label" not in df.columns:
        return go.Figure()

    sentiment_counts = df["sentiment_label"].value_counts()
    labels = ["positive", "neutral", "negative"]
    values = [sentiment_counts.get(l, 0) for l in labels]
    colors = [CT_COLORS["positive"], CT_COLORS["neutral"], CT_COLORS["negative"]]

    health_score = ((values[0] - values[2]) / max(sum(values), 1) * 100)

    fig = go.Figure(go.Pie(
        labels=[l.title() for l in labels],
        values=values,
        hole=0.55,
        marker_colors=colors,
        textinfo="label+percent",
        textfont_size=13,
    ))

    fig.update_layout(
        title=dict(text=title, font_size=16, x=0.5),
        annotations=[dict(
            text=f"Health<br><b>{health_score:.0f}</b>",
            x=0.5, y=0.5,
            font_size=14,
            showarrow=False
        )],
        showlegend=True,
        paper_bgcolor=CT_COLORS["background"],
        height=350,
        margin=dict(l=10, r=10, t=40, b=10)
    )

    return fig


def create_sentiment_over_time(df: pd.DataFrame) -> go.Figure:
    """
    Line chart showing rolling sentiment score over time.

    The rolling average smooths out day-to-day noise and shows the trend.
    A declining health score over several weeks = early warning signal.
    """
    if "created_at" not in df.columns or "sentiment_label" not in df.columns:
        return go.Figure()

    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df[df["created_at"].notna()].sort_values("created_at")

    # Daily positive/negative counts
    daily = df.groupby(df["created_at"].dt.date).agg(
        total=("sentiment_label", "count"),
        positive=("sentiment_label", lambda x: (x == "positive").sum()),
        negative=("sentiment_label", lambda x: (x == "negative").sum()),
    ).reset_index()

    daily["positive_pct"] = daily["positive"] / daily["total"] * 100
    daily["negative_pct"] = daily["negative"] / daily["total"] * 100
    daily["health_score"] = daily["positive_pct"] - daily["negative_pct"]

    # 7-day rolling average for smoothing
    daily["health_score_rolling"] = daily["health_score"].rolling(7, min_periods=1).mean()

    fig = go.Figure()

    # Raw daily values (light background)
    fig.add_trace(go.Scatter(
        x=daily["created_at"],
        y=daily["health_score"],
        name="Daily score",
        line=dict(color=CT_COLORS["neutral"], width=1),
        opacity=0.4
    ))

    # Rolling average (prominent line)
    fig.add_trace(go.Scatter(
        x=daily["created_at"],
        y=daily["health_score_rolling"],
        name="7-day average",
        line=dict(color=CT_COLORS["accent"], width=2.5),
    ))

    # Zero line (neutral baseline)
    fig.add_hline(y=0, line_dash="dash", line_color=CT_COLORS["negative"], opacity=0.5)

    fig.update_layout(
        title=dict(text="Brand Health Score Over Time", font_size=16, x=0.5),
        xaxis_title="Date",
        yaxis_title="Health Score (Positive% - Negative%)",
        paper_bgcolor=CT_COLORS["background"],
        plot_bgcolor=CT_COLORS["background"],
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=10, r=10, t=40, b=40)
    )

    return fig


def create_topic_bar_chart(topic_summary: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart of discovered topics, coloured by type.

    This tells a story: "here are the 15 things consumers talk about most,
    and which ones are quality concerns vs positive engagement."
    """
    if topic_summary is None or topic_summary.empty:
        return go.Figure()

    df = topic_summary[topic_summary["topic_id"] != -1].copy()
    df = df.sort_values("num_reviews", ascending=True).head(20)

    # Colour by topic type
    color_map = {
        "🚨 Quality Issue": CT_COLORS["high_alert"],
        "📦 Packaging": CT_COLORS["medium_alert"],
        "🎨 Shade/Inclusivity": CT_COLORS["accent"],
        "⏱️ Longevity": "#5B8DB8",
        "💰 Value/Price": "#7B68EE",
        "✨ Texture/Formula": CT_COLORS["positive"],
        "💬 General": CT_COLORS["neutral"],
    }

    colors = [color_map.get(t, CT_COLORS["neutral"]) for t in df.get("topic_type", ["💬 General"] * len(df))]

    fig = go.Figure(go.Bar(
        x=df["num_reviews"],
        y=df["keywords"].str[:60] + "...",
        orientation="h",
        marker_color=colors,
        text=df["num_reviews"],
        textposition="outside",
        textfont_size=11,
    ))

    fig.update_layout(
        title=dict(text="Discovered Topics (by review volume)", font_size=16, x=0.5),
        xaxis_title="Number of Reviews",
        yaxis_title="",
        paper_bgcolor=CT_COLORS["background"],
        plot_bgcolor=CT_COLORS["background"],
        height=max(400, len(df) * 28),
        margin=dict(l=10, r=60, t=40, b=40),
        yaxis=dict(tickfont_size=11)
    )

    return fig


def create_brand_comparison(brand_scores: pd.DataFrame) -> go.Figure:
    """
    Stacked bar chart comparing brand health across the competitive set.

    Showing Charlotte Tilbury vs NARS vs Fenty etc. in one view
    is exactly what a brand manager would want to see.
    """
    if brand_scores is None or brand_scores.empty:
        return go.Figure()

    df = brand_scores.copy()
    # Show top 15 brands by review volume
    df = df[df.get("total_reviews", 0) >= 10].head(15)
    df = df.sort_values("health_score", ascending=True)

    brand_col = df.columns[0]  # First column is brand name

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Positive",
        x=df[brand_col],
        y=df.get("positive_pct", 0),
        marker_color=CT_COLORS["positive"],
    ))

    fig.add_trace(go.Bar(
        name="Neutral",
        x=df[brand_col],
        y=df.get("neutral_pct", 0),
        marker_color=CT_COLORS["neutral"],
    ))

    fig.add_trace(go.Bar(
        name="Negative",
        x=df[brand_col],
        y=df.get("negative_pct", 0),
        marker_color=CT_COLORS["negative"],
    ))

    fig.update_layout(
        barmode="stack",
        title=dict(text="Brand Sentiment Comparison", font_size=16, x=0.5),
        xaxis_title="Brand",
        yaxis_title="% of Reviews",
        paper_bgcolor=CT_COLORS["background"],
        plot_bgcolor=CT_COLORS["background"],
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis_tickangle=-30,
        margin=dict(l=10, r=10, t=60, b=80)
    )

    return fig


def create_alerts_table(alerts: pd.DataFrame) -> go.Figure:
    """
    Styled table of quality alerts.

    Tables in Plotly can be colour-coded (unlike Looker which needs custom CSS).
    We colour HIGH severity rows red, MEDIUM amber.
    """
    if alerts is None or alerts.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="✅ No active quality alerts",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color=CT_COLORS["positive"])
        )
        fig.update_layout(
            paper_bgcolor=CT_COLORS["background"],
            height=200
        )
        return fig

    display_cols = ["severity", "alert_type", "product_name", "evidence", "recommendation"]
    display_cols = [c for c in display_cols if c in alerts.columns]
    df = alerts[display_cols].head(20)

    # Colour cells based on severity
    severity_colors = df.get("severity", pd.Series()).map({
        "HIGH": CT_COLORS["high_alert"],
        "MEDIUM": CT_COLORS["medium_alert"],
    }).fillna("#FFFFFF")

    cell_colors = [
        [severity_colors.tolist()] + [["#FAF8F5"] * len(df)] * (len(display_cols) - 1)
    ]

    fig = go.Figure(go.Table(
        header=dict(
            values=[f"<b>{c.replace('_', ' ').title()}</b>" for c in display_cols],
            fill_color=CT_COLORS["primary"],
            font=dict(color="white", size=12),
            align="left",
            height=32
        ),
        cells=dict(
            values=[df[c].tolist() for c in display_cols],
            fill_color=cell_colors[0] if cell_colors else "#FAF8F5",
            font=dict(color=CT_COLORS["primary"], size=11),
            align="left",
            height=28
        )
    ))

    fig.update_layout(
        title=dict(text="Active Quality Alerts", font_size=16, x=0.5),
        paper_bgcolor=CT_COLORS["background"],
        height=max(300, len(df) * 30 + 80),
        margin=dict(l=10, r=10, t=40, b=10)
    )

    return fig


def export_looker_csvs(output_dir: str = "data/processed/looker_exports") -> None:
    """
    Export all key metrics as CSVs formatted for Looker ingestion.

    In a real Charlotte Tilbury setup, these CSVs would be uploaded to
    BigQuery, and Looker would connect to BigQuery to build dashboards.

    For this portfolio project, we produce the CSVs and explain the process.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data()

    exports = {
        "looker_brand_health.csv": data.get("brand_scores"),
        "looker_quality_alerts.csv": data.get("alerts"),
        "looker_topic_summary.csv": data.get("topic_summary"),
        "looker_product_stats.csv": data.get("product_stats"),
    }

    for filename, df in exports.items():
        if df is not None and not df.empty:
            path = output_dir / filename
            df.to_csv(path, index=False)
            logger.info(f"Exported: {path}")

    logger.info(f"✅ Looker exports saved to {output_dir}")


def run_dashboard(config_path: str = "configs/config.yaml") -> None:
    """
    Launch the interactive Plotly Dash web dashboard.

    Dash is a Python framework built on top of Plotly + React.
    It creates a local web server you can open in a browser.

    This avoids needing Looker/Tableau licences while demonstrating
    the same analytical outputs.
    """
    try:
        import dash
        from dash import dcc, html, Input, Output
    except ImportError:
        raise ImportError("Run: pip install dash")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    data = load_data(config["data"]["processed_dir"])

    app = dash.Dash(__name__, title="Beauty Intelligence | Brand Health Dashboard")

    reviews_df = data.get("reviews", pd.DataFrame())
    topic_summary = data.get("topic_summary", pd.DataFrame())
    brand_scores = data.get("brand_scores", pd.DataFrame())
    alerts = data.get("alerts", pd.DataFrame())

    app.layout = html.Div(style={"backgroundColor": CT_COLORS["background"], "minHeight": "100vh"}, children=[

        # Header
        html.Div([
            html.H1("💄 Beauty Intelligence Dashboard",
                    style={"color": CT_COLORS["primary"], "fontSize": "28px", "fontWeight": "600",
                           "fontFamily": "Georgia, serif", "margin": "0"}),
            html.P("Real-time brand health monitoring powered by NLP & ML",
                   style={"color": "#666", "margin": "4px 0 0", "fontSize": "14px"}),
        ], style={"padding": "24px 32px 16px", "borderBottom": f"1px solid {CT_COLORS['neutral']}"}),

        # Tabs
        dcc.Tabs(id="tabs", value="overview", style={"fontFamily": "Georgia, serif"}, children=[
            dcc.Tab(label="📊 Brand Health", value="overview"),
            dcc.Tab(label="💬 Topic Intelligence", value="topics"),
            dcc.Tab(label="🚨 Quality Alerts", value="alerts"),
            dcc.Tab(label="🏆 Brand Comparison", value="brands"),
        ]),

        html.Div(id="tab-content", style={"padding": "24px 32px"}),
    ])

    @app.callback(Output("tab-content", "children"), Input("tabs", "value"))
    def render_tab(tab):
        if tab == "overview":
            return html.Div([
                html.Div([
                    # KPI cards
                    html.Div([
                        html.Div([
                            html.P("Total Reviews Analysed", style={"color": "#666", "fontSize": "13px", "margin": "0"}),
                            html.H2(f"{len(reviews_df):,}", style={"margin": "4px 0", "fontSize": "32px"}),
                        ], style={"backgroundColor": "white", "padding": "16px", "borderRadius": "8px",
                                  "border": "1px solid #E0D9D0", "flex": "1"}),
                        html.Div([
                            html.P("Active Alerts", style={"color": "#666", "fontSize": "13px", "margin": "0"}),
                            html.H2(f"{len(alerts):,}" if alerts is not None else "0",
                                    style={"margin": "4px 0", "fontSize": "32px",
                                           "color": CT_COLORS["high_alert"] if (alerts is not None and len(alerts) > 0) else CT_COLORS["positive"]}),
                        ], style={"backgroundColor": "white", "padding": "16px", "borderRadius": "8px",
                                  "border": "1px solid #E0D9D0", "flex": "1"}),
                        html.Div([
                            html.P("Topics Discovered", style={"color": "#666", "fontSize": "13px", "margin": "0"}),
                            html.H2(f"{len(topic_summary[topic_summary['topic_id'] != -1]):,}" if not topic_summary.empty else "0",
                                    style={"margin": "4px 0", "fontSize": "32px"}),
                        ], style={"backgroundColor": "white", "padding": "16px", "borderRadius": "8px",
                                  "border": "1px solid #E0D9D0", "flex": "1"}),
                    ], style={"display": "flex", "gap": "16px", "marginBottom": "24px"}),
                ]),
                html.Div([
                    dcc.Graph(figure=create_sentiment_donut(reviews_df), style={"flex": "1"}),
                    dcc.Graph(figure=create_sentiment_over_time(reviews_df), style={"flex": "2"}),
                ], style={"display": "flex", "gap": "16px"}),
            ])

        elif tab == "topics":
            return html.Div([
                dcc.Graph(figure=create_topic_bar_chart(topic_summary)),
            ])

        elif tab == "alerts":
            return html.Div([
                dcc.Graph(figure=create_alerts_table(alerts)),
            ])

        elif tab == "brands":
            return html.Div([
                dcc.Graph(figure=create_brand_comparison(brand_scores)),
            ])

    port = config.get("dashboard", {}).get("port", 8050)
    logger.info(f"🚀 Dashboard running at http://localhost:{port}")
    app.run(debug=False, port=port)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_dashboard()
