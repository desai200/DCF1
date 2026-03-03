import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================
# PAGE CONFIG
# ==============================================================
st.set_page_config(page_title="DCF Valuation Tool", page_icon="📊", layout="wide")

# Custom CSS for UI polish
st.markdown("""
<style>
.metric-container {
    background-color: #1a1a2e;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ==============================================================
# CORE FUNCTIONS
# ==============================================================
@st.cache_data(ttl=3600)
def get_stock_data(ticker):
    """Pulls financial data from Yahoo Finance."""
    stock = yf.Ticker(ticker.upper())
    info = stock.info

    # FCF
    try:
        cf = stock.cashflow
        if 'Operating Cash Flow' in cf.index:
            operating_cf = cf.loc['Operating Cash Flow'].dropna().iloc[0]
        elif 'Total Cash From Operating Activities' in cf.index:
            operating_cf = cf.loc['Total Cash From Operating Activities'].dropna().iloc[0]
        else:
            operating_cf = cf.iloc[0].iloc[0]

        if 'Capital Expenditure' in cf.index:
            capex = abs(cf.loc['Capital Expenditure'].dropna().iloc[0])
        elif 'Capital Expenditures' in cf.index:
            capex = abs(cf.loc['Capital Expenditures'].dropna().iloc[0])
        else:
            capex = 0
        fcf = operating_cf - capex
    except Exception as e:
        fcf = info.get('freeCashflow', None)
        if fcf is None:
            raise ValueError(f"Could not retrieve FCF for {ticker}. Error: {e}")

    # Balance Sheet
    try:
        bs = stock.balance_sheet
        if 'Total Debt' in bs.index:
            total_debt = bs.loc['Total Debt'].dropna().iloc[0]
        else:
            total_debt = info.get('totalDebt', 0) or 0

        if 'Cash And Cash Equivalents' in bs.index:
            cash = bs.loc['Cash And Cash Equivalents'].dropna().iloc[0]
        elif 'Cash' in bs.index:
            cash = bs.loc['Cash'].dropna().iloc[0]
        else:
            cash = info.get('totalCash', 0) or 0
    except:
        total_debt = info.get('totalDebt', 0) or 0
        cash = info.get('totalCash', 0) or 0

    # Interest Expense
    try:
        inc = stock.income_stmt
        if 'Interest Expense' in inc.index:
            interest_expense = abs(inc.loc['Interest Expense'].dropna().iloc[0])
        else:
            interest_expense = total_debt * 0.05
    except:
        interest_expense = total_debt * 0.05

    beta = info.get('beta', 1.0) or 1.0
    shares = info.get('sharesOutstanding', info.get('impliedSharesOutstanding', 1)) or 1
    market_cap = info.get('marketCap', 0) or 0
    current_price = info.get('currentPrice', info.get('regularMarketPrice', 0)) or 0
    company_name = info.get('longName', ticker.upper())
    sector = info.get('sector', 'N/A')
    industry = info.get('industry', 'N/A')

    return {
        'name': company_name,
        'sector': sector,
        'industry': industry,
        'fcf': fcf,
        'total_debt': total_debt,
        'cash': cash,
        'shares': shares,
        'beta': beta,
        'interest_expense': interest_expense,
        'market_cap': market_cap,
        'current_price': current_price,
    }

def calculate_wacc(data, risk_free_rate=0.045, market_premium=0.055, tax_rate=0.21):
    cost_of_equity = risk_free_rate + data['beta'] * market_premium

    if data['total_debt'] > 0 and data['interest_expense'] > 0:
        cost_of_debt_pretax = data['interest_expense'] / data['total_debt']
        cost_of_debt_pretax = min(max(cost_of_debt_pretax, 0.02), 0.15)
    else:
        cost_of_debt_pretax = 0.05

    cost_of_debt_aftertax = cost_of_debt_pretax * (1 - tax_rate)

    E = data['market_cap']
    D = data['total_debt']
    V = E + D

    if V == 0 or E == 0:
        return cost_of_equity, cost_of_equity, cost_of_debt_pretax, 1.0, 0.0

    weight_equity = E / V
    weight_debt = D / V
    wacc = (weight_equity * cost_of_equity) + (weight_debt * cost_of_debt_aftertax)

    return wacc, cost_of_equity, cost_of_debt_pretax, weight_equity, weight_debt

def calculate_dcf(fcf, wacc, growth_rate, terminal_growth_rate, projection_years=5):
    if wacc <= terminal_growth_rate:
        raise ValueError("WACC must be greater than terminal growth rate!")

    projected_fcfs = []
    for year in range(1, projection_years + 1):
        projected_fcfs.append(fcf * (1 + growth_rate) ** year)

    last_fcf = projected_fcfs[-1]
    terminal_value = last_fcf * (1 + terminal_growth_rate) / (wacc - terminal_growth_rate)

    pv_fcfs = [cf / (1 + wacc) ** yr for yr, cf in enumerate(projected_fcfs, 1)]
    pv_terminal = terminal_value / (1 + wacc) ** projection_years

    enterprise_value = sum(pv_fcfs) + pv_terminal

    return enterprise_value, pv_fcfs, pv_terminal, projected_fcfs, terminal_value

def generate_heatmap(ticker, data, base_wacc, base_growth, terminal_growth):
    wacc_range = [round(base_wacc + delta, 3) for delta in [-0.02, -0.01, 0, 0.01, 0.02]]
    growth_range = [round(base_growth + delta, 3) for delta in [-0.02, -0.01, 0, 0.01, 0.02]]

    matrix = []
    for g in growth_range:
        row = []
        for w in wacc_range:
            if w <= terminal_growth or w <= 0:
                row.append(np.nan)
            else:
                try:
                    ev, _, _, _, _ = calculate_dcf(data['fcf'], w, g, terminal_growth)
                    eq_val = ev - data['total_debt'] + data['cash']
                    per_share = eq_val / data['shares']
                    row.append(per_share)
                except:
                    row.append(np.nan)
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = plt.cm.RdYlGn
    valid_values = [v for row in matrix for v in row if not np.isnan(v)]
    if valid_values:
        vmin, vmax = min(valid_values), max(valid_values)
        im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)

        ax.set_xticks(range(len(wacc_range)))
        ax.set_xticklabels([f"{w:.1%}" for w in wacc_range])
        ax.set_yticks(range(len(growth_range)))
        ax.set_yticklabels([f"{g:.1%}" for g in growth_range])
        ax.set_xlabel("WACC (Discount Rate)")
        ax.set_ylabel("Revenue Growth Rate")
        ax.set_title(f"{ticker.upper()} — DCF Sensitivity Analysis")

        for i in range(len(growth_range)):
            for j in range(len(wacc_range)):
                v = matrix[i][j]
                if not np.isnan(v):
                    is_base = (wacc_range[j] == base_wacc and growth_range[i] == base_growth)
                    color = 'black'
                    weight = 'bold' if is_base else 'normal'
                    border = dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7) if is_base else None
                    ax.text(j, i, f"${v:.0f}", ha='center', va='center',
                            fontsize=9, color=color, fontweight=weight, bbox=border)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Per Share Value ($)')

        base_col = wacc_range.index(base_wacc) if base_wacc in wacc_range else 2
        base_row = growth_range.index(base_growth) if base_growth in growth_range else 2
        ax.add_patch(plt.Rectangle(
            (base_col - 0.5, base_row - 0.5), 1, 1,
            fill=False, edgecolor='blue', linewidth=3, label='Base Case'
        ))
        ax.legend(loc='lower right')
    return fig

# ==============================================================
# STREAMLIT APP UI
# ==============================================================
st.title("📊 DCF Corporate Valuation Tool")
st.markdown("Enter a ticker and adjust the assumptions to calculate the intrinsic value of a company.")

# Sidebar
st.sidebar.header("Assumptions Input")
ticker = st.sidebar.text_input("Ticker", value="AAPL", help="e.g. AAPL, MSFT, TSLA")

wacc_input = st.sidebar.slider("WACC (Discount Rate)", min_value=0.05, max_value=0.20, value=0.10, step=0.005, format="%.3f")
growth_input = st.sidebar.slider("Growth Rate (Years 1-5)", min_value=0.00, max_value=0.20, value=0.05, step=0.005, format="%.3f")
terminal_growth_input = st.sidebar.slider("Terminal Growth Rate", min_value=0.01, max_value=0.05, value=0.025, step=0.005, format="%.3f")
projection_years_input = st.sidebar.slider("Projection Years", min_value=3, max_value=10, value=5, step=1)

run_button = st.sidebar.button("🔍 Run Valuation", type="primary", use_container_width=True)
sens_button = st.sidebar.button("📈 Sensitivity Analysis", use_container_width=True)

if ticker:
    try:
        with st.spinner("Fetching data..."):
            data = get_stock_data(ticker)
            wacc_auto, ke, kd, we, wd = calculate_wacc(data)

        # Build Main View Layout
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader(f"{data['name']} ({ticker.upper()})")
            st.markdown(f"**Sector:** {data['sector']} | **Industry:** {data['industry']}")

            try:
                ev, pv_fcfs, pv_terminal, proj_fcfs, terminal_value = calculate_dcf(
                    data['fcf'], wacc_input, growth_input, terminal_growth_input, projection_years_input
                )

                equity_value = ev - data['total_debt'] + data['cash']
                per_share = equity_value / data['shares']
                current_price = data['current_price']
                upside = ((per_share - current_price) / current_price * 100) if current_price else 0

                # Metrics Row
                m1, m2, m3 = st.columns(3)
                m1.metric("Current Price", f"${current_price:.2f}")
                m2.metric("Intrinsic Value", f"${per_share:.2f}")

                upside_color = "normal" if upside > 0 else "inverse"
                m3.metric("Upside / Downside", f"{upside:+.1f}%", delta=f"{upside:+.1f}%", delta_color=upside_color)

                # DCF Results Table
                st.markdown("### Projected Free Cash Flows")
                fcf_df = pd.DataFrame({
                    "Year": [f"Year {i}" for i in range(1, projection_years_input + 1)],
                    "FCF ($B)": [x/1e9 for x in proj_fcfs],
                    "PV of FCF ($B)": [x/1e9 for x in pv_fcfs]
                })
                st.dataframe(fcf_df.set_index("Year").style.format("${:.2f}"))

                # Value Bridge
                st.markdown("### Enterprise to Equity Value Bridge")
                st.write(f"**Enterprise Value:** ${ev/1e9:,.2f} B")
                st.write(f"**Less Total Debt:** ${data['total_debt']/1e9:,.2f} B")
                st.write(f"**Plus Cash:** ${data['cash']/1e9:,.2f} B")
                st.write(f"**Equity Value:** ${equity_value/1e9:,.2f} B")

            except ValueError as e:
                st.error(f"DCF Error: {e}")

        with col2:
            st.markdown("### Company Stats")
            st.write(f"**Base FCF:** ${data['fcf']/1e9:,.2f} B")
            st.write(f"**Total Debt:** ${data['total_debt']/1e9:,.2f} B")
            st.write(f"**Cash:** ${data['cash']/1e9:,.2f} B")
            st.write(f"**Beta:** {data['beta']:.2f}")

            st.markdown("### Auto WACC Breakdown")
            st.write(f"**Cost of Equity (Ke):** {ke:.2%}")
            st.write(f"**Cost of Debt (Kd):** {kd:.2%}")
            st.write(f"**Auto-Calculated WACC:** {wacc_auto:.2%}")
            st.info(f"Currently using slider WACC: **{wacc_input:.2%}**")

        if sens_button:
            st.markdown("---")
            st.subheader("Sensitivity Analysis Heatmap")
            with st.spinner("Generating heatmap..."):
                fig = generate_heatmap(ticker, data, wacc_input, growth_input, terminal_growth_input)
                st.pyplot(fig)

    except Exception as e:
        st.error(f"Error fetching data or calculating for {ticker}. Error: {e}")
