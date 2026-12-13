"""
Web aplikácia na výpočet WACC (Streamlit).

Spustenie:  streamlit run app.py
"""

import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import wacc

st.set_page_config(page_title="WACC analýza", page_icon="📈", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def nacitaj_analyzu(ticker, index, roky, mrp):
    """Výsledok sa ukladá do cache na 1 hodinu, aby sme zbytočne nezaťažovali API."""
    return wacc.analyza_wacc(ticker, index=index, roky=roky, mrp=mrp)


# ---------------------------------------------------------------------------
# Bočný panel – vstupy od používateľa
# ---------------------------------------------------------------------------
st.sidebar.header("Parametre")
ticker = st.sidebar.text_input("Ticker akcie", value="AAPL",
                               help="Symbol z Yahoo Finance, napr. AAPL, MSFT, KO, SAP.DE").strip().upper()
nazov_indexu = st.sidebar.selectbox("Trhový index pre betu", list(wacc.INDEXY.keys()))
roky = st.sidebar.slider("Obdobie pre betu (roky)", min_value=2, max_value=10, value=5)
mrp = st.sidebar.slider("Trhová riziková prémia MRP (%)", min_value=3.0, max_value=8.0,
                        value=5.0, step=0.25) / 100
spusti = st.sidebar.button("Vypočítať WACC", type="primary")

# Filter fundamentálnych ukazovateľov (ROA, ROE, marže, likvidita, zadlženie, valuácia...)
st.sidebar.header("Filter ukazovateľov")
vybrane_kategorie = st.sidebar.multiselect("Kategórie", wacc.KATEGORIE, default=wacc.KATEGORIE)
moznosti = [nazov for kat, nazov, *_ in wacc.UKAZOVATELE if kat in vybrane_kategorie]
vybrane_ukazovatele = st.sidebar.multiselect("Ukazovatele", moznosti, default=moznosti,
                                             help="Odober ukazovatele, ktoré nechceš vidieť v tabuľke.")
zobraz_roky = st.sidebar.toggle("Vývoj po rokoch (ročné výkazy)", value=True)
zobraz_vzorce = st.sidebar.toggle("Zobraziť vzorce", value=False)

st.sidebar.caption(f"Python {sys.version.split()[0]} · dáta: Yahoo Finance (yfinance {wacc.yf.__version__})")

# ---------------------------------------------------------------------------
# Hlavná časť
# ---------------------------------------------------------------------------
st.title("📈 Analýza akcie a WACC")
st.markdown(r"$WACC = \frac{E}{V} R_e + \frac{D}{V} R_d (1 - t)$, kde $R_e = r_f + \beta (R_m - r_f)$ (CAPM)")

if not ticker:
    st.info("Zadaj ticker v bočnom paneli.")
    st.stop()

if not spusti and "vysledok" not in st.session_state:
    st.info("Zadaj ticker a stlač **Vypočítať WACC**.")
    st.stop()

if spusti:
    try:
        with st.spinner(f"Sťahujem dáta pre {ticker}…"):
            st.session_state["vysledok"] = nacitaj_analyzu(ticker, wacc.INDEXY[nazov_indexu], roky, mrp)
    except Exception as chyba:
        st.error(f"Analýzu pre **{ticker}** sa nepodarilo dokončiť: {chyba}")
        st.stop()

v = st.session_state["vysledok"]
ti, ix = v["ticker"], v["index"]

st.subheader(f"{v['nazov']} ({ti})")
st.caption(f"Sektor: {v['sektor']} · mena: {v['mena']} · index: {ix}")

# ---------------------------------------------------------------------------
# Prehľad fundamentálnych ukazovateľov
# ---------------------------------------------------------------------------
st.subheader("Prehľad fundamentálnych ukazovateľov")
uk = v.get("ukazovatele")
if uk is None or uk.empty:
    st.warning("Fundamentálne ukazovatele sa nepodarilo spočítať (chýbajú výkazy).")
elif not vybrane_ukazovatele:
    st.info("Vo filtri vpravo nie je vybraný žiadny ukazovateľ.")
else:
    uk = uk.loc[[u for u in vybrane_ukazovatele if u in uk.index]]
    roky_stlpce = [c for c in uk.columns if c.isdigit()]

    # Rýchly prehľad – kľúčové ukazovatele ako metriky (len tie, ktoré sú vo filtri)
    kluc = [u for u in ["ROA", "ROE", "Čistá marža", "P/E", "EV/EBITDA", "Dlh / vlastný kapitál (D/E)"]
            if u in uk.index]
    if kluc:
        for stlpec, nazov in zip(st.columns(len(kluc)), kluc):
            r = uk.loc[nazov]
            predch = r[roky_stlpce[1]] if len(roky_stlpce) > 1 and r["formát"] == "pct" else None
            zmena = (r["Aktuálne"] - predch) if predch is not None and pd.notna(predch) \
                and pd.notna(r["Aktuálne"]) else None
            stlpec.metric(nazov, wacc.formatuj_hodnotu(r["Aktuálne"], r["formát"], v["mena"]),
                          delta=f"{zmena * 100:+.1f} p. b." if zmena is not None else None,
                          help=r["vzorec"])

    # Tabuľka – hodnoty naformátované podľa typu ukazovateľa
    stlpce = ["Aktuálne"] + (roky_stlpce if zobraz_roky else [])
    zobrazenie = pd.DataFrame(index=uk.index)
    zobrazenie["kategória"] = uk["kategória"]
    for c in stlpce:
        zobrazenie[c] = [wacc.formatuj_hodnotu(h, f, v["mena"]) for h, f in zip(uk[c], uk["formát"])]
    if zobraz_vzorce:
        zobrazenie["vzorec"] = uk["vzorec"]
    st.dataframe(zobrazenie, width="stretch", height=min(38 * (len(zobrazenie) + 1), 900))
    st.caption("„Aktuálne“ = valuačné násobky z aktuálnej ceny (Yahoo Finance), ostatné z posledného "
               "ročného výkazu. Roky = fiškálne roky z ročných výkazov. „–“ = údaj nie je dostupný.")

    # Graf vývoja vybraného ukazovateľa v čase
    s_rokmi = [u for u in uk.index if uk.loc[u, roky_stlpce].notna().sum() >= 2]
    if s_rokmi:
        g_uk = st.selectbox("Vývoj ukazovateľa v čase", s_rokmi,
                            index=s_rokmi.index("ROE") if "ROE" in s_rokmi else 0)
        r = uk.loc[g_uk]
        rad = pd.DataFrame({"rok": roky_stlpce[::-1], "hodnota": r[roky_stlpce[::-1]].astype(float).values})
        if r["formát"] == "mena":
            rad["hodnota"] /= 1e9
        fig = px.bar(rad, x="rok", y="hodnota", title=f"{g_uk} ({ti})",
                     text_auto=".1%" if r["formát"] == "pct" else ".2f")
        if r["formát"] == "pct":
            fig.update_yaxes(tickformat=".0%")
        fig.update_yaxes(title=f"mld. {v['mena']}" if r["formát"] == "mena" else "")
        fig.update_xaxes(title="", type="category")
        st.plotly_chart(fig, width="stretch")

st.subheader("WACC")

# Hlavné ukazovatele
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("WACC", f"{v['WACC']:.2%}")
k2.metric("Re (CAPM)", f"{v['Re']:.2%}")
k3.metric("Rd po zdanení", f"{v['Rd_po_dani']:.2%}")
k4.metric("Beta", f"{v['beta']:.2f}",
          help=f"R² = {v['beta_r2']:.2f}; beta podľa Yahoo: {v['beta_yahoo']}")
k5.metric("rf (10Y UST)", f"{v['rf']:.2%}")

if v["zdroj_rd"] != "výkazy":
    st.warning("Náklady dlhu sa nepodarilo spočítať z výkazov – použitý odhad rf + 1,5 %.")

# Grafy – riadok 1
g1, g2 = st.columns(2)
with g1:
    norm = v["ceny"] / v["ceny"].iloc[0] * 100
    fig = px.line(norm, labels={"value": "Hodnota (začiatok = 100)", "Date": "Dátum", "variable": ""},
                  title="Vývoj ceny akcie vs. index")
    st.plotly_chart(fig, width="stretch")
with g2:
    vyn = v["vynosy"]
    fig = px.scatter(vyn, x=ix, y=ti, trendline="ols", opacity=0.7,
                     labels={ix: f"Mesačný výnos {ix}", ti: f"Mesačný výnos {ti}"},
                     title=f"Beta = {v['beta']:.2f}")
    st.plotly_chart(fig, width="stretch")

# Grafy – riadok 2
g3, g4 = st.columns(2)
with g3:
    zlozky = pd.DataFrame({
        "zložka": ["rf", "Re (CAPM)", "Rd po zdanení", "WACC"],
        "hodnota": [v["rf"], v["Re"], v["Rd_po_dani"], v["WACC"]],
    })
    fig = px.bar(zlozky, x="zložka", y="hodnota", text_auto=".2%", title="Náklady kapitálu")
    fig.update_yaxes(tickformat=".0%", title="")
    fig.update_xaxes(title="")
    st.plotly_chart(fig, width="stretch")
with g4:
    fig = go.Figure(go.Pie(labels=["Vlastný kapitál (E)", "Dlh (D)"], values=[v["E"], v["D"]], hole=0.45))
    fig.update_layout(title="Kapitálová štruktúra")
    st.plotly_chart(fig, width="stretch")

# Citlivostná analýza
st.subheader("Citlivosť WACC na betu a trhovú prémiu")
bety = np.round(np.linspace(max(v["beta"] - 0.5, 0.1), v["beta"] + 0.5, 5), 2)
mrps = [0.04, 0.045, 0.05, 0.055, 0.06]
tabulka = wacc.citlivost_wacc(v, bety, mrps)
fig = px.imshow(tabulka * 100, text_auto=".2f", color_continuous_scale="RdYlGn_r", aspect="auto",
                labels={"x": "MRP", "y": "Beta", "color": "WACC (%)"})
st.plotly_chart(fig, width="stretch")

# Tabuľka vstupov
with st.expander("Všetky vstupy výpočtu"):
    mil = 1e9
    st.dataframe(pd.DataFrame({
        "hodnota": [
            f"{v['E'] / mil:,.1f} mld. {v['mena']}", f"{v['D'] / mil:,.1f} mld. {v['mena']}",
            f"{v['wE']:.2%}", f"{v['wD']:.2%}", f"{v['rf']:.2%}", f"{v['beta']:.3f}",
            f"{v['mrp']:.2%}", f"{v['Re']:.2%}", f"{v['Rd']:.2%} ({v['zdroj_rd']})",
            f"{v['dan']:.2%}", f"{v['WACC']:.2%}",
        ]}, index=["E (market cap)", "D (dlh)", "váha E", "váha D", "rf", "beta", "MRP",
                   "Re", "Rd", "daň t", "WACC"]), width="stretch")

st.caption("Výsledok je odhad na študijné účely, nie investičné odporúčanie.")
