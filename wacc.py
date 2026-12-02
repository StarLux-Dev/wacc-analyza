"""
wacc.py – funkcie na stiahnutie dát z Yahoo Finance (yfinance) a výpočet WACC.

Modul používa web aplikácia (app.py). Rovnaké funkcie sú pre prehľadnosť
rozpísané aj priamo v notebooku wacc_projekt.ipynb.

WACC = E/V * Re + D/V * Rd * (1 - t)
    Re ... náklady vlastného kapitálu (CAPM: Re = rf + beta * (Rm - rf))
    Rd ... náklady cudzieho kapitálu (úrokové náklady / priemerný dlh)
    t  ... efektívna daňová sadzba
    E  ... trhová kapitalizácia, D ... dlh, V = E + D
"""

import numpy as np
import pandas as pd
import yfinance as yf

# Predvolené hodnoty, ak sa údaj nepodarí stiahnuť
PREDVOLENA_RF = 0.04          # bezriziková sadzba 4 %
PREDVOLENA_DAN = 0.21         # sadzba dane z príjmu v USA 21 %
PREDVOLENA_MRP = 0.05         # trhová riziková prémia 5 %
PREDVOLENY_SPREAD = 0.015     # kreditná prirážka k rf, ak nevieme spočítať Rd

# Trhové indexy, voči ktorým počítame betu
INDEXY = {
    "S&P 500 (USA)": "^GSPC",
    "NASDAQ Composite (USA)": "^IXIC",
    "DAX (Nemecko)": "^GDAXI",
    "Euro Stoxx 50 (Eurozóna)": "^STOXX50E",
    "FTSE 100 (Veľká Británia)": "^FTSE",
}


# ---------------------------------------------------------------------------
# 1. Sťahovanie dát
# ---------------------------------------------------------------------------
def stiahni_ceny(tickery, roky=5):
    """Stiahne upravené zatváracie ceny pre zoznam tickerov (DataFrame, stĺpec = ticker)."""
    if isinstance(tickery, str):
        tickery = [tickery]
    data = yf.download(tickery, period=f"{roky}y", auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise ValueError(f"Pre {tickery} sa nepodarilo stiahnuť ceny. Skontroluj ticker.")
    ceny = data["Close"]
    if isinstance(ceny, pd.Series):           # pri jednom tickeri vráti Series
        ceny = ceny.to_frame(name=tickery[0])
    ceny = ceny.dropna(how="all")
    chybajuce = [t for t in tickery if t not in ceny.columns or ceny[t].dropna().empty]
    if chybajuce:
        raise ValueError(f"Ticker(y) {chybajuce} neexistujú alebo nemajú dáta.")
    return ceny


def stiahni_financne_data(ticker):
    """Vráti slovník so základnými údajmi o firme a jej výkazmi (výsledovka, súvaha)."""
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}

    market_cap = info.get("marketCap")
    if not market_cap:
        try:
            market_cap = t.fast_info["marketCap"]
        except Exception:
            market_cap = None
    if not market_cap:
        raise ValueError(f"Pre ticker {ticker} chýba trhová kapitalizácia – je ticker správny?")

    return {
        "ticker": ticker,
        "nazov": info.get("longName") or info.get("shortName") or ticker,
        "sektor": info.get("sector", "neuvedený"),
        "mena": info.get("currency") or info.get("financialCurrency") or "USD",
        "market_cap": float(market_cap),
        "beta_yahoo": info.get("beta"),
        "vysledovka": t.income_stmt,
        "suvaha": t.balance_sheet,
    }


def bezrizikova_sadzba(symbol="^TNX"):
    """Výnos 10-ročného amerického štátneho dlhopisu (^TNX je v percentách)."""
    try:
        data = yf.download(symbol, period="1mo", auto_adjust=True, progress=False)
        posledna = float(np.ravel(data["Close"].dropna().values)[-1])
        return posledna / 100
    except Exception:
        return PREDVOLENA_RF


# ---------------------------------------------------------------------------
# 2. Pomocné funkcie na prácu s výkazmi
# ---------------------------------------------------------------------------
def polozka(vykaz, nazvy, stlpec=0):
    """Vráti hodnotu prvého nájdeného riadku z `nazvy` (stĺpec 0 = posledný rok)."""
    if vykaz is None or vykaz.empty or stlpec >= vykaz.shape[1]:
        return None
    for nazov in nazvy:
        if nazov in vykaz.index:
            hodnota = vykaz.loc[nazov].iloc[stlpec]
            if pd.notna(hodnota):
                return float(hodnota)
    return None


# ---------------------------------------------------------------------------
# 3. Výpočty
# ---------------------------------------------------------------------------
def mesacne_vynosy(ceny):
    """Mesačné percentuálne výnosy z denných cien."""
    return ceny.resample("ME").last().pct_change().dropna()


def vypocitaj_betu(vynos_akcie, vynos_trhu):
    """Beta = cov(Ra, Rm) / var(Rm). Vracia betu, alfu a R^2 z lineárnej regresie."""
    df = pd.concat([vynos_akcie, vynos_trhu], axis=1).dropna()
    if len(df) < 12:
        raise ValueError("Na výpočet bety je potrebných aspoň 12 mesačných pozorovaní.")
    ra, rm = df.iloc[:, 0], df.iloc[:, 1]
    beta = ra.cov(rm) / rm.var()
    alfa = ra.mean() - beta * rm.mean()
    r2 = ra.corr(rm) ** 2
    return {"beta": float(beta), "alfa": float(alfa), "r2": float(r2), "pocet": len(df)}


def danova_sadzba(vysledovka):
    """Efektívna daň = daň / zisk pred zdanením, orezaná na interval 0–40 %."""
    dan = polozka(vysledovka, ["Tax Provision", "Income Tax Expense"])
    zisk = polozka(vysledovka, ["Pretax Income"])
    if dan is None or not zisk or zisk <= 0:
        return PREDVOLENA_DAN
    return float(np.clip(dan / zisk, 0, 0.40))


def naklady_dlhu(vysledovka, suvaha, rf):
    """Rd = úrokové náklady / priemerný dlh (2 roky). Ak chýbajú dáta, rf + spread."""
    urok = polozka(vysledovka, ["Interest Expense", "Interest Expense Non Operating"])
    dlh_nazvy = ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"]
    dlh_t0 = polozka(suvaha, dlh_nazvy, 0)
    dlh_t1 = polozka(suvaha, dlh_nazvy, 1)
    dlh = np.mean([d for d in (dlh_t0, dlh_t1) if d]) if (dlh_t0 or dlh_t1) else 0.0

    if urok and dlh:
        rd = abs(urok) / dlh
        if 0.0 < rd < 0.20:             # nereálne hodnoty ignorujeme
            return float(rd), float(dlh_t0 or dlh), "výkazy"
    return rf + PREDVOLENY_SPREAD, float(dlh_t0 or 0.0), "odhad rf + spread"


def vypocitaj_wacc(E, D, re, rd, t):
    """WACC = E/V * Re + D/V * Rd * (1 - t)."""
    V = E + D
    we, wd = E / V, D / V
    return {
        "E": E, "D": D, "V": V, "wE": we, "wD": wd,
        "Re": re, "Rd": rd, "Rd_po_dani": rd * (1 - t), "dan": t,
        "WACC": we * re + wd * rd * (1 - t),
    }


def analyza_wacc(ticker, index="^GSPC", roky=5, mrp=PREDVOLENA_MRP, rf=None):
    """Kompletná analýza jedného tickera. Vracia slovník s výsledkami a dátami pre grafy."""
    ticker = ticker.strip().upper()
    ceny = stiahni_ceny([ticker, index], roky)
    vynosy = mesacne_vynosy(ceny)
    beta = vypocitaj_betu(vynosy[ticker], vynosy[index])

    if rf is None:
        rf = bezrizikova_sadzba()
    firma = stiahni_financne_data(ticker)
    t = danova_sadzba(firma["vysledovka"])
    rd, dlh, zdroj_rd = naklady_dlhu(firma["vysledovka"], firma["suvaha"], rf)
    re = rf + beta["beta"] * mrp                     # CAPM
    vysledok = vypocitaj_wacc(firma["market_cap"], dlh, re, rd, t)

    vysledok.update({
        "ticker": ticker, "index": index, "nazov": firma["nazov"], "sektor": firma["sektor"],
        "mena": firma["mena"], "rf": rf, "mrp": mrp, "beta": beta["beta"],
        "beta_r2": beta["r2"], "beta_yahoo": firma["beta_yahoo"], "zdroj_rd": zdroj_rd,
        "ceny": ceny, "vynosy": vynosy,
    })
    return vysledok


def citlivost_wacc(vysledok, bety, mrps):
    """Tabuľka WACC pre rôzne hodnoty bety (riadky) a trhovej prémie (stĺpce)."""
    v = vysledok
    tabulka = pd.DataFrame(index=[f"{b:.2f}" for b in bety],
                           columns=[f"{m:.1%}" for m in mrps], dtype=float)
    for b in bety:
        for m in mrps:
            re = v["rf"] + b * m
            tabulka.loc[f"{b:.2f}", f"{m:.1%}"] = v["wE"] * re + v["wD"] * v["Rd_po_dani"]
    tabulka.index.name = "beta"
    return tabulka
