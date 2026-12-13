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
        "info": info,
        "vysledovka": t.income_stmt,
        "suvaha": t.balance_sheet,
        "cashflow": _bezpecne(lambda: t.cashflow),
    }


def _bezpecne(funkcia):
    """Zavolá funkciu a pri chybe vráti prázdny DataFrame (niektoré výkazy nemusia existovať)."""
    try:
        vysledok = funkcia()
        return vysledok if isinstance(vysledok, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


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
    try:
        vysledok["ukazovatele"] = fundamentalne_ukazovatele(firma, beta=beta["beta"], wacc=vysledok["WACC"])
    except Exception:                                # ukazovatele nesmú zhodiť výpočet WACC
        vysledok["ukazovatele"] = pd.DataFrame()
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


# ---------------------------------------------------------------------------
# 4. Fundamentálne ukazovatele (rentabilita, likvidita, zadlženie, valuácia...)
# ---------------------------------------------------------------------------
# Každý ukazovateľ: (kategória, názov, formát, vzorec/popis)
#   formát: "pct" = percentá, "x" = násobok, "mena" = suma v mld., "cislo" = číslo
UKAZOVATELE = [
    ("Veľkosť", "Tržby", "mena", "Total Revenue"),
    ("Veľkosť", "EBITDA", "mena", "zisk pred úrokmi, daňami a odpismi"),
    ("Veľkosť", "Čistý zisk", "mena", "Net Income"),
    ("Veľkosť", "Voľný cash flow (FCF)", "mena", "prevádzkový CF − CAPEX"),
    ("Veľkosť", "Celkové aktíva", "mena", "Total Assets"),
    ("Veľkosť", "Trhová kapitalizácia", "mena", "cena × počet akcií"),
    ("Veľkosť", "Enterprise value (EV)", "mena", "market cap + dlh − hotovosť"),
    ("Rentabilita", "ROA", "pct", "čistý zisk / celkové aktíva"),
    ("Rentabilita", "ROE", "pct", "čistý zisk / vlastný kapitál"),
    ("Rentabilita", "ROIC", "pct", "EBIT × (1 − t) / investovaný kapitál"),
    ("Rentabilita", "Hrubá marža", "pct", "hrubý zisk / tržby"),
    ("Rentabilita", "Prevádzková marža", "pct", "prevádzkový zisk (EBIT) / tržby"),
    ("Rentabilita", "EBITDA marža", "pct", "EBITDA / tržby"),
    ("Rentabilita", "Čistá marža", "pct", "čistý zisk / tržby"),
    ("Rentabilita", "FCF marža", "pct", "FCF / tržby"),
    ("Rast", "Rast tržieb (YoY)", "pct", "tržby t / tržby t−1 − 1"),
    ("Rast", "Rast čistého zisku (YoY)", "pct", "čistý zisk t / čistý zisk t−1 − 1"),
    ("Rast", "Rast EPS (YoY)", "pct", "EPS t / EPS t−1 − 1"),
    ("Likvidita", "Bežná likvidita (current ratio)", "x", "obežné aktíva / krátkodobé záväzky"),
    ("Likvidita", "Pohotová likvidita (quick ratio)", "x", "(obežné aktíva − zásoby) / krátkodobé záväzky"),
    ("Likvidita", "Okamžitá likvidita (cash ratio)", "x", "hotovosť / krátkodobé záväzky"),
    ("Zadlženie", "Dlh / vlastný kapitál (D/E)", "x", "celkový dlh / vlastný kapitál"),
    ("Zadlženie", "Dlh / aktíva", "pct", "celkový dlh / celkové aktíva"),
    ("Zadlženie", "Čistý dlh / EBITDA", "x", "(dlh − hotovosť) / EBITDA"),
    ("Zadlženie", "Úrokové krytie", "x", "EBIT / úrokové náklady"),
    ("Zadlženie", "Finančná páka (aktíva / VK)", "x", "celkové aktíva / vlastný kapitál"),
    ("Efektivita", "Obrat aktív", "x", "tržby / celkové aktíva"),
    ("Efektivita", "Doba obratu pohľadávok (dni)", "cislo", "pohľadávky / tržby × 365"),
    ("Valuácia", "P/E", "x", "cena / zisk na akciu (TTM)"),
    ("Valuácia", "Forward P/E", "x", "cena / očakávaný zisk na akciu"),
    ("Valuácia", "PEG", "x", "P/E / očakávaný rast zisku"),
    ("Valuácia", "P/B", "x", "cena / účtovná hodnota na akciu"),
    ("Valuácia", "P/S", "x", "market cap / tržby"),
    ("Valuácia", "EV/EBITDA", "x", "enterprise value / EBITDA"),
    ("Valuácia", "EV/Tržby", "x", "enterprise value / tržby"),
    ("Valuácia", "FCF výnos", "pct", "FCF / market cap"),
    ("Valuácia", "Dividendový výnos", "pct", "dividenda na akciu / cena"),
    ("Riziko a kapitál", "Beta (vlastný výpočet)", "cislo", "cov(Ra, Rm) / var(Rm)"),
    ("Riziko a kapitál", "WACC", "pct", "vážená priemerná cena kapitálu"),
]
KATEGORIE = list(dict.fromkeys(k for k, *_ in UKAZOVATELE))


def _podiel(a, b):
    """Bezpečné delenie – ak chýba čitateľ alebo menovateľ (alebo je 0), vráti None."""
    if a is None or b is None or b == 0 or pd.isna(a) or pd.isna(b):
        return None
    return float(a) / float(b)


def _rast(nove, stare):
    """Medziročná zmena; pri zápornom základe nemá percentuálny rast zmysel."""
    if nove is None or stare is None or stare <= 0:
        return None
    return float(nove) / float(stare) - 1


def _ukazovatele_za_rok(vys, suv, cf, i):
    """Ukazovatele z ročných výkazov pre stĺpec i (0 = posledný rok)."""
    p = lambda vykaz, nazvy, j=i: polozka(vykaz, nazvy, j)
    trzby = p(vys, ["Total Revenue", "Operating Revenue"])
    hruby = p(vys, ["Gross Profit"])
    ebit = p(vys, ["EBIT", "Operating Income"])
    prev_zisk = p(vys, ["Operating Income", "EBIT"])
    ebitda = p(vys, ["EBITDA", "Normalized EBITDA"])
    cisty = p(vys, ["Net Income", "Net Income Common Stockholders"])
    eps = p(vys, ["Diluted EPS", "Basic EPS"])
    urok = p(vys, ["Interest Expense", "Interest Expense Non Operating"])
    dan = p(vys, ["Tax Provision"])
    pred_zdanenim = p(vys, ["Pretax Income"])

    aktiva = p(suv, ["Total Assets"])
    vk = p(suv, ["Stockholders Equity", "Common Stock Equity"])
    ob_aktiva = p(suv, ["Current Assets"])
    kr_zavazky = p(suv, ["Current Liabilities"])
    zasoby = p(suv, ["Inventory"]) or 0.0
    hotovost = p(suv, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    dlh = p(suv, ["Total Debt"]) or 0.0
    inv_kapital = p(suv, ["Invested Capital"])
    pohladavky = p(suv, ["Accounts Receivable", "Receivables"])

    ocf = p(cf, ["Operating Cash Flow"])
    capex = p(cf, ["Capital Expenditure"])
    fcf = p(cf, ["Free Cash Flow"])
    if fcf is None and ocf is not None:
        fcf = ocf + (capex or 0.0)                   # CAPEX je vo výkaze záporný

    t = np.clip(_podiel(dan, pred_zdanenim), 0, 0.4) if _podiel(dan, pred_zdanenim) else PREDVOLENA_DAN
    if inv_kapital is None and vk is not None:
        inv_kapital = vk + dlh                       # investovaný kapitál = VK + dlh
    cisty_dlh = dlh - (hotovost or 0.0)

    return {
        "Tržby": trzby, "EBITDA": ebitda, "Čistý zisk": cisty, "Voľný cash flow (FCF)": fcf,
        "Celkové aktíva": aktiva,
        "ROA": _podiel(cisty, aktiva),
        "ROE": _podiel(cisty, vk) if vk and vk > 0 else None,
        "ROIC": _podiel(ebit * (1 - t), inv_kapital) if ebit is not None and inv_kapital and inv_kapital > 0 else None,
        "Hrubá marža": _podiel(hruby, trzby),
        "Prevádzková marža": _podiel(prev_zisk, trzby),
        "EBITDA marža": _podiel(ebitda, trzby),
        "Čistá marža": _podiel(cisty, trzby),
        "FCF marža": _podiel(fcf, trzby),
        "Rast tržieb (YoY)": _rast(trzby, p(vys, ["Total Revenue", "Operating Revenue"], i + 1)),
        "Rast čistého zisku (YoY)": _rast(cisty, p(vys, ["Net Income", "Net Income Common Stockholders"], i + 1)),
        "Rast EPS (YoY)": _rast(eps, p(vys, ["Diluted EPS", "Basic EPS"], i + 1)),
        "Bežná likvidita (current ratio)": _podiel(ob_aktiva, kr_zavazky),
        "Pohotová likvidita (quick ratio)": _podiel(ob_aktiva - zasoby, kr_zavazky) if ob_aktiva is not None else None,
        "Okamžitá likvidita (cash ratio)": _podiel(hotovost, kr_zavazky),
        "Dlh / vlastný kapitál (D/E)": _podiel(dlh, vk) if vk and vk > 0 else None,
        "Dlh / aktíva": _podiel(dlh, aktiva),
        "Čistý dlh / EBITDA": _podiel(cisty_dlh, ebitda) if ebitda and ebitda > 0 else None,
        "Úrokové krytie": _podiel(ebit, abs(urok)) if urok else None,
        "Finančná páka (aktíva / VK)": _podiel(aktiva, vk) if vk and vk > 0 else None,
        "Obrat aktív": _podiel(trzby, aktiva),
        "Doba obratu pohľadávok (dni)": _podiel(pohladavky * 365, trzby) if pohladavky is not None else None,
    }


def _ukazovatele_aktualne(info, rocne, market_cap, beta, wacc):
    """Aktuálne hodnoty: valuácia z trhovej ceny (Yahoo info), ostatné z posledného roka."""
    info = info or {}
    cena = info.get("currentPrice") or info.get("regularMarketPrice")
    ev = info.get("enterpriseValue")
    trzby = info.get("totalRevenue") or rocne.get("Tržby")
    ebitda = info.get("ebitda") or rocne.get("EBITDA")
    fcf = rocne.get("Voľný cash flow (FCF)")
    dividenda = info.get("dividendRate") or info.get("trailingAnnualDividendRate")

    akt = dict(rocne)
    akt.update({
        "Trhová kapitalizácia": market_cap,
        "Enterprise value (EV)": ev,
        "P/E": info.get("trailingPE"),
        "Forward P/E": info.get("forwardPE"),
        "PEG": info.get("trailingPegRatio") or info.get("pegRatio"),
        "P/B": info.get("priceToBook"),
        "P/S": info.get("priceToSalesTrailing12Months") or _podiel(market_cap, trzby),
        "EV/EBITDA": info.get("enterpriseToEbitda") or (_podiel(ev, ebitda) if ebitda and ebitda > 0 else None),
        "EV/Tržby": info.get("enterpriseToRevenue") or _podiel(ev, trzby),
        "FCF výnos": _podiel(fcf, market_cap),
        "Dividendový výnos": _podiel(dividenda, cena) if dividenda else 0.0,
        "Beta (vlastný výpočet)": beta,
        "WACC": wacc,
    })
    return akt


def fundamentalne_ukazovatele(firma, beta=None, wacc=None, pocet_rokov=4):
    """
    Tabuľka fundamentálnych ukazovateľov.

    Riadky = ukazovatele, stĺpce: kategória, formát, vzorec, „Aktuálne“ a posledné roky
    z ročných výkazov (napr. 2025, 2024, ...). Hodnoty sú čísla (bez formátovania),
    chýbajúce údaje sú NaN.
    """
    vys, suv = firma["vysledovka"], firma["suvaha"]
    cf = firma.get("cashflow", pd.DataFrame())
    if vys is None or vys.empty:
        raise ValueError("Výsledovka nie je dostupná – ukazovatele sa nedajú spočítať.")

    roky = [str(pd.Timestamp(d).year) for d in vys.columns[:pocet_rokov]]
    stlpce = {}
    for i, rok in enumerate(roky):
        stlpce[rok] = _ukazovatele_za_rok(vys, suv, cf, i)
    aktualne = _ukazovatele_aktualne(firma.get("info"), stlpce[roky[0]],
                                     firma.get("market_cap"), beta, wacc)

    riadky = []
    for kategoria, nazov, fmt, vzorec in UKAZOVATELE:
        riadok = {"ukazovateľ": nazov, "kategória": kategoria, "formát": fmt, "vzorec": vzorec,
                  "Aktuálne": aktualne.get(nazov)}
        for rok in roky:
            riadok[rok] = stlpce[rok].get(nazov)
        riadky.append(riadok)
    tabulka = pd.DataFrame(riadky).set_index("ukazovateľ")
    ciselne = ["Aktuálne"] + roky
    tabulka[ciselne] = tabulka[ciselne].apply(pd.to_numeric, errors="coerce")
    return tabulka


def formatuj_hodnotu(hodnota, fmt, mena="USD"):
    """Naformátuje číslo podľa typu ukazovateľa (na zobrazenie v tabuľke)."""
    if hodnota is None or pd.isna(hodnota):
        return "–"
    if fmt == "pct":
        return f"{hodnota:.1%}"
    if fmt == "x":
        return f"{hodnota:.2f}×"
    if fmt == "mena":
        return f"{hodnota / 1e9:,.2f} mld. {mena}".replace(",", " ")
    return f"{hodnota:.2f}"
