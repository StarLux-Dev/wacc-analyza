# 📈 Analýza akcie a výpočet WACC

Semestrálny projekt z predmetu **Analýza dát a modelovanie v Pythone** (ZS 2026/2027).
**Tím:** Baška, Domčo, Denis, Lukáš

Projekt stiahne trhové a účtovné dáta zvolenej spoločnosti z Yahoo Finance, vypočíta
**váženú priemernú cenu kapitálu (WACC)** a výsledky zobrazí v grafoch – v Google Colab
notebooku aj vo web aplikácii (Streamlit), kde si používateľ zvolí ľubovoľný ticker.

## Štruktúra projektu

```
wacc-analyza/
├── wacc_projekt.ipynb   # hlavný notebook (Colab): knižnice → API → analýza → grafy → web app
├── wacc.py              # funkcie na stiahnutie dát a výpočet WACC (používa ich app.py)
├── app.py               # web aplikácia v Streamlite
├── requirements.txt     # potrebné knižnice
└── README.md
```

## Metodika

$$WACC = \frac{E}{V} R_e + \frac{D}{V} R_d (1 - t), \qquad V = E + D$$

| Zložka | Ako ju počítame | Zdroj dát |
|---|---|---|
| $E$ | trhová kapitalizácia | `yf.Ticker(...).info["marketCap"]` |
| $D$ | Total Debt z poslednej súvahy | `balance_sheet` |
| $R_e$ | CAPM: $r_f + \beta (R_m - r_f)$ | – |
| $\beta$ | cov/var mesačných výnosov akcie a indexu (predvolene 5 rokov, S&P 500) | `yf.download` |
| $r_f$ | výnos 10Y amerického dlhopisu | `^TNX` |
| $R_m - r_f$ | trhová riziková prémia – vstup používateľa (predvolene 5 %) | predpoklad |
| $R_d$ | úrokové náklady / priemerný dlh za 2 roky (inak $r_f$ + 1,5 %) | `income_stmt`, `balance_sheet` |
| $t$ | daň / zisk pred zdanením, orezané na 0–40 % (inak 21 %) | `income_stmt` |

## Fundamentálne ukazovatele

Na začiatku aplikácie je prehľadná tabuľka fundamentálnych ukazovateľov firmy
(aktuálna hodnota + vývoj za posledné 4 fiškálne roky z ročných výkazov):

| Kategória | Ukazovatele |
|---|---|
| Veľkosť | tržby, EBITDA, čistý zisk, voľný cash flow, aktíva, market cap, EV |
| Rentabilita | ROA, ROE, ROIC, hrubá / prevádzková / EBITDA / čistá / FCF marža |
| Rast | medziročný rast tržieb, čistého zisku a EPS |
| Likvidita | bežná (current), pohotová (quick), okamžitá (cash) likvidita |
| Zadlženie | D/E, dlh / aktíva, čistý dlh / EBITDA, úrokové krytie, finančná páka |
| Efektivita | obrat aktív, doba obratu pohľadávok |
| Valuácia | P/E, forward P/E, PEG, P/B, P/S, EV/EBITDA, EV/tržby, FCF výnos, dividendový výnos |
| Riziko a kapitál | beta (vlastný výpočet), WACC |

V bočnom paneli (**Filter ukazovateľov**) si používateľ vyberie kategórie a konkrétne
ukazovatele, zapne/vypne vývoj po rokoch a zobrazenie vzorcov. Pod tabuľkou je graf
vývoja zvoleného ukazovateľa v čase. Ukazovatele počíta funkcia
`wacc.fundamentalne_ukazovatele()`; valuačné násobky sa berú z aktuálnej ceny (`info`),
ostatné z výkazov `income_stmt`, `balance_sheet` a `cashflow`.

**Prečo yfinance:** nevyžaduje API kľúč, vracia `pandas.DataFrame` s cenami aj výkazmi,
takže projekt sa dá spustiť kdekoľvek bez registrácie. Porovnanie s Alpha Vantage,
Financial Modeling Prep a FRED je v notebooku (časť 2).

## Spustenie

### Google Colab
Otvor `wacc_projekt.ipynb` v Colabe (*File → Open notebook → GitHub*) a spusti bunky postupne.
Posledná časť spustí web aplikáciu priamo v Colabe.

### Lokálne
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Community Cloud (verejný odkaz zdarma)
[share.streamlit.io](https://share.streamlit.io) → prihlásenie cez GitHub → *New app* →
repozitár `StarLux-Dev/wacc-analyza`, súbor `app.py` → *Deploy*.

## Prostredie
Projekt beží v Google Colab (Python 3.10+). Presnú verziu Pythonu a knižníc vypisuje prvá časť notebooku – doplňte ju sem po spustení.

## Ošetrenie chýb
- neexistujúci ticker alebo chýbajúce ceny → zrozumiteľná chybová hláška (aplikácia nespadne),
- chýbajúce položky vo výkazoch → predvolené hodnoty (daň 21 %, $R_d = r_f$ + 1,5 %),
- nedostupná bezriziková sadzba → 4 %,
- chýbajúca položka pre ukazovateľ → v tabuľke „–“ (napr. ROE pri zápornom vlastnom kapitáli),
- výsledky v aplikácii sa 1 hodinu cachujú, aby sa zbytočne nezaťažovalo API.

## Obmedzenia
- dlh je účtovný, nie trhový; MRP je predpoklad,
- `yfinance` je neoficiálne API – pri veľkom počte dotazov môže Yahoo dočasne blokovať,
- pre banky a poisťovne WACC nie je vhodný ukazovateľ.

*Výsledky slúžia na študijné účely, nie sú investičným odporúčaním.*
