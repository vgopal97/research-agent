"""One sector tree for both markets: NSE's industry classification (12 macro sectors, 22 sectors).
US companies are placed in it by their SEC SIC code; the SIC industry becomes a level below."""

from __future__ import annotations

# sector (NSE's name) -> macro sector
SECTORS = {
    "Chemicals": "Commodities", "Construction Materials": "Commodities", "Metals & Mining": "Commodities",
    "Forest Materials": "Commodities",
    "Automobile and Auto Components": "Consumer Discretionary", "Consumer Durables": "Consumer Discretionary",
    "Textiles": "Consumer Discretionary", "Media Entertainment & Publication": "Consumer Discretionary",
    "Realty": "Consumer Discretionary", "Consumer Services": "Consumer Discretionary",
    "Oil Gas & Consumable Fuels": "Energy", "Fast Moving Consumer Goods": "Fast Moving Consumer Goods",
    "Financial Services": "Financial Services", "Healthcare": "Healthcare",
    "Capital Goods": "Industrials", "Construction": "Industrials",
    "Information Technology": "Information Technology", "Services": "Services",
    "Telecommunication": "Telecommunication", "Power": "Utilities", "Utilities": "Utilities",
    "Diversified": "Diversified",
}

# (first SIC, last SIC, sector). Narrow ranges come first; the first match wins.
_SIC = [
    (1040, 1099, "Metals & Mining"), (1000, 1039, "Metals & Mining"), (1200, 1299, "Oil Gas & Consumable Fuels"),
    (1300, 1399, "Oil Gas & Consumable Fuels"), (1400, 1499, "Metals & Mining"),
    (1531, 1531, "Realty"), (1500, 1799, "Construction"),
    (800, 899, "Forest Materials"), (100, 999, "Fast Moving Consumer Goods"),
    (2000, 2199, "Fast Moving Consumer Goods"), (2200, 2399, "Textiles"), (2400, 2499, "Forest Materials"),
    (2500, 2599, "Consumer Durables"), (2600, 2699, "Forest Materials"),
    (2700, 2799, "Media Entertainment & Publication"),
    (2833, 2836, "Healthcare"), (2840, 2844, "Fast Moving Consumer Goods"), (2800, 2899, "Chemicals"),
    (2900, 2999, "Oil Gas & Consumable Fuels"), (3000, 3099, "Chemicals"),
    (3100, 3199, "Textiles"), (3200, 3299, "Construction Materials"), (3300, 3399, "Metals & Mining"),
    (3570, 3579, "Information Technology"), (3630, 3639, "Consumer Durables"), (3400, 3599, "Capital Goods"),
    (3651, 3652, "Consumer Durables"), (3661, 3669, "Information Technology"),
    (3670, 3679, "Information Technology"), (3600, 3699, "Capital Goods"),
    (3711, 3716, "Automobile and Auto Components"), (3751, 3751, "Automobile and Auto Components"),
    (3700, 3799, "Capital Goods"), (3826, 3826, "Healthcare"), (3841, 3851, "Healthcare"),
    (3800, 3899, "Capital Goods"), (3900, 3999, "Consumer Durables"),
    (4600, 4699, "Oil Gas & Consumable Fuels"), (4000, 4799, "Services"),
    (4830, 4841, "Media Entertainment & Publication"), (4800, 4899, "Telecommunication"),
    (4922, 4924, "Oil Gas & Consumable Fuels"), (4911, 4911, "Power"), (4991, 4991, "Power"),
    (4950, 4959, "Utilities"), (4900, 4999, "Utilities"),
    (5122, 5122, "Healthcare"), (5047, 5047, "Healthcare"), (5140, 5199, "Fast Moving Consumer Goods"),
    (5045, 5045, "Information Technology"), (5000, 5199, "Services"),
    (5912, 5912, "Healthcare"), (5500, 5599, "Consumer Services"), (5200, 5999, "Consumer Services"),
    (6500, 6599, "Realty"), (6798, 6798, "Realty"), (6000, 6799, "Financial Services"),
    (7370, 7379, "Information Technology"), (7800, 7999, "Media Entertainment & Publication"),
    (7000, 7099, "Consumer Services"), (7200, 7299, "Consumer Services"), (7310, 7319, "Media Entertainment & Publication"),
    (7300, 7699, "Services"), (8000, 8099, "Healthcare"), (8731, 8731, "Healthcare"),
    (8200, 8299, "Consumer Services"), (8100, 8999, "Services"),
]


def sic_sector(sic: str | int | None) -> str | None:
    try:
        n = int(sic)
    except (TypeError, ValueError):
        return None
    return next((s for lo, hi, s in _SIC if lo <= n <= hi), None)


# Indices that track a sector, with daily levels in the market database.
NSE_SECTOR_INDICES = {
    "Nifty Auto": "Automobile and Auto Components", "Nifty Bank": "Financial Services",
    "Nifty Financial Services": "Financial Services", "Nifty Capital Goods": "Capital Goods",
    "Nifty Cement": "Construction Materials", "Nifty Chemicals": "Chemicals", "Nifty Construction": "Construction",
    "Nifty Consumer Durables": "Consumer Durables", "Nifty Consumer Services": "Consumer Services",
    "Nifty FMCG": "Fast Moving Consumer Goods", "Nifty Healthcare Index": "Healthcare", "Nifty Pharma": "Healthcare",
    "Nifty IT": "Information Technology", "Nifty Media": "Media Entertainment & Publication",
    "Nifty Metal": "Metals & Mining", "Nifty Oil & Gas": "Oil Gas & Consumable Fuels", "Nifty Power": "Power",
    "Nifty Realty": "Realty", "Nifty Telecommunications": "Telecommunication", "Nifty Services Sector": "Services",
}
# SPDR sector funds -> nodes of the tree (a sector, or a macro sector where the fund is that broad)
US_SECTOR_FUNDS = {
    "Technology": "Information Technology", "Financials": "Financial Services", "Healthcare": "Healthcare",
    "Consumer Discretionary": "Consumer Discretionary", "Consumer Staples": "Fast Moving Consumer Goods",
    "Industrials": "Industrials", "Energy": "Oil Gas & Consumable Fuels", "Utilities": "Utilities",
    "Real Estate": "Realty", "Materials": "Commodities", "Communication Services": "Telecommunication",
}
