# market_data/fx_data.py
import requests


class FXMarketData:
    @staticmethod
    def get_eur_usd_spot():
        url = "https://open.er-api.com/v6/latest/EUR"
        response = requests.get(url, timeout=5)
        data = response.json()

        if data.get("result") != "success":
            raise RuntimeError(f"FX API error: {data}")

        return float(data["rates"]["USD"])
