import requests

class CurrencyConverter:
    def __init__(self, api_key: str):
        self.base_url = f"https://v6.exchangerate-api.com/v6/{api_key}/latest"

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        """Convert the amount from one currency to another"""
        from_code = from_currency.strip().upper()
        to_code = to_currency.strip().upper()
        url = f"{self.base_url}/{from_code}"
        response = requests.get(url, timeout=10)
        if response.status_code != 200:
            raise Exception("API call failed:", response.json())
        rates = response.json()["conversion_rates"]
        if to_code not in rates:
            raise ValueError(f"{to_code} not found in exchange rates.")
        return amount * rates[to_code]